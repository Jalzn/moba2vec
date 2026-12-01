"""CPU unit tests for Stage 2: Schema v2, PAVA quarantine recovery, ETL v2, and v2 profiles."""

from __future__ import annotations

import importlib.util
import pickle
import tempfile
import unittest
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import orjson
import zstandard
from numpy.typing import NDArray

from moba2vec.clock_align import fit_clock_alignment
from moba2vec.config import read_json, write_json
from moba2vec.dataset import (
    ShardedMatchStore,
    apply_ablation_and_masks,
    apply_b2_perturbation,
    augment_ssl_window,
)
from moba2vec.etl import (
    ShardedDatasetWriter,
    _lane_of_xy_v2,
    classify_modifier_channels_v2,
    extract_match_tensors,
    write_sharded_dataset,
)
from moba2vec.schema import (
    COORD_CENTER,
    COORD_SCALE_V2,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    GLOBAL_DIM_V2,
    GLOBAL_EVENT_TAG_MASK_INDICES_V2,
    GLOBAL_INDEX_V2,
    GLOBAL_SIGN_FLIP_INDICES_V2,
    GLOBAL_SWAP_PAIRS_V2,
    HERO_DIM,
    HERO_DIM_V2,
    HERO_EVENT_TAG_MASK_INDICES_V2,
    HERO_INDEX_V2,
    HERO_SIGN_FLIP_INDICES_V2,
    MAP_DIM_V2,
    MAP_INDEX_V2,
    MAP_SIGN_FLIP_INDICES_V2,
    MAP_TOKEN_DIM,
    MAX_MAP_TOKENS,
    MAX_MAP_TOKENS_V2,
    NUM_HEROES,
    PREHORN_SECONDS,
    apply_event_tag_mask,
    apply_t_swap_window,
)
from moba2vec.splits import build_splits_manifest
from tests.test_block1 import _write_synthetic_matches_csv


class _PrepareDataMod(Protocol):
    def _select_match_ids(
        self, profile: str, manifest_path: Path, raw_files: dict[int, Path]
    ) -> list[int]: ...
    def resolve_schema_version(self, profile: str, explicit_version: int | None) -> int: ...
    def resolve_audit_mode(self, schema_version: int, explicit_mode: str | None) -> str: ...


def _load_prepare_data_module() -> _PrepareDataMod:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("prepare_data_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return cast(_PrepareDataMod, mod)


def _write_events_zst(path: Path, events: list[dict[str, object]]) -> None:
    cctx = zstandard.ZstdCompressor()
    with path.open("wb") as raw_f, cctx.stream_writer(raw_f) as writer:
        for ev in events:
            writer.write(orjson.dumps(ev) + b"\n")


def _build_rich_v2_replay(
    *,
    duration_s: int = 620,
    unlogged_pause_s: float = 0.0,
    swap_sides: bool = False,
) -> list[dict[str, object]]:
    """Build a synthetic replay exercising every ETL v2 fix, new channel, and symmetry rule."""
    tick_at_horn = 100.0
    game_start = 120.0
    pause_g_t = 30.0

    hero_names = [
        "npc_dota_hero_ursa",
        "npc_dota_hero_warlock",
        "npc_dota_hero_leshrac",
        "npc_dota_hero_ringmaster",
        "npc_dota_hero_axe",
        "npc_dota_hero_gyrocopter",
        "npc_dota_hero_storm_spirit",
        "npc_dota_hero_marci",
        "npc_dota_hero_viper",
        "npc_dota_hero_skywrath_mage",
    ]

    def map_pid(p: int) -> int:
        return (p + 5) % 10 if swap_sides else p

    def map_team(team: int) -> int:
        if not swap_sides:
            return team
        return 3 if team == 2 else (2 if team == 3 else team)

    def map_entity_xy(x: float, y: float) -> tuple[float, float]:
        if not swap_sides:
            return x, y
        return 2.0 * COORD_CENTER - x, 2.0 * COORD_CENTER - y

    def map_origin_xy(x: float, y: float) -> tuple[float, float]:
        if not swap_sides:
            return x, y
        return -x, -y

    def tick_for_game(g_t: float) -> float:
        off = unlogged_pause_s if (unlogged_pause_s > 0.0 and g_t > pause_g_t) else 0.0
        return tick_at_horn + g_t + off

    events: list[dict[str, object]] = [
        {
            "e": "meta",
            "v": 4,
            "tick_at_horn": tick_at_horn,
            "game_start": game_start,
            "heroes": {str(map_pid(i)): i + 1 for i in range(10)},
        }
    ]

    # Sampled st stream over [0, duration_s]: emit frames where changes occur + sparse grid
    sample_times = sorted(
        set(list(range(0, 125)) + [150, 200, 300, 450, 500, 560, 580, 585, 590, 600, duration_s])
    )
    for g_s in sample_times:
        if g_s > duration_s:
            continue
        t_tick = tick_for_game(float(g_s))
        for raw_pid in range(10):
            pid = map_pid(raw_pid)
            # Hero 0 sits near corner (+8800 from center) to test COORD_SCALE_V2=9600 (no clip!)
            if raw_pid == 0:
                ex, ey = COORD_CENTER + 8800.0, COORD_CENTER - 8800.0
            else:
                ex = COORD_CENTER - 3000.0 + 500.0 * raw_pid
                ey = COORD_CENTER - 3000.0 + 400.0 * raw_pid
            ex, ey = map_entity_xy(ex, ey)

            # Distinct NW & XP within each team to test nw_team_rank & xp_team_rank
            in_team_idx = raw_pid % 5
            nw = 1000 + 2000 * in_team_idx + 10 * g_s
            xp = 500 + 1000 * (4 - in_team_idx) + 10 * g_s

            # Buyback test on raw_pid == 0:
            # - g_s < 50: low unspent gold (100 < 200 + nw/13) -> affordable=0
            # - 50 <= g_s < 100: high unspent gold (3000) -> affordable=1, ready=1
            # - g_s == 100: buys back! LastBuybackTime=1050.0, BuybackCooldownTime=1530.0 (+480s)
            # - 100 <= g_s < 580: on cooldown (even though BuybackCooldownTime stays 1530.0!)
            # - g_s >= 580: cooldown expired! ready=1, affordable=1 despite BuybackCooldownTime>0
            rel_gold = 100.0
            unrel_gold = 0.0
            lbt = 0.0
            bbct = 0.0
            if raw_pid == 0:
                if g_s >= 50:
                    rel_gold = 2000.0
                    unrel_gold = 1500.0
                if g_s >= 100:
                    lbt = 1050.0
                    bbct = 1530.0

            d: dict[str, object] = {
                "x": ex,
                "y": ey,
                "hp": 700,
                "maxhp": 800,
                "mana": 300,
                "maxmana": 400,
                "life": 0,
                "RespawnSeconds": 0,
                "NetWorth": nw,
                "TotalEarnedXP": xp,
                "ReliableGold": rel_gold,
                "UnreliableGold": unrel_gold,
                "LastBuybackTime": lbt,
                "BuybackCooldownTime": bbct,
                "Healing": 500.0 if raw_pid == 1 else 0.0,
                "Stuns": 12.5 if raw_pid == 2 else 0.0,
                "TeamFightParticipation": 0.75 if raw_pid == 0 else 0.25,
                "LastHitCount": 10 * raw_pid + g_s // 10,
                "Deaths": 1 if (raw_pid == 8 and g_s >= 45) else 0,
                "Kills": 1 if (raw_pid == 0 and g_s >= 45) else 0,
                "HeroDamage": 1000 * (raw_pid + 1),
                "CommandsIssued": 3 * g_s,
            }
            events.append({"e": "st", "t": t_tick, "pid": pid, "d": d})

    # Helper to attach timestamp & timestampRaw to cl pb
    def make_cl_pb(base: dict[str, object], g_t: float) -> dict[str, object]:
        cl_t = game_start + g_t
        off = unlogged_pause_s if (unlogged_pause_s > 0.0 and g_t > pause_g_t) else 0.0
        out = dict(base)
        out["timestamp"] = cl_t
        out["timestampRaw"] = cl_t + off
        return out

    # Identify all 10 heroes via lastHits at g_t=55s (and early anchor at g_t=10s)
    for raw_pid, h_name in enumerate(hero_names):
        team = map_team(2 if raw_pid < 5 else 3)
        events.append(
            {
                "e": "cl",
                "t": game_start + 10.0,
                "att": h_name,
                "tgt": "npc_dota_creep_goodguys_melee",
                "pb": make_cl_pb(
                    {
                        "type": "DOTA_COMBATLOG_DAMAGE",
                        "isAttackerHero": True,
                        "isAttackerIllusion": False,
                        "isTargetHero": False,
                        "attackerTeam": team,
                        "lastHits": 10 * raw_pid + 1,
                        "value": 40,
                        "isVisibleRadiant": True,
                        "isVisibleDire": True,
                    },
                    10.0,
                ),
            }
        )
        events.append(
            {
                "e": "cl",
                "t": game_start + 55.0,
                "att": h_name,
                "tgt": "npc_dota_creep_goodguys_melee",
                "pb": make_cl_pb(
                    {
                        "type": "DOTA_COMBATLOG_DAMAGE",
                        "isAttackerHero": True,
                        "isAttackerIllusion": False,
                        "isTargetHero": False,
                        "attackerTeam": team,
                        "lastHits": 10 * raw_pid + duration_s // 10,
                        "value": 40,
                        "isVisibleRadiant": raw_pid < 5,  # Dire NOT visible to Radiant after t=55!
                        "isVisibleDire": True,
                    },
                    55.0,
                ),
            }
        )

    # Real hero death at g_t=45.0 (raw_pid 0 kills raw_pid 8)
    events.append(
        {
            "e": "cl",
            "t": game_start + 45.0,
            "att": hero_names[0],
            "tgt": hero_names[8],
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_DEATH",
                    "isAttackerHero": True,
                    "isTargetHero": True,
                    "isTargetIllusion": False,
                    "attackerTeam": map_team(2),
                    "targetTeam": map_team(3),
                    "assistPlayers": [map_pid(1)],
                    "isVisibleRadiant": True,
                    "isVisibleDire": True,
                },
                45.0,
            ),
        }
    )

    # Per-frame asinh(sum/150) test at g_t=20.0:
    # raw_pid 1 deals 20 small ticks of 30 dmg (= 600 total) to raw_pid 6
    # raw_pid 2 deals 1 nuke of 1000 dmg (= 1000 total) to raw_pid 7
    for k in range(20):
        events.append(
            {
                "e": "cl",
                "t": game_start + 20.0 + 0.01 * k,
                "att": hero_names[1],
                "tgt": hero_names[6],
                "pb": make_cl_pb(
                    {
                        "type": "DOTA_COMBATLOG_DAMAGE",
                        "isAttackerHero": True,
                        "isTargetHero": True,
                        "attackerTeam": map_team(2),
                        "targetTeam": map_team(3),
                        "value": 30,
                        "isVisibleRadiant": True,
                        "isVisibleDire": True,
                    },
                    20.0 + 0.01 * k,
                ),
            }
        )
    events.append(
        {
            "e": "cl",
            "t": game_start + 20.5,
            "att": hero_names[2],
            "tgt": hero_names[7],
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_DAMAGE",
                    "isAttackerHero": True,
                    "isTargetHero": True,
                    "attackerTeam": map_team(2),
                    "targetTeam": map_team(3),
                    "value": 1000,
                    "isVisibleRadiant": True,
                    "isVisibleDire": True,
                },
                20.5,
            ),
        }
    )

    # Roshan damage by raw_pid 0 at g_t=48.0, Roshan death at g_t=50.0
    events.append(
        {
            "e": "cl",
            "t": game_start + 48.0,
            "att": hero_names[0],
            "tgt": "npc_dota_roshan",
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_DAMAGE",
                    "isAttackerHero": True,
                    "isTargetHero": False,
                    "attackerTeam": map_team(2),
                    "value": 450,
                    "isVisibleRadiant": True,
                    "isVisibleDire": False,
                },
                48.0,
            ),
        }
    )
    events.append(
        {
            "e": "chatevent",
            "t": tick_for_game(50.0),
            "pb": {"type": "CHAT_MESSAGE_ROSHAN_KILL", "time": 50.0, "playerid1": map_pid(0)},
        }
    )
    # Aegis granted to raw_pid 0 at g_t=50.0, popped early at g_t=80.0 (no st.Deaths increment!)
    events.append(
        {
            "e": "chatevent",
            "t": tick_for_game(50.0),
            "pb": {"type": "CHAT_MESSAGE_AEGIS", "time": 50.0, "playerid1": map_pid(0), "value": 0},
        }
    )
    events.append(
        {
            "e": "cl",
            "t": game_start + 80.0,
            "att": hero_names[5],
            "tgt": hero_names[0],
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_DEATH",
                    "isAttackerHero": True,
                    "isTargetHero": True,
                    "isTargetIllusion": False,
                    "attackerTeam": map_team(3),
                    "targetTeam": map_team(2),
                    "isVisibleRadiant": True,
                    "isVisibleDire": True,
                },
                80.0,
            ),
        }
    )

    # Modifiers: teleporting (g_t 15..18 on raw_pid 3), eul cyclone (g_t 16..18.5 on raw_pid 4),
    # ally save buff (raw_pid 1 -> raw_pid 0 glimmer at g_t 25), and refreshed stun on raw_pid 7
    events.append(
        {
            "e": "cl",
            "t": game_start + 15.0,
            "att": hero_names[3],
            "tgt": hero_names[3],
            "inf": "modifier_teleporting",
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_MODIFIER_ADD",
                    "isAttackerHero": True,
                    "isTargetHero": True,
                    "attackerTeam": map_team(2),
                    "targetTeam": map_team(2),
                },
                15.0,
            ),
        }
    )
    events.append(
        {
            "e": "cl",
            "t": game_start + 18.0,
            "att": hero_names[3],
            "tgt": hero_names[3],
            "inf": "modifier_teleporting",
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_MODIFIER_REMOVE",
                    "isAttackerHero": True,
                    "isTargetHero": True,
                    "attackerTeam": map_team(2),
                    "targetTeam": map_team(2),
                },
                18.0,
            ),
        }
    )
    events.append(
        {
            "e": "cl",
            "t": game_start + 16.0,
            "att": hero_names[4],
            "tgt": hero_names[4],
            "inf": "modifier_eul_cyclone",
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_MODIFIER_ADD",
                    "isAttackerHero": True,
                    "isTargetHero": True,
                    "attackerTeam": map_team(2),
                    "targetTeam": map_team(2),
                },
                16.0,
            ),
        }
    )
    events.append(
        {
            "e": "cl",
            "t": game_start + 18.5,
            "att": hero_names[4],
            "tgt": hero_names[4],
            "inf": "modifier_eul_cyclone",
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_MODIFIER_REMOVE",
                    "isAttackerHero": True,
                    "isTargetHero": True,
                    "attackerTeam": map_team(2),
                    "targetTeam": map_team(2),
                },
                18.5,
            ),
        }
    )
    events.append(
        {
            "e": "cl",
            "t": game_start + 25.0,
            "att": hero_names[1],
            "tgt": hero_names[0],
            "inf": "modifier_item_glimmer_cape_fade",
            "pb": make_cl_pb(
                {
                    "type": "DOTA_COMBATLOG_MODIFIER_ADD",
                    "isAttackerHero": True,
                    "isTargetHero": True,
                    "attackerTeam": map_team(2),
                    "targetTeam": map_team(2),
                },
                25.0,
            ),
        }
    )
    # Persistent items: pid 0 (blink+bkb), pid 1 (force_staff+pipe), pid 2 (hex)
    for g_it, r_p, item_nm in (
        (30.0, 0, "item_blink"),
        (40.0, 0, "item_black_king_bar"),
        (35.0, 1, "item_force_staff"),
        (36.0, 1, "item_pipe"),
        (37.0, 2, "item_sheepstick"),
    ):
        events.append(
            {
                "e": "cl",
                "t": game_start + g_it,
                "att": hero_names[r_p],
                "tgt": hero_names[r_p],
                "inf": item_nm,
                "pb": make_cl_pb(
                    {
                        "type": "DOTA_COMBATLOG_ITEM",
                        "isAttackerHero": True,
                        "attackerTeam": map_team(2),
                    },
                    g_it,
                ),
            }
        )

    # Full 38 structures (19 Radiant + 19 Dire) + Roshan + 20 wards (10R+10D) + 4 runes + pings
    uid = 1000
    for side_idx, raw_team in enumerate((2, 3)):
        sgn = -1.0 if raw_team == 2 else 1.0
        team = map_team(raw_team)
        # 1 Ancient
        ax, ay = map_entity_xy(COORD_CENTER + sgn * 6000.0, COORD_CENTER + sgn * 6000.0)
        events.append(
            {
                "e": "unit",
                "cls": "BaseNPC_Fort",
                "idx": uid,
                "team": team,
                "t": tick_for_game(1.0),
                "x": ax,
                "y": ay,
                "hp": 4500,
                "maxhp": 4500,
            }
        )
        uid += 1
        # 11 Towers (3 T1, 3 T2, 3 T3, 2 T4)
        tower_specs = [
            ("tower1_top", 5000.0, -1000.0, 1800.0),
            ("tower1_mid", 1500.0, 1500.0, 1800.0),
            ("tower1_bot", -1000.0, 5000.0, 1800.0),
            ("tower2_top", 5500.0, 1000.0, 2500.0),
            ("tower2_mid", 3200.0, 3200.0, 2500.0),
            ("tower2_bot", 1000.0, 5500.0, 2500.0),
            ("tower3_top", 6200.0, 3200.0, 2500.0),
            ("tower3_mid", 4600.0, 4600.0, 2500.0),
            ("tower3_bot", 3200.0, 6200.0, 2500.0),
            ("tower4_a", 5600.0, 5400.0, 2600.0),
            ("tower4_b", 5400.0, 5600.0, 2600.0),
        ]
        for tname, ox, oy, mhp in tower_specs:
            tx, ty = map_entity_xy(COORD_CENTER + sgn * ox, COORD_CENTER + sgn * oy)
            events.append(
                {
                    "e": "unit",
                    "cls": "BaseNPC_Tower",
                    "name": tname,
                    "idx": uid,
                    "team": team,
                    "t": tick_for_game(1.0),
                    "x": tx,
                    "y": ty,
                    "hp": mhp,
                    "maxhp": mhp,
                }
            )
            uid += 1
        # 6 Barracks
        for r_i in range(6):
            rx, ry = map_entity_xy(
                COORD_CENTER + sgn * (4800.0 + 150.0 * r_i),
                COORD_CENTER + sgn * (5200.0 - 150.0 * r_i),
            )
            events.append(
                {
                    "e": "unit",
                    "cls": "BaseNPC_Barracks",
                    "idx": uid,
                    "team": team,
                    "t": tick_for_game(1.0),
                    "x": rx,
                    "y": ry,
                    "hp": 2200,
                    "maxhp": 2200,
                }
            )
            uid += 1
        # 1 Outpost
        opx, opy = map_entity_xy(COORD_CENTER + sgn * 4000.0, COORD_CENTER - sgn * 2000.0)
        events.append(
            {
                "e": "unit",
                "cls": "BaseNPC_Watch_Tower",
                "idx": uid,
                "team": team,
                "t": tick_for_game(1.0),
                "x": opx,
                "y": opy,
                "hp": 1000,
                "maxhp": 1000,
            }
        )
        uid += 1
        # 10 Wards per side (5 obs + 5 sen) = 20 wards total
        for w_i in range(5):
            wx, wy = map_entity_xy(
                COORD_CENTER + sgn * (1000.0 + 300.0 * w_i),
                COORD_CENTER - sgn * (500.0 + 200.0 * w_i),
            )
            events.append(
                {
                    "e": "ward",
                    "act": "spawn",
                    "kind": "obs",
                    "idx": 5000 + side_idx * 100 + w_i,
                    "team": team,
                    "t": tick_for_game(5.0),
                    "x": wx,
                    "y": wy,
                }
            )
            sx, sy = map_entity_xy(
                COORD_CENTER + sgn * (1200.0 + 300.0 * w_i),
                COORD_CENTER - sgn * (700.0 + 200.0 * w_i),
            )
            events.append(
                {
                    "e": "ward",
                    "act": "spawn",
                    "kind": "sen",
                    "idx": 6000 + side_idx * 100 + w_i,
                    "team": team,
                    "t": tick_for_game(5.0),
                    "x": sx,
                    "y": sy,
                }
            )

    # Roshan alive at g_t=1.0, dies at g_t=50.0 (hp=0)
    rx0, ry0 = map_entity_xy(COORD_CENTER - 2500.0, COORD_CENTER + 2500.0)
    events.append(
        {
            "e": "unit",
            "cls": "Unit_Roshan",
            "idx": 9000,
            "team": 4,
            "t": tick_for_game(1.0),
            "x": rx0,
            "y": ry0,
            "hp": 6000,
            "maxhp": 6000,
        }
    )
    events.append(
        {
            "e": "unit",
            "cls": "Unit_Roshan",
            "idx": 9000,
            "team": 4,
            "t": tick_for_game(50.0),
            "x": rx0,
            "y": ry0,
            "hp": 0,
            "maxhp": 6000,
        }
    )

    # 4 Runes with integer kinds (0, 2, 4, 6)
    for rk_i, rkind in enumerate((0, 2, 4, 6)):
        rnx, rny = map_entity_xy(
            COORD_CENTER - 2000.0 + 1200.0 * rk_i, COORD_CENTER + 2000.0 - 1200.0 * rk_i
        )
        events.append(
            {
                "e": "rune",
                "act": "spawn",
                "idx": 7000 + rk_i,
                "kind": rkind,
                "t": tick_for_game(5.0),
                "x": rnx,
                "y": rny,
            }
        )

    # Symmetric Radiant + Dire pings at g_t=10.0 to populate both farm_or_ping_centroid tokens
    px_r, py_r = map_origin_xy(-2400.0, -1200.0)
    px_d, py_d = map_origin_xy(2400.0, 1200.0)
    events.append(
        {
            "e": "ping",
            "t": tick_for_game(10.0),
            "pb": {"playerId": map_pid(0), "locationPing": {"x": px_r, "y": py_r}},
        }
    )
    events.append(
        {
            "e": "ping",
            "t": tick_for_game(10.0),
            "pb": {"playerId": map_pid(5), "locationPing": {"x": px_d, "y": py_d}},
        }
    )

    return events


class TestSchemaV2(unittest.TestCase):
    def test_t_swap_v2_exact_involution_and_semantics(self) -> None:
        rng = np.random.default_rng(123)
        hero = rng.standard_normal((10, NUM_HEROES, HERO_DIM_V2)).astype(np.float32)
        map_x = rng.standard_normal((10, MAX_MAP_TOKENS_V2, MAP_DIM_V2)).astype(np.float32)
        edges = rng.standard_normal((10, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(np.float32)
        glob = rng.standard_normal((10, GLOBAL_DIM_V2)).astype(np.float32)

        h1, m1, e1, g1 = apply_t_swap_window(hero, map_x, edges, glob)
        h2, m2, e2, g2 = apply_t_swap_window(h1, m1, e1, g1)

        # Exact 0.0 involution across all 80/16/4/32 channels
        np.testing.assert_array_equal(h2, hero)
        np.testing.assert_array_equal(m2, map_x)
        np.testing.assert_array_equal(e2, edges)
        np.testing.assert_array_equal(g2, glob)

        # Verify hero sign flips vs preserved v2 extra channels
        for col in HERO_SIGN_FLIP_INDICES_V2:
            np.testing.assert_array_equal(h1[:, 5:, col], -hero[:, :5, col])
        for col in range(64, HERO_DIM_V2):
            np.testing.assert_array_equal(h1[:, 5:, col], hero[:, :5, col])

        # Verify map sign flips vs preserved v2 extra channels
        for col in MAP_SIGN_FLIP_INDICES_V2:
            np.testing.assert_array_equal(m1[:, :, col], -map_x[:, :, col])
        for col in range(12, MAP_DIM_V2):
            np.testing.assert_array_equal(m1[:, :, col], map_x[:, :, col])

        # Verify global sign flips, swap pairs, and neutral v2 Roshan timers
        for col in GLOBAL_SIGN_FLIP_INDICES_V2:
            np.testing.assert_array_equal(g1[:, col], -glob[:, col])
        for idx_r, idx_d in GLOBAL_SWAP_PAIRS_V2:
            np.testing.assert_array_equal(g1[:, idx_r], glob[:, idx_d])
            np.testing.assert_array_equal(g1[:, idx_d], glob[:, idx_r])
        for col in (
            GLOBAL_INDEX_V2["roshan_respawn_window"],
            GLOBAL_INDEX_V2["time_since_roshan_death_norm"],
        ):
            np.testing.assert_array_equal(g1[:, col], glob[:, col])

        # Invalid mixed dimensions must raise ValueError
        bad_hero = np.zeros((4, NUM_HEROES, 70), dtype=np.float32)
        with self.assertRaises(ValueError):
            apply_t_swap_window(bad_hero, map_x[:4], edges[:4], glob[:4])
        with self.assertRaises(ValueError):
            apply_event_tag_mask(hero[:4], np.zeros((4, 10, 12), dtype=np.float32), glob[:4])

    def test_event_tag_mask_v2_and_t_swap_commutativity(self) -> None:
        rng = np.random.default_rng(77)
        hero = rng.uniform(0.2, 1.0, size=(6, NUM_HEROES, HERO_DIM_V2)).astype(np.float32)
        map_x = rng.uniform(0.2, 1.0, size=(6, MAX_MAP_TOKENS_V2, MAP_DIM_V2)).astype(np.float32)
        # Token 0 = building, Token 1 = roshan, Token 2 = ward (should keep hp_or_density)
        map_x[:, :, MAP_INDEX_V2["is_building"]] = 0.0
        map_x[:, :, MAP_INDEX_V2["is_roshan"]] = 0.0
        map_x[:, 0, MAP_INDEX_V2["is_building"]] = 1.0
        map_x[:, 1, MAP_INDEX_V2["is_roshan"]] = 1.0
        edges = rng.uniform(0.0, 1.0, size=(6, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(
            np.float32
        )
        glob = rng.uniform(0.2, 1.0, size=(6, GLOBAL_DIM_V2)).astype(np.float32)

        mh, mm, mg = apply_event_tag_mask(hero, map_x, glob)
        self.assertTrue(np.all(mh[:, :, list(HERO_EVENT_TAG_MASK_INDICES_V2)] == 0.0))
        self.assertTrue(np.all(mg[:, list(GLOBAL_EVENT_TAG_MASK_INDICES_V2)] == 0.0))
        self.assertIn(HERO_INDEX_V2["cl_roshan_dmg_1s"], HERO_EVENT_TAG_MASK_INDICES_V2)
        for cname in (
            "rad_towers_alive_norm",
            "dir_towers_alive_norm",
            "rad_rax_alive_norm",
            "dir_rax_alive_norm",
            "roshan_respawn_window",
            "time_since_roshan_death_norm",
        ):
            self.assertIn(GLOBAL_INDEX_V2[cname], GLOBAL_EVENT_TAG_MASK_INDICES_V2)
            self.assertTrue(np.all(mg[:, GLOBAL_INDEX_V2[cname]] == 0.0))

        self.assertTrue(np.all(mm[:, 0, MAP_INDEX_V2["hp_or_density"]] == 0.0))
        self.assertTrue(np.all(mm[:, 1, MAP_INDEX_V2["hp_or_density"]] == 0.0))
        np.testing.assert_array_equal(
            mm[:, 2, MAP_INDEX_V2["hp_or_density"]], map_x[:, 2, MAP_INDEX_V2["hp_or_density"]]
        )

        # Verify mask(T_swap(X)) == T_swap(mask(X))
        sh, sm, se, sg = apply_t_swap_window(hero, map_x, edges, glob)
        m_sh, m_sm, m_sg = apply_event_tag_mask(sh, sm, sg)
        s_mh, s_mm, _, s_mg = apply_t_swap_window(mh, mm, edges, mg)
        np.testing.assert_array_equal(m_sh, s_mh)
        np.testing.assert_array_equal(m_sm, s_mm)
        np.testing.assert_array_equal(m_sg, s_mg)
        self.assertEqual(se.shape, edges.shape)


class TestPAVARecoveryV2(unittest.TestCase):
    def test_unlogged_pause_recovered_by_cl_offset_anchors(self) -> None:
        tick_at_horn = 100.0
        game_start = 120.0
        # Unlogged 25s pause at g_t=200s: NO pause_events, NO chatevent_anchors!
        cl_anchors = [
            (game_start + 50.0, 0.0),
            (game_start + 199.5, 0.0),
            (game_start + 200.5, 25.0),
            (game_start + 350.0, 25.0),
        ]
        st_deaths = [
            (0, tick_at_horn + 100.05),
            (0, tick_at_horn + 300.04 + 25.0),
        ]
        cl_deaths = [
            (0, game_start + 100.0),
            (0, game_start + 300.0),
        ]
        aln = fit_clock_alignment(
            tick_at_horn=tick_at_horn,
            game_start=game_start,
            pause_events=[],
            chatevent_anchors=[],
            st_deaths=st_deaths,
            cl_deaths=cl_deaths,
            cl_offset_anchors=cl_anchors,
            audit_mode="causal_v2",
        )
        self.assertTrue(aln.passed_audit)
        self.assertLess(aln.max_death_error_s, 0.1)
        self.assertAlmostEqual(aln.offset_at_tick(tick_at_horn + 350.0), 25.0, places=3)

    def test_causal_v2_window_accepts_31tick_and_rejects_drift_and_noncausal(self) -> None:
        # 31-tick lag (+1.033s) passes causal_v2 but fails symmetric 1.0s
        aln_31_v2 = fit_clock_alignment(
            tick_at_horn=100.0,
            game_start=120.0,
            pause_events=[],
            chatevent_anchors=[],
            st_deaths=[(0, 100.0 + 201.033)],
            cl_deaths=[(0, 120.0 + 200.0)],
            max_allowed_error_s=1.0,
            audit_mode="causal_v2",
        )
        self.assertTrue(aln_31_v2.passed_audit)

        # +1.30s drift MUST still be rejected
        aln_drift = fit_clock_alignment(
            tick_at_horn=100.0,
            game_start=120.0,
            pause_events=[],
            chatevent_anchors=[],
            st_deaths=[(0, 100.0 + 201.30)],
            cl_deaths=[(0, 120.0 + 200.0)],
            audit_mode="causal_v2",
        )
        self.assertFalse(aln_drift.passed_audit)

        # -0.25s non-causal st_death before cl_death MUST be rejected
        aln_noncausal = fit_clock_alignment(
            tick_at_horn=100.0,
            game_start=120.0,
            pause_events=[],
            chatevent_anchors=[],
            st_deaths=[(0, 100.0 + 199.75)],
            cl_deaths=[(0, 120.0 + 200.0)],
            audit_mode="causal_v2",
        )
        self.assertFalse(aln_noncausal.passed_audit)

    def test_prehorn_pause_bogus_chat_zero_and_wraith_delay_exclusion(self) -> None:
        tick_at_horn = 200.0
        game_start = 220.0
        # Pre-horn 30s pause (unpause_tick=150 <= tick_at_horn=200) must NOT shift post-horn clock!
        pauses = [
            (120.0, "CHAT_MESSAGE_PAUSED", -50.0),
            (150.0, "CHAT_MESSAGE_UNPAUSED", -50.0),
            (400.0, "CHAT_MESSAGE_PAUSED", 200.0),
            (440.0, "CHAT_MESSAGE_UNPAUSED", 200.0),
        ]
        # Include a bogus pb.time == 0.0 anchor far after horn (tick=500)
        chat_anchors = [
            (500.0, 0.0),  # bogus!
            (540.0, 300.0),  # valid: offset = (540 - 200) - 300 = 40.0
        ]
        # Normal death at g_t=300 (+0.3s) + Wraith King Aghanim's delayed death (+7.2s)
        st_deaths = [
            (0, tick_at_horn + 300.3 + 40.0),
            (2, tick_at_horn + 407.2 + 40.0),
        ]
        cl_deaths = [
            (0, game_start + 300.0),
            (2, game_start + 400.0),
        ]
        aln = fit_clock_alignment(
            tick_at_horn=tick_at_horn,
            game_start=game_start,
            pause_events=pauses,
            chatevent_anchors=chat_anchors,
            st_deaths=st_deaths,
            cl_deaths=cl_deaths,
            audit_mode="causal_v2",
            excluded_cl_death_times=[(2, game_start + 400.0)],
        )
        self.assertTrue(aln.passed_audit)
        self.assertAlmostEqual(aln.offset_at_tick(tick_at_horn), 0.0, places=5)
        self.assertAlmostEqual(aln.offset_at_tick(550.0), 40.0, places=3)
        self.assertEqual(aln.n_wraith_delay_excluded, 1)
        self.assertEqual(aln.num_death_anchors, 1)
        self.assertLessEqual(aln.max_death_error_s, 0.35)


class TestETLV2EndToEndAndStore(unittest.TestCase):
    def test_etl_v2_all_fixes_and_channels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zst_path = Path(tmp) / "888888.jsonl.zst"
            _write_events_zst(
                zst_path, _build_rich_v2_replay(duration_s=620, unlogged_pause_s=25.0)
            )

            res = extract_match_tensors(zst_path, 888888, schema_version=2)
            self.assertFalse(res.quarantined, msg=res.quarantine_reason)
            self.assertEqual(res.schema_version, 2)
            assert res.hero_x is not None and res.map_x is not None
            assert (
                res.map_mask is not None and res.edges_cl is not None and res.global_x is not None
            )

            self.assertEqual(res.hero_x.shape[1:], (NUM_HEROES, HERO_DIM_V2))
            self.assertEqual(res.map_x.shape[1:], (MAX_MAP_TOKENS_V2, MAP_DIM_V2))
            self.assertEqual(res.global_x.shape[1:], (GLOBAL_DIM_V2,))

            # 1. Day/night 600s cycle: t=150s (+1) vs t=450s (-1) have opposite signs
            dn_sin_150 = float(
                res.global_x[PREHORN_SECONDS + 150, GLOBAL_INDEX_V2["day_night_sin"]]
            )
            dn_sin_450 = float(
                res.global_x[PREHORN_SECONDS + 450, GLOBAL_INDEX_V2["day_night_sin"]]
            )
            self.assertGreater(dn_sin_150, 0.95)
            self.assertLess(dn_sin_450, -0.95)

            # 2. Aegis early-pop clearance (granted t=50, popped t=80 without st.Deaths increment)
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 60, 0, HERO_INDEX_V2["has_aegis"]]), 1.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 85, 0, HERO_INDEX_V2["has_aegis"]]), 0.0
            )
            self.assertEqual(
                float(res.global_x[PREHORN_SECONDS + 85, GLOBAL_INDEX_V2["aegis_time_remaining"]]),
                0.0,
            )

            # 3. Buyback expiry tracker (LastBuybackTime + 480s) + gold affordability
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 20, 0, HERO_INDEX_V2["buyback_ready"]]), 1.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 20, 0, HERO_INDEX_V2["buyback_affordable"]]), 0.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 60, 0, HERO_INDEX_V2["buyback_affordable"]]), 1.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 105, 0, HERO_INDEX_V2["buyback_ready"]]), 0.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 105, 0, HERO_INDEX_V2["buyback_affordable"]]),
                0.0,
            )
            self.assertGreater(
                float(res.hero_x[PREHORN_SECONDS + 105, 0, HERO_INDEX_V2["log_buyback_cd_s"]]), 0.5
            )
            # After 480s cooldown (t=585s), buyback is ready again despite BuybackCooldownTime=1530
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 585, 0, HERO_INDEX_V2["buyback_ready"]]), 1.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 585, 0, HERO_INDEX_V2["log_buyback_cd_s"]]), 0.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 585, 0, HERO_INDEX_V2["buyback_affordable"]]),
                1.0,
            )

            # 4. Per-frame asinh(sum/150): 20*30=600 dmg < 1*1000 dmg
            dmg_dots = float(
                res.hero_x[PREHORN_SECONDS + 20, 1, HERO_INDEX_V2["cl_dmg_dealt_heroes"]]
            )
            dmg_nuke = float(
                res.hero_x[PREHORN_SECONDS + 20, 2, HERO_INDEX_V2["cl_dmg_dealt_heroes"]]
            )
            self.assertLess(dmg_dots, dmg_nuke)
            self.assertAlmostEqual(dmg_dots, float(np.arcsinh(600.0 / 150.0)), places=2)
            self.assertAlmostEqual(dmg_nuke, float(np.arcsinh(1000.0 / 150.0)), places=2)
            # Roshan damage channel
            rosh_dmg = float(res.hero_x[PREHORN_SECONDS + 48, 0, HERO_INDEX_V2["cl_roshan_dmg_1s"]])
            self.assertAlmostEqual(rosh_dmg, float(np.arcsinh(450.0 / 150.0)), places=2)

            # 5. COORD_SCALE_V2=9600: ±8800 not clipped + no fake TP jump on first st packet
            pos_x_0 = float(res.hero_x[PREHORN_SECONDS + 10, 0, HERO_INDEX_V2["pos_x"]])
            self.assertAlmostEqual(pos_x_0, 8800.0 / COORD_SCALE_V2, places=2)
            self.assertLess(pos_x_0, 0.99)
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS, 0, HERO_INDEX_V2["is_teleport_jump"]]), 0.0
            )

            # 6. MAX_MAP_TOKENS_V2=80 symmetric packing: 1+3+38+20+4+2 = 68 tokens fit
            f10 = PREHORN_SECONDS + 10
            n_active = int(res.map_mask[f10].sum())
            self.assertEqual(n_active, 68)
            active_rows = res.map_x[f10, :n_active]
            is_bldg = active_rows[:, MAP_INDEX_V2["is_building"]] > 0.5
            rad_bldgs = int(np.sum(is_bldg & (active_rows[:, MAP_INDEX_V2["side"]] < -0.5)))
            dir_bldgs = int(np.sum(is_bldg & (active_rows[:, MAP_INDEX_V2["side"]] > 0.5)))
            self.assertEqual(rad_bldgs, 19)
            self.assertEqual(dir_bldgs, 19)
            self.assertEqual(int(np.sum(active_rows[:, MAP_INDEX_V2["is_rune_token"]] > 0.5)), 4)
            self.assertEqual(
                int(np.sum(active_rows[:, MAP_INDEX_V2["is_farm_or_ping_token"]] > 0.5)), 2
            )
            # Rune kinds normalized [0, 2/8, 4/8, 6/8]
            rune_kinds = sorted(
                float(v)
                for v in active_rows[
                    active_rows[:, MAP_INDEX_V2["is_rune_token"]] > 0.5,
                    MAP_INDEX_V2["rune_kind_norm"],
                ]
            )
            np.testing.assert_allclose(rune_kinds, [0.0, 0.25, 0.5, 0.75], atol=1e-2)

            # 7. Modifiers, ally buff edge, persistent items, ranks, offmap, Roshan respawn
            self.assertGreater(
                float(res.hero_x[PREHORN_SECONDS + 16, 3, HERO_INDEX_V2["mod_teleporting"]]), 0.9
            )
            self.assertGreater(
                float(res.hero_x[PREHORN_SECONDS + 17, 4, HERO_INDEX_V2["mod_banish_or_save"]]), 0.9
            )
            self.assertGreater(float(res.edges_cl[PREHORN_SECONDS + 25, 1, 0, 1]), 0.5)
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 29, 0, HERO_INDEX_V2["item_seen_blink"]]), 0.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 31, 0, HERO_INDEX_V2["item_seen_blink"]]), 1.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 41, 0, HERO_INDEX_V2["item_seen_bkb"]]), 1.0
            )
            self.assertEqual(
                float(
                    res.hero_x[PREHORN_SECONDS + 41, 1, HERO_INDEX_V2["item_seen_save_mobility"]]
                ),
                1.0,
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 41, 1, HERO_INDEX_V2["item_seen_team_aura"]]),
                1.0,
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 41, 2, HERO_INDEX_V2["item_seen_control_core"]]),
                1.0,
            )
            self.assertGreater(
                float(
                    res.hero_x[PREHORN_SECONDS + 45, 0, HERO_INDEX_V2["item_bkb_blink_recent_30s"]]
                ),
                0.8,
            )
            # NW & XP team ranks: pid 0..4 have strictly increasing NW, strictly decreasing XP
            nw_ranks = [
                float(res.hero_x[PREHORN_SECONDS + 10, p, HERO_INDEX_V2["nw_team_rank"]])
                for p in range(5)
            ]
            xp_ranks = [
                float(res.hero_x[PREHORN_SECONDS + 10, p, HERO_INDEX_V2["xp_team_rank"]])
                for p in range(5)
            ]
            np.testing.assert_allclose(nw_ranks, [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-2)
            np.testing.assert_allclose(xp_ranks, [1.0, 0.75, 0.5, 0.25, 0.0], atol=1e-2)
            # Dire offmap: pid 5 was last seen at t=80 (Aegis pop), pids 6..9 last seen <= t=45
            # -> at t=90: 4/5 = 0.8 offmap; at t=100 (> 15s after t=80): 5/5 = 1.0 offmap!
            self.assertAlmostEqual(
                float(
                    res.global_x[
                        PREHORN_SECONDS + 90, GLOBAL_INDEX_V2["rad_enemies_offmap_15s_frac"]
                    ]
                ),
                0.8,
                places=2,
            )
            self.assertAlmostEqual(
                float(
                    res.global_x[
                        PREHORN_SECONDS + 100, GLOBAL_INDEX_V2["rad_enemies_offmap_15s_frac"]
                    ]
                ),
                1.0,
                places=2,
            )
            # Roshan respawn window: died at t=50 -> at t=560 (dt=510 in [480, 660]) window == 1.0
            self.assertEqual(
                float(
                    res.global_x[PREHORN_SECONDS + 560, GLOBAL_INDEX_V2["roshan_respawn_window"]]
                ),
                1.0,
            )
            self.assertAlmostEqual(
                float(
                    res.global_x[
                        PREHORN_SECONDS + 560, GLOBAL_INDEX_V2["time_since_roshan_death_norm"]
                    ]
                ),
                510.0 / 660.0,
                places=2,
            )
            # Base lane classification v2
            self.assertEqual(_lane_of_xy_v2(-0.70, -0.58), 0)  # Radiant base Top
            self.assertEqual(_lane_of_xy_v2(-0.62, -0.62), 1)  # Radiant base Mid
            self.assertEqual(_lane_of_xy_v2(-0.58, -0.70), 2)  # Radiant base Bot
            self.assertEqual(_lane_of_xy_v2(0.58, 0.70), 0)  # Dire base Top
            self.assertEqual(_lane_of_xy_v2(0.70, 0.58), 2)  # Dire base Bot

    def test_etl_v2_map_packing_is_t_swap_symmetric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_orig = Path(tmp) / "1.jsonl.zst"
            p_swap = Path(tmp) / "2.jsonl.zst"
            _write_events_zst(p_orig, _build_rich_v2_replay(duration_s=60, swap_sides=False))
            _write_events_zst(p_swap, _build_rich_v2_replay(duration_s=60, swap_sides=True))

            r_orig = extract_match_tensors(p_orig, 1, schema_version=2)
            r_swap = extract_match_tensors(p_swap, 2, schema_version=2)
            assert r_orig.map_x is not None and r_orig.map_mask is not None
            assert r_swap.map_x is not None and r_swap.map_mask is not None
            assert r_orig.hero_x is not None and r_orig.edges_cl is not None
            assert r_orig.global_x is not None

            f10 = PREHORN_SECONDS + 10
            _, m_swapped, _, _ = apply_t_swap_window(
                r_orig.hero_x.astype(np.float32),
                r_orig.map_x.astype(np.float32),
                r_orig.edges_cl.astype(np.float32),
                r_orig.global_x.astype(np.float32),
            )
            n1 = int(r_orig.map_mask[f10].sum())
            n2 = int(r_swap.map_mask[f10].sum())
            self.assertEqual(n1, n2)

            # Compare ENTIRE active map token set (INCLUDING wave_top <-> wave_bot!)
            def _all_token_set(rows: NDArray[np.floating]) -> list[tuple[float, ...]]:
                return sorted(tuple(round(float(v), 2) for v in row) for row in rows)

            set_swapped = _all_token_set(m_swapped[f10, :n1])
            set_raw_swap = _all_token_set(r_swap.map_x[f10, :n2].astype(np.float32))
            self.assertEqual(set_swapped, set_raw_swap)

    def test_sharded_store_reads_v1_and_v2_and_full_740_v2_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            zst_path = tmp_p / "777.jsonl.zst"
            _write_events_zst(zst_path, _build_rich_v2_replay(duration_s=60))

            # Write v1 shards (and strip schema_version from index.json to test legacy v1 shards!)
            res_v1 = extract_match_tensors(zst_path, 777, schema_version=1)
            v1_dir = tmp_p / "shards_v1"
            write_sharded_dataset([res_v1], v1_dir)
            idx_v1 = read_json(v1_dir / "index.json")
            for k in ("schema_version", "hero_dim", "map_dim", "global_dim", "max_map_tokens"):
                idx_v1.pop(k, None)
            write_json(v1_dir / "index.json", idx_v1, overwrite=True)

            store_v1 = ShardedMatchStore(v1_dir)
            self.assertEqual(store_v1.schema_version, 1)
            self.assertEqual(
                (store_v1.hero_dim, store_v1.map_dim, store_v1.global_dim, store_v1.max_map_tokens),
                (HERO_DIM, MAP_TOKEN_DIM, GLOBAL_DIM, MAX_MAP_TOKENS),
            )
            w_v1 = store_v1.read_window(777, PREHORN_SECONDS, 30)
            self.assertEqual(w_v1.hero_x.shape, (30, NUM_HEROES, HERO_DIM))

            # Write v2 shards and verify store + pickle + ablations/augmentations/perturbations
            res_v2 = extract_match_tensors(zst_path, 777, schema_version=2)
            v2_dir = tmp_p / "shards_v2"
            audit_v2 = write_sharded_dataset([res_v2], v2_dir)
            self.assertEqual(audit_v2["schema_version"], 2)
            self.assertEqual(audit_v2["audit_mode"], "causal_v2")
            self.assertEqual(audit_v2["accepted"], 1)
            self.assertEqual(audit_v2["quarantined"], 0)
            self.assertEqual(audit_v2["quarantine_reason_counts"], {})

            store_v2 = ShardedMatchStore(v2_dir)
            store_v2_rt = cast(ShardedMatchStore, pickle.loads(pickle.dumps(store_v2)))
            self.assertEqual(store_v2_rt.schema_version, 2)
            self.assertEqual(
                (
                    store_v2_rt.hero_dim,
                    store_v2_rt.map_dim,
                    store_v2_rt.global_dim,
                    store_v2_rt.max_map_tokens,
                ),
                (HERO_DIM_V2, MAP_DIM_V2, GLOBAL_DIM_V2, MAX_MAP_TOKENS_V2),
            )
            w_v2 = store_v2_rt.read_window(777, PREHORN_SECONDS, 30)
            self.assertEqual(w_v2.hero_x.shape, (30, NUM_HEROES, HERO_DIM_V2))
            self.assertEqual(w_v2.map_x.shape, (30, MAX_MAP_TOKENS_V2, MAP_DIM_V2))
            self.assertEqual(w_v2.global_x.shape, (30, GLOBAL_DIM_V2))

            # Verify dataset transforms work cleanly on v2 windows
            rng = np.random.default_rng(0)
            w_masked = apply_ablation_and_masks(
                w_v2, modality="st_only", drop_networth=True, event_tag_masked=True
            )
            self.assertTrue(np.all(w_masked.hero_x[:, :, HERO_INDEX_V2["cl_roshan_dmg_1s"]] == 0.0))
            w_aug = augment_ssl_window(w_v2, rng, macro_dropout_p=1.0, do_t_swap=True)
            self.assertEqual(w_aug.hero_x.shape, w_v2.hero_x.shape)
            w_jit = apply_b2_perturbation(w_v2, "spatial_jitter", 2, rng)
            self.assertEqual(w_jit.hero_x.shape, w_v2.hero_x.shape)

            # Verify full_740_v2 profile selection: strictly Patch 7.40, 0% overlap with B_test
            csv_path = tmp_p / "matches.csv"
            manifest_path = tmp_p / "splits_manifest.json"
            _write_synthetic_matches_csv(csv_path)
            manifest = build_splits_manifest(csv_path, embargo_hours=48)
            write_json(manifest_path, manifest)

            prep = _load_prepare_data_module()
            self.assertEqual(prep.resolve_schema_version("pro_740_v2", None), 2)
            self.assertEqual(prep.resolve_schema_version("full_740_v2", None), 2)
            self.assertEqual(prep.resolve_schema_version("pro_740", None), 1)
            self.assertEqual(prep.resolve_audit_mode(2, None), "causal_v2")
            self.assertEqual(prep.resolve_audit_mode(1, None), "symmetric")

            raw_files = {mid: tmp_p / f"{mid}.jsonl.zst" for mid in range(1000, 2005)}
            pro_740_v2_ids = prep._select_match_ids("pro_740_v2", manifest_path, raw_files)
            full_740_v2_ids = prep._select_match_ids("full_740_v2", manifest_path, raw_files)

            splits_obj = cast(dict[str, dict[str, list[dict[str, object]]]], manifest["splits"])
            b_test_ids = {
                int(cast(int, r["match_id"])) for r in splits_obj["split_b_cross_patch"]["test"]
            }
            dev_excl_ids = {
                int(cast(int, r["match_id"]))
                for r in splits_obj["split_c1_excluded_ssl"]["dev_train_excluded"]
            }

            # full_740_v2 == pro_740_v2 U dev_train_excluded, 0% overlap with B_test (Patch 7.41)
            self.assertTrue(dev_excl_ids.issubset(set(full_740_v2_ids)))
            self.assertTrue(set(pro_740_v2_ids).issubset(set(full_740_v2_ids)))
            self.assertEqual(set(full_740_v2_ids), set(pro_740_v2_ids) | dev_excl_ids)
            self.assertEqual(set(full_740_v2_ids) & b_test_ids, set())
            # Match 2001 (7.40 excluded) included; match 1010 (7.41 B_test) excluded!
            self.assertIn(2001, full_740_v2_ids)
            self.assertNotIn(1010, full_740_v2_ids)

            # Verify cross-league series_group_id collision in dev_train_excluded is dropped cleanly
            b_val_sgid = str(splits_obj["split_b_cross_patch"]["val"][0]["series_group_id"])
            splits_obj["split_c1_excluded_ssl"]["dev_train_excluded"].append(
                {
                    "match_id": 2004,
                    "series_group_id": b_val_sgid,
                    "major_patch": "7.40",
                    "league_tier": "excluded",
                }
            )
            manifest_collision_path = tmp_p / "splits_manifest_collision.json"
            write_json(manifest_collision_path, manifest)
            filtered_ids = prep._select_match_ids("full_740_v2", manifest_collision_path, raw_files)
            self.assertNotIn(2004, filtered_ids)
            self.assertIn(2001, filtered_ids)


class TestAuditRound1Regressions(unittest.TestCase):
    def test_pava_prehorn_after_cl_empty_prehorn_and_cumulative_drift(self) -> None:
        # 1. Pre-horn 30s pause occurring AFTER the last pre-horn cl event (g_t=-50s)
        tick_at_horn = 200.0
        game_start = 220.0
        pauses = [
            (140.0, "CHAT_MESSAGE_PAUSED", -30.0),
            (170.0, "CHAT_MESSAGE_UNPAUSED", -30.0),
        ]
        cl_anchors_pre = [
            (game_start - 50.0, 0.0),  # before pre-horn pause
            (game_start + 100.0, 30.0),  # after horn: raw_minus_ts includes 30s pre-horn pause
        ]
        aln_pre = fit_clock_alignment(
            tick_at_horn=tick_at_horn,
            game_start=game_start,
            pause_events=pauses,
            chatevent_anchors=[],
            st_deaths=[(0, tick_at_horn + 100.2)],
            cl_deaths=[(0, game_start + 100.0)],
            cl_offset_anchors=cl_anchors_pre,
            audit_mode="causal_v2",
        )
        self.assertTrue(aln_pre.passed_audit)
        self.assertAlmostEqual(aln_pre.offset_at_tick(tick_at_horn + 100.0), 0.0, places=3)

        # 2. Empty at_or_before_horn with non-zero d_horn=30.0 + unlogged 20s post-horn pause
        cl_anchors_empty_pre = [
            (game_start + 10.0, 30.0),
            (game_start + 199.5, 30.0),
            (game_start + 200.5, 50.0),
            (game_start + 350.0, 50.0),
        ]
        aln_empty = fit_clock_alignment(
            tick_at_horn=tick_at_horn,
            game_start=game_start,
            pause_events=[],
            chatevent_anchors=[],
            st_deaths=[
                (0, tick_at_horn + 50.2),
                (0, tick_at_horn + 300.2 + 20.0),
            ],
            cl_deaths=[
                (0, game_start + 50.0),
                (0, game_start + 300.0),
            ],
            cl_offset_anchors=cl_anchors_empty_pre,
            audit_mode="causal_v2",
        )
        self.assertTrue(aln_empty.passed_audit)
        self.assertAlmostEqual(aln_empty.offset_at_tick(tick_at_horn + 50.0), 0.0, places=3)
        self.assertAlmostEqual(aln_empty.offset_at_tick(tick_at_horn + 320.0), 20.0, places=3)

        # 3. Cumulative <1s drift (0.0 -> 0.4 -> 0.8 -> 1.2 -> 1.6) must still trigger a knot!
        cl_anchors_drift = [
            (game_start + 10.0, 0.0),
            (game_start + 50.0, 0.4),
            (game_start + 100.0, 0.8),
            (game_start + 150.0, 1.2),
            (game_start + 200.0, 1.6),
        ]
        aln_drift = fit_clock_alignment(
            tick_at_horn=tick_at_horn,
            game_start=game_start,
            pause_events=[],
            chatevent_anchors=[],
            st_deaths=[(0, tick_at_horn + 200.2 + 1.6)],
            cl_deaths=[(0, game_start + 200.0)],
            cl_offset_anchors=cl_anchors_drift,
            audit_mode="causal_v2",
        )
        self.assertTrue(aln_drift.passed_audit)
        self.assertGreaterEqual(aln_drift.offset_at_tick(tick_at_horn + 210.0), 1.2)

    def test_illusion_filtering_aegis_stolen_denied_and_passive_modifier_caps(self) -> None:
        # Verify tightened v2 modifier rules reject passives/auras/bloodrage
        self.assertEqual(classify_modifier_channels_v2("modifier_bloodseeker_bloodrage"), [])
        self.assertEqual(classify_modifier_channels_v2("modifier_item_skadi"), [])
        self.assertEqual(classify_modifier_channels_v2("modifier_riki_permanent_invisibility"), [])
        self.assertEqual(
            classify_modifier_channels_v2("modifier_item_skadi_slow"), [HERO_INDEX_V2["cc_slow"]]
        )
        self.assertEqual(
            classify_modifier_channels_v2("modifier_life_stealer_rage"),
            [HERO_INDEX_V2["buff_debuff_immune"]],
        )

        events = _build_rich_v2_replay(duration_s=120)
        game_start = 120.0
        tick_at_horn = 100.0
        # Remove the real Aegis death at t=80 so pid 0 keeps Aegis past t=60, then inject:
        # - Illusion death of pid 0 at t=60 (isTargetIllusion=True) -> must NOT pop Aegis!
        # - Illusion stun on pid 0 at t=62 (isTargetIllusion=True) -> must NOT paint stun!
        # - CHAT_MESSAGE_AEGIS_STOLEN by pid 5 at t=75 -> transfers Aegis to pid 5!
        # - CHAT_MESSAGE_AEGIS_DENIED at t=95 -> clears Aegis!
        # - Unclosed modifier_teleporting on pid 2 at t=10 (no MODIFIER_REMOVE) -> capped <= 8s!
        # - Passive bloodrage & skadi on pid 2 at t=10 -> ignored!
        # - Late DOTA_COMBATLOG_PURCHASE on pid 4 with targetTeam=0 & valuename="item_blink"
        filtered: list[dict[str, object]] = []
        for ev in events:
            if ev.get("e") == "cl" and ev.get("t") == game_start + 80.0:
                continue
            filtered.append(ev)

        def cl_ev(
            g_t: float,
            ct: str,
            att: str,
            tgt: str,
            inf: str = "",
            extra_pb: dict[str, object] | None = None,
        ) -> dict[str, object]:
            pb: dict[str, object] = {
                "type": ct,
                "timestamp": game_start + g_t,
                "timestampRaw": game_start + g_t,
            }
            if extra_pb:
                pb.update(extra_pb)
            return {"e": "cl", "t": game_start + g_t, "att": att, "tgt": tgt, "inf": inf, "pb": pb}

        filtered.extend(
            [
                # Illusion death on Aegis carrier pid 0 (ursa) at t=60
                cl_ev(
                    60.0,
                    "DOTA_COMBATLOG_DEATH",
                    "npc_dota_hero_gyrocopter",
                    "npc_dota_hero_ursa",
                    extra_pb={
                        "isAttackerHero": True,
                        "isTargetHero": True,
                        "isTargetIllusion": True,
                        "attackerTeam": 3,
                        "targetTeam": 2,
                        "isVisibleRadiant": True,
                        "isVisibleDire": True,
                    },
                ),
                # Illusion stun on pid 0 at t=62
                cl_ev(
                    62.0,
                    "DOTA_COMBATLOG_MODIFIER_ADD",
                    "npc_dota_hero_gyrocopter",
                    "npc_dota_hero_ursa",
                    inf="modifier_stunned",
                    extra_pb={
                        "isAttackerHero": True,
                        "isTargetHero": True,
                        "isTargetIllusion": True,
                        "attackerTeam": 3,
                        "targetTeam": 2,
                    },
                ),
                # Aegis stolen by pid 5 at t=75, then denied at t=95
                {
                    "e": "chatevent",
                    "t": tick_at_horn + 75.0,
                    "pb": {"type": "CHAT_MESSAGE_AEGIS_STOLEN", "time": 75.0, "playerid1": 5},
                },
                {
                    "e": "chatevent",
                    "t": tick_at_horn + 95.0,
                    "pb": {"type": "CHAT_MESSAGE_AEGIS_DENIED", "time": 95.0, "playerid1": 0},
                },
                # Unclosed modifier_teleporting on pid 2 (leshrac) at t=10 + passive modifiers
                cl_ev(
                    10.0,
                    "DOTA_COMBATLOG_MODIFIER_ADD",
                    "npc_dota_hero_leshrac",
                    "npc_dota_hero_leshrac",
                    inf="modifier_teleporting",
                    extra_pb={"isTargetHero": True, "targetTeam": 2},
                ),
                cl_ev(
                    10.0,
                    "DOTA_COMBATLOG_MODIFIER_ADD",
                    "npc_dota_hero_leshrac",
                    "npc_dota_hero_leshrac",
                    inf="modifier_bloodseeker_bloodrage",
                    extra_pb={"isTargetHero": True, "targetTeam": 2},
                ),
                cl_ev(
                    10.0,
                    "DOTA_COMBATLOG_MODIFIER_ADD",
                    "npc_dota_hero_leshrac",
                    "npc_dota_hero_leshrac",
                    inf="modifier_item_skadi",
                    extra_pb={"isTargetHero": True, "targetTeam": 2},
                ),
                # Late purchase on pid 4 (axe) with targetTeam=0 and lowercase valuename
                cl_ev(
                    110.0,
                    "DOTA_COMBATLOG_PURCHASE",
                    "npc_dota_hero_axe",
                    "npc_dota_hero_axe",
                    extra_pb={
                        "isTargetHero": True,
                        "targetTeam": 0,
                        "valuename": "item_blink",
                    },
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            zst_path = Path(tmp) / "101.jsonl.zst"
            _write_events_zst(zst_path, filtered)
            res = extract_match_tensors(zst_path, 101, schema_version=2)
            self.assertFalse(res.quarantined, msg=res.quarantine_reason)
            assert res.hero_x is not None and res.global_x is not None

            # Illusion death at t=60 did NOT pop pid 0's Aegis or record a hero death/stun
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 65, 0, HERO_INDEX_V2["has_aegis"]]), 1.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 60, 0, HERO_INDEX_V2["cl_deaths_1s"]]), 0.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 62, 0, HERO_INDEX_V2["cc_stun"]]), 0.0
            )
            # Aegis stolen at t=75 -> pid 5 holds Aegis, aegis_side=+1.0, clamped <= 1.0
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 80, 5, HERO_INDEX_V2["has_aegis"]]), 1.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 80, 0, HERO_INDEX_V2["has_aegis"]]), 0.0
            )
            self.assertEqual(
                float(res.global_x[PREHORN_SECONDS + 80, GLOBAL_INDEX_V2["aegis_side"]]), 1.0
            )
            self.assertLessEqual(
                float(res.global_x[PREHORN_SECONDS + 75, GLOBAL_INDEX_V2["aegis_time_remaining"]]),
                1.0,
            )
            # Aegis denied at t=95 -> cleared
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 96, 5, HERO_INDEX_V2["has_aegis"]]), 0.0
            )
            self.assertEqual(
                float(res.global_x[PREHORN_SECONDS + 96, GLOBAL_INDEX_V2["aegis_time_remaining"]]),
                0.0,
            )
            # Unclosed teleporting capped at 8s: active at t=12, 0.0 at t=25 and t=100
            self.assertGreater(
                float(res.hero_x[PREHORN_SECONDS + 12, 2, HERO_INDEX_V2["mod_teleporting"]]), 0.9
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 25, 2, HERO_INDEX_V2["mod_teleporting"]]), 0.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 100, 2, HERO_INDEX_V2["mod_teleporting"]]), 0.0
            )
            # Passive bloodrage / skadi did NOT paint buff_debuff_immune / cc_slow
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 12, 2, HERO_INDEX_V2["buff_debuff_immune"]]), 0.0
            )
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 12, 2, HERO_INDEX_V2["cc_slow"]]), 0.0
            )
            # Late purchase with targetTeam=0 kept pid 4 mapped and set item_seen_blink
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 115, 4, HERO_INDEX_V2["item_seen_blink"]]), 1.0
            )

    def test_buyback_zero_lastbuybacktime_defaults_to_480s(self) -> None:
        events = _build_rich_v2_replay(duration_s=620)
        # Force LastBuybackTime=0.0 everywhere while BuybackCooldownTime jumps to 1530.0 at g_s>=100
        for ev in events:
            if ev.get("e") == "st" and ev.get("pid") == 0:
                d = cast(dict[str, object], ev["d"])
                d["LastBuybackTime"] = 0.0

        with tempfile.TemporaryDirectory() as tmp:
            zst_path = Path(tmp) / "102.jsonl.zst"
            _write_events_zst(zst_path, events)
            res = extract_match_tensors(zst_path, 102, schema_version=2)
            self.assertFalse(res.quarantined, msg=res.quarantine_reason)
            assert res.hero_x is not None
            # At t=105s: on ~475s cooldown (NOT ~1525s!), so log1p(475)/7 ~= 0.880 (< 0.95)
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 105, 0, HERO_INDEX_V2["buyback_ready"]]), 0.0
            )
            bb_log = float(res.hero_x[PREHORN_SECONDS + 105, 0, HERO_INDEX_V2["log_buyback_cd_s"]])
            self.assertAlmostEqual(bb_log, float(np.log1p(475.0) / 7.0), places=2)
            # At t=585s (after 480s): buyback ready again!
            self.assertEqual(
                float(res.hero_x[PREHORN_SECONDS + 585, 0, HERO_INDEX_V2["buyback_ready"]]), 1.0
            )

    def test_wk_passive_aura_not_excluded_while_active_is(self) -> None:
        def _make_wk_replay(mod_name: str) -> list[dict[str, object]]:
            events = _build_rich_v2_replay(duration_s=80)
            game_start = 120.0
            # Shift pid 8's cl death to t=39.0 while st.Deaths increments at t=45.0 (+6s lag)
            for ev in events:
                if ev.get("e") == "cl" and ev.get("t") == game_start + 45.0:
                    ev["t"] = game_start + 39.0
                    pb = cast(dict[str, object], ev["pb"])
                    pb["timestamp"] = game_start + 39.0
                    pb["timestampRaw"] = game_start + 39.0
            events.append(
                {
                    "e": "cl",
                    "t": game_start + 39.0,
                    "att": "npc_dota_hero_viper",
                    "tgt": "npc_dota_hero_viper",
                    "inf": mod_name,
                    "pb": {
                        "type": "DOTA_COMBATLOG_MODIFIER_ADD",
                        "isTargetHero": True,
                        "isTargetIllusion": False,
                        "targetTeam": 3,
                        "timestamp": game_start + 39.0,
                        "timestampRaw": game_start + 39.0,
                    },
                }
            )
            return events

        with tempfile.TemporaryDirectory() as tmp:
            p_passive = Path(tmp) / "passive.jsonl.zst"
            p_active = Path(tmp) / "active.jsonl.zst"
            _write_events_zst(
                p_passive, _make_wk_replay("modifier_skeleton_king_reincarnation_scepter")
            )
            _write_events_zst(
                p_active, _make_wk_replay("modifier_skeleton_king_reincarnation_scepter_active")
            )

            res_passive = extract_match_tensors(p_passive, 201, schema_version=2)
            res_active = extract_match_tensors(p_active, 202, schema_version=2)
            self.assertTrue(res_passive.quarantined)
            assert res_passive.alignment is not None
            self.assertEqual(res_passive.alignment.n_wraith_delay_excluded, 0)

            self.assertFalse(res_active.quarantined, msg=res_active.quarantine_reason)
            assert res_active.alignment is not None
            self.assertEqual(res_active.alignment.n_wraith_delay_excluded, 1)

    def test_map_overflow_odd_slot_symmetry_and_wave_t_swap(self) -> None:
        # Build a >80 token replay with 3 runes (odd!) + 2 centroids + 40 sentries (20R+20D)
        def _make_overflow_replay(*, swap_sides: bool) -> list[dict[str, object]]:
            events = _build_rich_v2_replay(duration_s=60, swap_sides=swap_sides)
            # Drop 1 rune (idx=7003) -> 1+3+38+10+3+2 = 57 non-sentry tokens -> 23 odd slots left!
            events = [ev for ev in events if not (ev.get("e") == "rune" and ev.get("idx") == 7003)]
            tick_at_horn = 100.0
            for side_idx, raw_team in enumerate((2, 3)):
                sgn = -1.0 if raw_team == 2 else 1.0
                team = (3 if raw_team == 2 else 2) if swap_sides else raw_team
                for extra_i in range(15):
                    sx = COORD_CENTER + sgn * (1500.0 + 180.0 * extra_i)
                    sy = COORD_CENTER - sgn * (900.0 + 120.0 * extra_i)
                    if swap_sides:
                        sx = 2.0 * COORD_CENTER - sx
                        sy = 2.0 * COORD_CENTER - sy
                    events.append(
                        {
                            "e": "ward",
                            "act": "spawn",
                            "kind": "sen",
                            "idx": 8000 + side_idx * 100 + extra_i,
                            "team": team,
                            "t": tick_at_horn + 5.0,
                            "x": sx,
                            "y": sy,
                        }
                    )
            return events

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "ov1.jsonl.zst"
            p2 = Path(tmp) / "ov2.jsonl.zst"
            _write_events_zst(p1, _make_overflow_replay(swap_sides=False))
            _write_events_zst(p2, _make_overflow_replay(swap_sides=True))

            r1 = extract_match_tensors(p1, 301, schema_version=2)
            r2 = extract_match_tensors(p2, 302, schema_version=2)
            assert r1.map_x is not None and r1.map_mask is not None
            assert r2.map_x is not None and r2.map_mask is not None
            assert r1.hero_x is not None and r1.edges_cl is not None and r1.global_x is not None

            f10 = PREHORN_SECONDS + 10
            n1 = int(r1.map_mask[f10].sum())
            n2 = int(r2.map_mask[f10].sum())
            # 57 non-sentry + 22 paired sentries (11R+11D; 23rd odd slot dropped) = 79
            self.assertEqual(n1, 79)
            self.assertEqual(n2, 79)

            rows1 = r1.map_x[f10, :n1]
            # All 3 runes and 2 centroids survived ahead of excess sentries!
            self.assertEqual(int(np.sum(rows1[:, MAP_INDEX_V2["is_rune_token"]] > 0.5)), 3)
            self.assertEqual(int(np.sum(rows1[:, MAP_INDEX_V2["is_farm_or_ping_token"]] > 0.5)), 2)
            # Equal Radiant and Dire ward counts (5 obs + 11 sen = 16 each!)
            is_ward = rows1[:, MAP_INDEX_V2["is_ward"]] > 0.5
            self.assertEqual(int(np.sum(is_ward & (rows1[:, MAP_INDEX_V2["side"]] < -0.5))), 16)
            self.assertEqual(int(np.sum(is_ward & (rows1[:, MAP_INDEX_V2["side"]] > 0.5))), 16)

            # Exact T_swap map-token set equality (including waves!)
            _, m_swapped, _, _ = apply_t_swap_window(
                r1.hero_x.astype(np.float32),
                r1.map_x.astype(np.float32),
                r1.edges_cl.astype(np.float32),
                r1.global_x.astype(np.float32),
            )
            set1 = sorted(tuple(round(float(v), 2) for v in row) for row in m_swapped[f10, :n1])
            set2 = sorted(
                tuple(round(float(v), 2) for v in row)
                for row in r2.map_x[f10, :n2].astype(np.float32)
            )
            self.assertEqual(set1, set2)

            # Verify wave_top <-> wave_bot swap is bit-for-bit involution in fp16, fp32, and fp64
            for dt in (np.float16, np.float32, np.float64):
                h_t = np.zeros((2, NUM_HEROES, HERO_DIM_V2), dtype=dt)
                m_t = np.zeros((2, 3, MAP_DIM_V2), dtype=dt)
                m_t[:, :, MAP_INDEX_V2["is_wave"]] = dt(1.0)
                m_t[:, 0, MAP_INDEX_V2["type_id_norm"]] = dt(7.0 / 11.0)
                m_t[:, 1, MAP_INDEX_V2["type_id_norm"]] = dt(8.0 / 11.0)
                m_t[:, 2, MAP_INDEX_V2["type_id_norm"]] = dt(9.0 / 11.0)
                e_t = np.zeros((2, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=dt)
                g_t = np.zeros((2, GLOBAL_DIM_V2), dtype=dt)

                h1_t, m1_t, e1_t, g1_t = apply_t_swap_window(h_t, m_t, e_t, g_t)
                self.assertAlmostEqual(float(m1_t[0, 0, 0]), 9.0 / 11.0, places=3)
                self.assertAlmostEqual(float(m1_t[0, 1, 0]), 8.0 / 11.0, places=3)
                self.assertAlmostEqual(float(m1_t[0, 2, 0]), 7.0 / 11.0, places=3)
                _, m2_t, _, _ = apply_t_swap_window(h1_t, m1_t, e1_t, g1_t)
                np.testing.assert_array_equal(m2_t, m_t)

    def test_streaming_sharded_dataset_writer_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            p1 = tmp_p / "m1.jsonl.zst"
            p2 = tmp_p / "m2.jsonl.zst"
            p_bad = tmp_p / "bad.jsonl.zst"
            _write_events_zst(p1, _build_rich_v2_replay(duration_s=60))
            _write_events_zst(p2, _build_rich_v2_replay(duration_s=60, swap_sides=True))
            _write_events_zst(
                p_bad, [{"e": "ping", "t": 1.0, "pb": {}}]
            )  # missing meta -> quarantined

            r1 = extract_match_tensors(p1, 501, schema_version=2)
            r2 = extract_match_tensors(p2, 502, schema_version=2)
            r_bad = extract_match_tensors(p_bad, 503, schema_version=2)
            results = [r1, r_bad, r2]

            batch_dir = tmp_p / "batch"
            stream_dir = tmp_p / "stream"
            audit_batch = write_sharded_dataset(results, batch_dir, shard_size=1)

            writer = ShardedDatasetWriter(stream_dir, shard_size=1, schema_version=2)
            for res in results:
                writer.add(res)
            audit_stream = writer.finalize()

            self.assertEqual(audit_batch, audit_stream)
            self.assertEqual(
                read_json(batch_dir / "index.json"), read_json(stream_dir / "index.json")
            )
            self.assertEqual(
                (batch_dir / "quarantine_matches.csv").read_text(encoding="utf-8"),
                (stream_dir / "quarantine_matches.csv").read_text(encoding="utf-8"),
            )
            for shard_name in ("shard_0000", "shard_0001"):
                for fname in (
                    "hero_x.npy",
                    "map_x.npy",
                    "map_mask.npy",
                    "edges_cl.npy",
                    "global_x.npy",
                ):
                    np.testing.assert_array_equal(
                        np.load(batch_dir / shard_name / fname),
                        np.load(stream_dir / shard_name / fname),
                    )


if __name__ == "__main__":
    unittest.main()
