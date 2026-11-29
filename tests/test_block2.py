"""Block 2 CPU unit tests: two-clock PAVA pause alignment and sharded .npy ETL."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import orjson
import zstandard

from moba2vec.clock_align import fit_clock_alignment, pava_non_decreasing
from moba2vec.etl import classify_modifier_channel, extract_match_tensors, write_sharded_dataset
from moba2vec.schema import (
    EDGE_CL_DIM,
    GLOBAL_DIM,
    HERO_DIM,
    HERO_INDEX,
    MAP_TOKEN_DIM,
    MAX_MAP_TOKENS,
    NUM_HEROES,
    PREHORN_SECONDS,
)


def _write_synthetic_replay_zst(path: Path, *, with_pause: bool = True) -> None:
    """Write a minimal valid .jsonl.zst replay with optional 60s pause and combat/map streams."""
    tick_at_horn = 100.0
    game_start = 120.0
    pause_tick = 130.0
    pause_dur = 60.0 if with_pause else 0.0
    unpause_tick = pause_tick + pause_dur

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

    events: list[dict[str, object]] = [
        {
            "e": "meta",
            "v": 4,
            "tick_at_horn": tick_at_horn,
            "game_start": game_start,
            "heroes": {str(i): i + 1 for i in range(10)},
        }
    ]

    # Simulate game seconds t_game in [0..60]
    for g_s in range(0, 61):
        # Convert game time to demo tick (inserting pause after g_s == 30)
        offset = pause_dur if (with_pause and g_s > 30) else 0.0
        tick_t = tick_at_horn + float(g_s) + offset
        for pid in range(10):
            base_x = 10000.0 + 100.0 * pid + 20.0 * g_s
            base_y = 10000.0 + 100.0 * pid + 15.0 * g_s
            deaths_val = 1 if (pid == 8 and g_s >= 45) else 0
            events.append(
                {
                    "e": "st",
                    "t": tick_t,
                    "pid": pid,
                    "d": {
                        "x": base_x,
                        "y": base_y,
                        "hp": 600,
                        "maxhp": 700 + pid * 10,
                        "mana": 300,
                        "maxmana": 400,
                        "life": 0,
                        "NetWorth": 600 + 10 * g_s + 50 * pid,
                        "TotalEarnedXP": 100 + 12 * g_s,
                        "LastHitCount": pid * 3 + g_s // 5,
                        "Deaths": deaths_val,
                        "Kills": 1 if (pid == 0 and g_s >= 45) else 0,
                        "CommandsIssued": 5 * g_s,
                    },
                }
            )

        # Insert pause ticks and chat events at g_s == 30
        if with_pause and g_s == 30:
            events.append(
                {
                    "e": "chatevent",
                    "t": pause_tick,
                    "pb": {"type": "CHAT_MESSAGE_PAUSED", "time": 30.0, "playerid1": 0},
                }
            )
            events.append(
                {
                    "e": "chatevent",
                    "t": unpause_tick,
                    "pb": {"type": "CHAT_MESSAGE_UNPAUSED", "time": 30.0, "playerid1": 6},
                }
            )

    # Chat anchor after pause (Roshan / Aegis)
    events.append(
        {
            "e": "chatevent",
            "t": tick_at_horn + 50.0 + pause_dur,
            "pb": {"type": "CHAT_MESSAGE_AEGIS", "time": 50.0, "playerid1": 0, "value": 0},
        }
    )

    # Combat log: identify all 10 heroes via lastHits + damage + real stun + death at g_s=45
    for pid, h_name in enumerate(hero_names):
        team = 2 if pid < 5 else 3
        events.append(
            {
                "e": "cl",
                "t": game_start + 55.0,
                "att": h_name,
                "tgt": "npc_dota_creep_goodguys_melee",
                "pb": {
                    "type": "DOTA_COMBATLOG_DAMAGE",
                    "isAttackerHero": True,
                    "isAttackerIllusion": False,
                    "isTargetHero": False,
                    "attackerTeam": team,
                    "lastHits": pid * 3 + 12,
                    "value": 50,
                    "isVisibleRadiant": True,
                    "isVisibleDire": True,
                },
            }
        )

    # Hero-hero damage & real 2.0s stun interval (g_s = 40.0 -> 42.0) on pid=8
    events.append(
        {
            "e": "cl",
            "t": game_start + 40.0,
            "att": hero_names[0],
            "tgt": hero_names[8],
            "inf": "modifier_stunned",
            "pb": {
                "type": "DOTA_COMBATLOG_MODIFIER_ADD",
                "isAttackerHero": True,
                "isTargetHero": True,
                "attackerTeam": 2,
                "targetTeam": 3,
                "isVisibleRadiant": True,
                "isVisibleDire": True,
            },
        }
    )
    events.append(
        {
            "e": "cl",
            "t": game_start + 42.0,
            "att": hero_names[0],
            "tgt": hero_names[8],
            "inf": "modifier_stunned",
            "pb": {
                "type": "DOTA_COMBATLOG_MODIFIER_REMOVE",
                "isAttackerHero": True,
                "isTargetHero": True,
                "attackerTeam": 2,
                "targetTeam": 3,
                "isVisibleRadiant": True,
                "isVisibleDire": True,
            },
        }
    )
    events.append(
        {
            "e": "cl",
            "t": game_start + 45.2,
            "att": hero_names[0],
            "tgt": hero_names[8],
            "pb": {
                "type": "DOTA_COMBATLOG_DEATH",
                "isAttackerHero": True,
                "isTargetHero": True,
                "isTargetIllusion": False,
                "attackerTeam": 2,
                "targetTeam": 3,
                "assistPlayers": [1],
                "isVisibleRadiant": True,
                "isVisibleDire": True,
            },
        }
    )

    # Ward, Tower, Ping, and 4 creepdeaths (1 missing position -> 0.25 missing frac)
    events.append(
        {
            "e": "ward",
            "act": "spawn",
            "kind": "obs",
            "idx": 100,
            "team": 2,
            "t": tick_at_horn + 10.0,
            "x": 16000,
            "y": 16000,
        }
    )
    events.append(
        {
            "e": "unit",
            "cls": "BaseNPC_Tower",
            "idx": 200,
            "team": 2,
            "t": tick_at_horn + 1.0,
            "x": 12400,
            "y": 10300,
            "hp": 1800,
            "maxhp": 1800,
        }
    )
    events.append(
        {
            "e": "ping",
            "t": tick_at_horn + 12.0,
            "pb": {"playerId": 0, "locationPing": {"x": -1000, "y": -1000}},
        }
    )
    for i in range(4):
        cd: dict[str, object] = {"e": "creepdeath", "t": tick_at_horn + 20.0 + i, "team": 2}
        if i < 3:
            cd["x"] = 16000 + i * 50
            cd["y"] = 16000 + i * 50
        events.append(cd)

    cctx = zstandard.ZstdCompressor()
    with path.open("wb") as raw_f, cctx.stream_writer(raw_f) as writer:
        for ev in events:
            writer.write(orjson.dumps(ev) + b"\n")


class TestClockAlignment(unittest.TestCase):
    def test_pava_enforces_monotonicity(self) -> None:
        out = pava_non_decreasing([0.0, 10.0, 6.0, 20.0], [100.0, 1.0, 1.0, 1.0])
        self.assertEqual(out[0], 0.0)
        self.assertAlmostEqual(out[1], 8.0)
        self.assertAlmostEqual(out[2], 8.0)
        self.assertAlmostEqual(out[3], 20.0)

    def test_multiple_pauses_and_aegis_death_audit(self) -> None:
        # Two pauses: 45s at game_t=300 and 120s at game_t=900 (total offset 165s)
        tick_at_horn = 500.0
        game_start = 520.0
        pauses = [
            (800.0, "CHAT_MESSAGE_PAUSED", 300.0),
            (845.0, "CHAT_MESSAGE_UNPAUSED", 300.0),
            (1445.0, "CHAT_MESSAGE_PAUSED", 900.0),
            (1565.0, "CHAT_MESSAGE_UNPAUSED", 900.0),
        ]
        chat_anchors = [
            (600.0, 100.0),
            (1045.0, 500.0),  # offset = 45
            (1865.0, 1200.0),  # offset = 165
        ]
        st_deaths = [
            (0, 500.0 + 150.3),  # pre-pause
            (0, 500.0 + 600.4 + 45.0),  # after pause 1
            (0, 500.0 + 1300.2 + 165.0),  # after pause 2
        ]
        cl_deaths = [
            (0, 520.0 + 150.0),
            (0, 520.0 + 400.0),  # extra Aegis death (does not increment st.Deaths)
            (0, 520.0 + 600.0),
            (0, 520.0 + 1300.0),
        ]
        aln = fit_clock_alignment(
            tick_at_horn=tick_at_horn,
            game_start=game_start,
            pause_events=pauses,
            chatevent_anchors=chat_anchors,
            st_deaths=st_deaths,
            cl_deaths=cl_deaths,
            max_allowed_error_s=1.0,
        )
        self.assertTrue(aln.passed_audit)
        self.assertEqual(len(aln.pause_intervals), 2)
        self.assertLessEqual(aln.max_death_error_s, 0.5)
        self.assertAlmostEqual(aln.offset_at_tick(1900.0), 165.0, places=3)
        self.assertTrue(aln.is_in_pause(820.0))
        self.assertFalse(aln.is_in_pause(850.0))

    def test_corrupt_clock_fails_audit(self) -> None:
        aln = fit_clock_alignment(
            tick_at_horn=100.0,
            game_start=100.0,
            pause_events=[],
            chatevent_anchors=[],
            st_deaths=[(0, 350.0)],
            cl_deaths=[(0, 300.0)],
            max_allowed_error_s=1.0,
        )
        self.assertFalse(aln.passed_audit)
        self.assertGreater(aln.max_death_error_s, 40.0)


class TestETLAndShards(unittest.TestCase):
    def test_modifier_taxonomy(self) -> None:
        self.assertEqual(classify_modifier_channel("modifier_stunned"), HERO_INDEX["cc_stun"])
        self.assertEqual(
            classify_modifier_channel("modifier_smoke_of_deceit"), HERO_INDEX["buff_smoke"]
        )
        self.assertIsNone(classify_modifier_channel("modifier_tower_aura_bonus"))

    def test_etl_end_to_end_with_pause_and_memmap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zst_path = Path(tmp) / "999999.jsonl.zst"
            shard_dir = Path(tmp) / "shards"
            _write_synthetic_replay_zst(zst_path, with_pause=True)

            res = extract_match_tensors(zst_path, 999999, max_death_error_s=1.0)
            self.assertFalse(res.quarantined, msg=res.quarantine_reason)
            self.assertIsNotNone(res.alignment)
            assert res.alignment is not None
            self.assertEqual(len(res.alignment.pause_intervals), 1)
            self.assertLessEqual(res.alignment.max_death_error_s, 0.5)
            self.assertEqual(res.num_frames, PREHORN_SECONDS + 60 + 1)
            self.assertAlmostEqual(res.creepdeath_missing_frac, 0.25, places=4)

            assert res.hero_x is not None
            # Verify 2.0s real stun interval landed at g_s = 40 and 41 on pid=8
            stun_ch = HERO_INDEX["cc_stun"]
            self.assertGreater(float(res.hero_x[PREHORN_SECONDS + 40, 8, stun_ch]), 0.9)
            self.assertGreater(float(res.hero_x[PREHORN_SECONDS + 41, 8, stun_ch]), 0.9)
            self.assertEqual(float(res.hero_x[PREHORN_SECONDS + 39, 8, stun_ch]), 0.0)

            # Verify sharded .npy memmap round-trip
            audit = write_sharded_dataset([res], shard_dir, shard_size=16)
            self.assertEqual(audit["num_accepted"], 1)
            self.assertEqual(audit["num_quarantined"], 0)

            mm_hero = np.lib.format.open_memmap(shard_dir / "shard_0000" / "hero_x.npy", mode="r")
            mm_map = np.lib.format.open_memmap(shard_dir / "shard_0000" / "map_x.npy", mode="r")
            mm_edge = np.lib.format.open_memmap(shard_dir / "shard_0000" / "edges_cl.npy", mode="r")
            mm_glob = np.lib.format.open_memmap(shard_dir / "shard_0000" / "global_x.npy", mode="r")

            self.assertEqual(mm_hero.shape, (res.num_frames, NUM_HEROES, HERO_DIM))
            self.assertEqual(mm_map.shape, (res.num_frames, MAX_MAP_TOKENS, MAP_TOKEN_DIM))
            self.assertEqual(mm_edge.shape, (res.num_frames, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM))
            self.assertEqual(mm_glob.shape, (res.num_frames, GLOBAL_DIM))
            self.assertEqual(mm_hero.dtype, np.float16)
            self.assertTrue(np.isfinite(mm_hero).all())


if __name__ == "__main__":
    unittest.main()
