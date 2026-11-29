"""Streaming .jsonl.zst ETL into sharded float16 .npy memmap tensors (D2, D3, D4)."""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import orjson
import zstandard
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from moba2vec.clock_align import ClockAlignment, fit_clock_alignment
from moba2vec.config import write_json
from moba2vec.schema import (
    COORD_CENTER,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    GLOBAL_INDEX,
    HERO_DIM,
    HERO_INDEX,
    MAP_INDEX,
    MAP_TOKEN_DIM,
    MAP_TYPE_INDEX,
    MAX_MAP_TOKENS,
    NUM_HEROES,
    PREHORN_SECONDS,
    normalize_entity_coords,
    normalize_origin_coords,
)

# Radiant fountain approx (-0.818, -0.818), Dire fountain approx (+0.818, +0.818)
RADIANT_BASE_XY: tuple[float, float] = (-0.818, -0.818)
DIRE_BASE_XY: tuple[float, float] = (0.818, 0.818)
TP_JUMP_THRESHOLD: float = 0.25  # ~2048 Dota units in 1 second

# Compact keyword taxonomy for real modifier intervals -> 11 hero CC/buff channels
_MODIFIER_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cc_stun", ("stun", "bashed", "ravage", "black_hole", "chronosphere", "fiends_grip")),
    ("cc_hex", ("hex", "sheepstick", "voodoo")),
    ("cc_root_leash", ("root", "entangle", "ensnare", "leash", "frostbite", "overgrowth")),
    ("cc_silence_mute", ("silence", "mute", "doom", "global_silence", "orchid", "bloodthorn")),
    ("cc_disarm", ("disarm", "halberd", "deafening_blast_disarm")),
    ("cc_break", ("break", "silver_edge_debuff", "viper_nethertoxin")),
    ("cc_taunt_fear", ("taunt", "berserkers_call", "fear", "savage_roar", "terrorize")),
    ("cc_slow", ("slow", "chill", "skadi", "venom", "poison", "shivas_guard_blast")),
    ("buff_debuff_immune", ("black_king_bar_immune", "magic_immune", "debuff_immune", "rage")),
    ("buff_invisible", ("invisible", "shadow_blade", "silver_edge_windwalk", "glimmer_cape_fade")),
    ("buff_smoke", ("smoke_of_deceit",)),
)


def classify_modifier_channel(inflictor: str) -> int | None:
    """Map a Source-2 modifier name to its hero schema channel index, or None."""
    low = inflictor.lower()
    for ch_name, keywords in _MODIFIER_RULES:
        for kw in keywords:
            if kw in low:
                return HERO_INDEX[ch_name]
    return None


def iter_replay_events(path: Path) -> Iterator[dict[str, object]]:
    """Stream JSONL events directly from a .jsonl.zst replay dump."""
    dctx = zstandard.ZstdDecompressor()
    with path.open("rb") as raw_f, dctx.stream_reader(raw_f) as reader:
        buf = io.BufferedReader(reader)
        for line in buf:
            if not line.strip():
                continue
            obj: object = orjson.loads(line)
            if isinstance(obj, dict):
                yield cast(dict[str, object], obj)


def _as_float(val: object, default: float = 0.0) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    return default


def _as_int(val: object, default: int = 0) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(val)
    return default


def _as_str(val: object, default: str = "") -> str:
    return val if isinstance(val, str) else default


def _as_dict(val: object) -> dict[str, object]:
    return cast(dict[str, object], val) if isinstance(val, dict) else {}


def _match_cl_heroes_to_pids(
    st_max_lh: dict[int, int],
    st_max_deaths: dict[int, int],
    st_init_maxhp: dict[int, int],
    cl_hero_team: dict[str, int],
    cl_max_lh: dict[str, int],
    cl_deaths_count: dict[str, int],
    cl_init_hp: dict[str, int],
) -> dict[str, int]:
    """Match combat-log hero names to pid 0..9 within each team via min-cost assignment."""
    mapping: dict[str, int] = {}
    for team_id, pids in ((2, [0, 1, 2, 3, 4]), (3, [5, 6, 7, 8, 9])):
        names = sorted(h for h, t in cl_hero_team.items() if t == team_id)
        if not names:
            continue
        n_rows = len(names)
        cost = np.zeros((n_rows, len(pids)), dtype=np.float64)
        for r_i, h_name in enumerate(names):
            for c_i, pid in enumerate(pids):
                lh_diff = abs(cl_max_lh.get(h_name, 0) - st_max_lh.get(pid, 0))
                d_diff = abs(cl_deaths_count.get(h_name, 0) - st_max_deaths.get(pid, 0))
                hp_diff = abs(cl_init_hp.get(h_name, 0) - st_init_maxhp.get(pid, 0))
                cost[r_i, c_i] = 10.0 * lh_diff + 25.0 * d_diff + 0.05 * hp_diff
        row_ind, col_ind = linear_sum_assignment(cost)
        for r_i, c_i in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
            mapping[names[r_i]] = pids[c_i]
    return mapping


@dataclass
class MatchETLResult:
    """Output tensors and audit metadata for a single processed match."""

    match_id: int
    quarantined: bool
    quarantine_reason: str
    num_frames: int
    duration_s: int
    alignment: ClockAlignment | None
    hero_x: NDArray[np.float16] | None
    map_x: NDArray[np.float16] | None
    map_mask: NDArray[np.uint8] | None
    edges_cl: NDArray[np.float16] | None
    global_x: NDArray[np.float16] | None
    hero_ids: tuple[int, ...]
    creepdeath_missing_frac: float


def _asinh(x: float) -> float:
    return math.asinh(x)


def _lane_of_xy(nx: float, ny: float) -> int:
    """Classify normalized [-1, 1]^2 point into lane index: 0=Top, 1=Mid, 2=Bot."""
    if abs(nx - ny) <= 0.28:
        return 1  # Mid diagonal
    if ny > nx:
        return 0  # Top-left triangle (Top lane)
    return 2  # Bottom-right triangle (Bot lane)


def extract_match_tensors(
    path: Path,
    match_id: int,
    *,
    max_death_error_s: float = 1.0,
) -> MatchETLResult:
    """Parse one .jsonl.zst replay into synchronized 1 Hz float16 tensors."""
    meta: dict[str, object] | None = None
    st_events: list[tuple[float, int, dict[str, object]]] = []
    cl_events: list[tuple[float, dict[str, object]]] = []
    ward_events: list[tuple[float, dict[str, object]]] = []
    unit_events: list[tuple[float, dict[str, object]]] = []
    creep_events: list[tuple[float, int, float | None, float | None]] = []
    neutral_events: list[tuple[float, float, float]] = []
    rune_events: list[tuple[float, dict[str, object]]] = []
    ping_events: list[tuple[float, int, float, float]] = []
    pause_events: list[tuple[float, str, float]] = []
    chatevent_anchors: list[tuple[float, float]] = []
    chat_signals: list[tuple[float, str, int, int]] = []  # (game_t, type, pid1, val)

    st_max_lh: dict[int, int] = defaultdict(int)
    st_max_deaths: dict[int, int] = defaultdict(int)
    st_init_maxhp: dict[int, int] = {}
    st_prev_deaths: dict[int, int] = {}
    st_deaths: list[tuple[int, float]] = []

    cl_hero_team: dict[str, int] = {}
    cl_max_lh: dict[str, int] = defaultdict(int)
    cl_deaths_count: dict[str, int] = defaultdict(int)
    cl_init_hp: dict[str, int] = {}
    cl_raw_hero_deaths: list[tuple[str, float]] = []

    for ev in iter_replay_events(path):
        e = _as_str(ev.get("e"))
        t = _as_float(ev.get("t"))
        if e == "meta":
            meta = ev
        elif e == "st":
            pid = _as_int(ev.get("pid"), -1)
            if 0 <= pid < NUM_HEROES:
                d = _as_dict(ev.get("d"))
                st_events.append((t, pid, d))
                if "LastHitCount" in d:
                    st_max_lh[pid] = max(st_max_lh[pid], _as_int(d["LastHitCount"]))
                if "maxhp" in d and pid not in st_init_maxhp:
                    mhp = _as_int(d["maxhp"])
                    if mhp > 0:
                        st_init_maxhp[pid] = mhp
                if "Deaths" in d:
                    dc = _as_int(d["Deaths"])
                    st_max_deaths[pid] = max(st_max_deaths[pid], dc)
                    if pid in st_prev_deaths and dc > st_prev_deaths[pid]:
                        st_deaths.append((pid, t))
                    st_prev_deaths[pid] = dc
        elif e == "cl":
            pb = _as_dict(ev.get("pb"))
            ct = _as_str(pb.get("type"))
            att = _as_str(ev.get("att"))
            tgt = _as_str(ev.get("tgt"))
            is_tgt_hero = bool(pb.get("isTargetHero")) and not bool(pb.get("isTargetIllusion"))
            is_att_hero = bool(pb.get("isAttackerHero")) and not bool(pb.get("isAttackerIllusion"))
            if is_tgt_hero and tgt.startswith("npc_dota_hero_"):
                cl_hero_team[tgt] = _as_int(pb.get("targetTeam"))
                if tgt not in cl_init_hp:
                    hpv = _as_int(pb.get("health"))
                    if hpv > 0:
                        cl_init_hp[tgt] = hpv
                if ct == "DOTA_COMBATLOG_DEATH":
                    cl_deaths_count[tgt] += 1
                    cl_raw_hero_deaths.append((tgt, t))
            if is_att_hero and att.startswith("npc_dota_hero_"):
                cl_hero_team[att] = _as_int(pb.get("attackerTeam"))
                if "lastHits" in pb:
                    cl_max_lh[att] = max(cl_max_lh[att], _as_int(pb["lastHits"]))
            if ct in {
                "DOTA_COMBATLOG_DAMAGE",
                "DOTA_COMBATLOG_HEAL",
                "DOTA_COMBATLOG_DEATH",
                "DOTA_COMBATLOG_MODIFIER_ADD",
                "DOTA_COMBATLOG_MODIFIER_REMOVE",
                "DOTA_COMBATLOG_ABILITY",
                "DOTA_COMBATLOG_ITEM",
                "DOTA_COMBATLOG_PURCHASE",
            }:
                cl_events.append((t, ev))
        elif e == "ward":
            ward_events.append((t, ev))
        elif e == "unit":
            unit_events.append((t, ev))
        elif e == "creepdeath":
            team = _as_int(ev.get("team"))
            x_raw = ev.get("x")
            y_raw = ev.get("y")
            if isinstance(x_raw, (int, float)) and isinstance(y_raw, (int, float)):
                creep_events.append((t, team, float(x_raw), float(y_raw)))
            else:
                creep_events.append((t, team, None, None))
        elif e == "neutraldeath":
            x_raw = ev.get("x")
            y_raw = ev.get("y")
            if isinstance(x_raw, (int, float)) and isinstance(y_raw, (int, float)):
                neutral_events.append((t, float(x_raw), float(y_raw)))
        elif e == "rune":
            rune_events.append((t, ev))
        elif e == "ping":
            pb = _as_dict(ev.get("pb"))
            loc = _as_dict(pb.get("locationPing"))
            pid = _as_int(pb.get("playerId"), -1)
            if 0 <= pid < NUM_HEROES and "x" in loc and "y" in loc:
                ping_events.append((t, pid, _as_float(loc["x"]), _as_float(loc["y"])))
        elif e == "chatevent":
            pb = _as_dict(ev.get("pb"))
            ctype = _as_str(pb.get("type"))
            g_time = _as_float(pb.get("time"), float("nan"))
            if not math.isnan(g_time):
                if ctype in ("CHAT_MESSAGE_PAUSED", "CHAT_MESSAGE_UNPAUSED"):
                    pause_events.append((t, ctype, g_time))
                else:
                    chatevent_anchors.append((t, g_time))
                chat_signals.append(
                    (g_time, ctype, _as_int(pb.get("playerid1"), -1), _as_int(pb.get("value"), 0))
                )

    if meta is None or not st_events:
        return MatchETLResult(
            match_id=match_id,
            quarantined=True,
            quarantine_reason="missing_meta_or_st",
            num_frames=0,
            duration_s=0,
            alignment=None,
            hero_x=None,
            map_x=None,
            map_mask=None,
            edges_cl=None,
            global_x=None,
            hero_ids=(),
            creepdeath_missing_frac=0.0,
        )

    tick_at_horn = _as_float(meta.get("tick_at_horn"))
    game_start = _as_float(meta.get("game_start"))
    heroes_map = _as_dict(meta.get("heroes"))
    hero_ids = tuple(_as_int(heroes_map.get(str(p)), 0) for p in range(NUM_HEROES))

    name_to_pid = _match_cl_heroes_to_pids(
        st_max_lh=st_max_lh,
        st_max_deaths=st_max_deaths,
        st_init_maxhp=st_init_maxhp,
        cl_hero_team=cl_hero_team,
        cl_max_lh=cl_max_lh,
        cl_deaths_count=cl_deaths_count,
        cl_init_hp=cl_init_hp,
    )

    cl_deaths_pid: list[tuple[int, float]] = [
        (name_to_pid[h], cl_t) for h, cl_t in cl_raw_hero_deaths if h in name_to_pid
    ]

    alignment = fit_clock_alignment(
        tick_at_horn=tick_at_horn,
        game_start=game_start,
        pause_events=pause_events,
        chatevent_anchors=chatevent_anchors,
        st_deaths=st_deaths,
        cl_deaths=cl_deaths_pid,
        max_allowed_error_s=max_death_error_s,
    )

    if not alignment.passed_audit:
        return MatchETLResult(
            match_id=match_id,
            quarantined=True,
            quarantine_reason=f"clock_error_{alignment.max_death_error_s:.3f}s",
            num_frames=0,
            duration_s=0,
            alignment=alignment,
            hero_x=None,
            map_x=None,
            map_mask=None,
            edges_cl=None,
            global_x=None,
            hero_ids=hero_ids,
            creepdeath_missing_frac=0.0,
        )

    # Determine valid game-time horizon [-PREHORN_SECONDS, duration_s]
    max_game_t = max(
        alignment.tick_to_game(t) for t, _, _ in st_events if not alignment.is_in_pause(t)
    )
    duration_s = max(1, int(math.floor(max_game_t)))
    total_frames = PREHORN_SECONDS + duration_s + 1

    def to_idx(game_t: float) -> int | None:
        idx = int(math.floor(game_t)) + PREHORN_SECONDS
        if 0 <= idx < total_frames:
            return idx
        return None

    # -----------------------------------------------------------------------
    # 1. Reconstruct 1 Hz hero state from `st` deltas
    # -----------------------------------------------------------------------
    hero_x = np.zeros((total_frames, NUM_HEROES, HERO_DIM), dtype=np.float32)
    edges_cl = np.zeros((total_frames, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=np.float32)
    global_x = np.zeros((total_frames, GLOBAL_DIM), dtype=np.float32)
    map_x = np.zeros((total_frames, MAX_MAP_TOKENS, MAP_TOKEN_DIM), dtype=np.float32)
    map_mask = np.zeros((total_frames, MAX_MAP_TOKENS), dtype=np.uint8)

    # Group st deltas by frame index
    st_by_frame: dict[int, list[tuple[int, dict[str, object]]]] = defaultdict(list)
    for tick_t, pid, d in st_events:
        if alignment.is_in_pause(tick_t):
            continue
        g_t = alignment.tick_to_game(tick_t)
        f_idx = int(math.floor(g_t)) + PREHORN_SECONDS
        if f_idx < 0:
            # Apply pre-window initialization directly to frame 0
            st_by_frame[0].append((pid, d))
        elif f_idx < total_frames:
            st_by_frame[f_idx].append((pid, d))

    state: list[dict[str, float]] = [
        {"x": COORD_CENTER, "y": COORD_CENTER, "life": 0.0} for _ in range(NUM_HEROES)
    ]
    nw_hist = np.zeros((total_frames, NUM_HEROES), dtype=np.float32)
    xp_hist = np.zeros((total_frames, NUM_HEROES), dtype=np.float32)
    cmd_hist = np.zeros((total_frames, NUM_HEROES), dtype=np.float32)
    prev_xy = np.zeros((NUM_HEROES, 2), dtype=np.float32)

    for f_idx in range(total_frames):
        for pid, d in st_by_frame.get(f_idx, ()):
            st_p = state[pid]
            for k, v in d.items():
                if isinstance(v, (int, float)):
                    st_p[k] = float(v)

        team_nw = [0.0, 0.0]
        team_xp = [0.0, 0.0]
        team_kills = [0.0, 0.0]
        for pid in range(NUM_HEROES):
            t_side = 0 if pid < 5 else 1
            nw_v = state[pid].get("NetWorth", 0.0)
            xp_v = state[pid].get("TotalEarnedXP", 0.0)
            team_nw[t_side] += max(0.0, nw_v)
            team_xp[t_side] += max(0.0, xp_v)
            team_kills[t_side] += state[pid].get("Kills", 0.0)
            nw_hist[f_idx, pid] = nw_v
            xp_hist[f_idx, pid] = xp_v
            cmd_hist[f_idx, pid] = state[pid].get("CommandsIssued", 0.0)

        prev_idx_15 = max(0, f_idx - 15)
        for pid in range(NUM_HEROES):
            st_p = state[pid]
            nx, ny = normalize_entity_coords(
                st_p.get("x", COORD_CENTER), st_p.get("y", COORD_CENTER)
            )
            if f_idx == 0:
                vx, vy = 0.0, 0.0
            else:
                vx = nx - float(prev_xy[pid, 0])
                vy = ny - float(prev_xy[pid, 1])
            prev_xy[pid, 0] = nx
            prev_xy[pid, 1] = ny
            spd = math.hypot(vx, vy)
            dist_river = (nx + ny) / math.sqrt(2.0)

            ally_base = RADIANT_BASE_XY if pid < 5 else DIRE_BASE_XY
            enemy_base = DIRE_BASE_XY if pid < 5 else RADIANT_BASE_XY
            d_ally = math.hypot(nx - ally_base[0], ny - ally_base[1]) / 2.83
            d_enemy = math.hypot(nx - enemy_base[0], ny - enemy_base[1]) / 2.83
            d_mid = math.hypot(nx, ny) / 1.42

            maxhp = max(1.0, st_p.get("maxhp", 1.0))
            maxmana = max(1.0, st_p.get("maxmana", 1.0))
            hp = max(0.0, st_p.get("hp", maxhp))
            mana = max(0.0, st_p.get("mana", maxmana))
            respawn_s = max(0.0, st_p.get("RespawnSeconds", 0.0))
            # Source 2 life state: 0 = alive; fallback to respawn_s == 0
            is_alive = 1.0 if (st_p.get("life", 0.0) == 0.0 and respawn_s == 0.0) else 0.0
            bb_cd = max(0.0, st_p.get("BuybackCooldownTime", 0.0))

            t_side = 0 if pid < 5 else 1
            nw_v = float(nw_hist[f_idx, pid])
            xp_v = float(xp_hist[f_idx, pid])
            nw_share = nw_v / max(1.0, team_nw[t_side])
            xp_share = xp_v / max(1.0, team_xp[t_side])
            nw_d15 = nw_v - float(nw_hist[prev_idx_15, pid])
            xp_d15 = xp_v - float(xp_hist[prev_idx_15, pid])
            cmd_d15 = float(cmd_hist[f_idx, pid] - cmd_hist[prev_idx_15, pid])

            h = hero_x[f_idx, pid]
            h[0] = nx
            h[1] = ny
            h[2] = max(-1.0, min(1.0, vx))
            h[3] = max(-1.0, min(1.0, vy))
            h[4] = min(1.0, spd)
            h[5] = dist_river
            h[6] = d_ally
            h[7] = d_enemy
            h[8] = d_mid
            h[9] = 1.0 if spd > TP_JUMP_THRESHOLD else 0.0

            h[10] = min(1.0, hp / maxhp)
            h[11] = min(1.0, mana / maxmana)
            h[12] = math.log1p(maxhp) / 10.0
            h[13] = math.log1p(maxmana) / 10.0
            h[14] = is_alive
            h[15] = math.log1p(respawn_s) / 5.0
            h[16] = 1.0 if bb_cd <= 0.0 else 0.0
            h[17] = math.log1p(bb_cd) / 7.0
            # h[18] has_aegis filled below from chat_signals

            h[19] = _asinh(nw_v / 1000.0)
            h[20] = nw_share
            h[21] = _asinh(nw_d15 / 500.0)
            h[22] = _asinh(xp_v / 1000.0)
            h[23] = xp_share
            h[24] = _asinh(xp_d15 / 500.0)
            h[25] = min(1.0, st_p.get("Level", 1.0) / 30.0)
            h[26] = _asinh(st_p.get("LastHitCount", 0.0) / 50.0)
            h[27] = _asinh(st_p.get("DenyCount", 0.0) / 10.0)
            h[28] = _asinh(st_p.get("CampsStacked", 0.0))
            h[29] = _asinh(st_p.get("ObserverWardsPlaced", 0.0))
            h[30] = _asinh(st_p.get("SentryWardsPlaced", 0.0))
            h[31] = _asinh(st_p.get("WardsDestroyed", 0.0))
            h[32] = _asinh(st_p.get("SmokesUsed", 0.0))
            h[33] = _asinh(max(0.0, cmd_d15) / 15.0)
            h[34] = _asinh(st_p.get("HeroDamage", 0.0) / 5000.0)
            h[35] = _asinh(st_p.get("TowerDamage", 0.0) / 2000.0)
            h[36] = _asinh((st_p.get("Healing", 0.0) / 1000.0) + st_p.get("Stuns", 0.0))

        # Global time & team diffs
        game_sec = f_idx - PREHORN_SECONDS
        g = global_x[f_idx]
        g[0] = math.log1p(max(0, game_sec)) / 10.0
        g[1] = math.sin(2.0 * math.pi * game_sec / 1800.0)
        g[2] = math.cos(2.0 * math.pi * game_sec / 1800.0)
        g[3] = math.sin(2.0 * math.pi * game_sec / 600.0)
        g[4] = math.cos(2.0 * math.pi * game_sec / 600.0)
        g[5] = 1.0 if game_sec < 0 else 0.0
        g[6] = math.sin(2.0 * math.pi * game_sec / 300.0)
        g[7] = math.cos(2.0 * math.pi * game_sec / 300.0)
        g[GLOBAL_INDEX["diff_net_worth"]] = _asinh((team_nw[0] - team_nw[1]) / 2000.0)
        g[GLOBAL_INDEX["diff_total_xp"]] = _asinh((team_xp[0] - team_xp[1]) / 2000.0)
        g[GLOBAL_INDEX["diff_kills"]] = _asinh((team_kills[0] - team_kills[1]) / 5.0)

    # -----------------------------------------------------------------------
    # 2. Combat log: real modifier intervals, 1s action aggregates, edges & vis
    # -----------------------------------------------------------------------
    open_mods: dict[tuple[int, str], float] = {}
    last_seen_enemy: list[float] = [-1e6] * NUM_HEROES
    smoke_recent_times: dict[int, list[float]] = {2: [], 3: []}

    for cl_t, ev in cl_events:
        g_t = alignment.cl_to_game(cl_t)
        cl_f_idx = to_idx(g_t)
        pb = _as_dict(ev.get("pb"))
        ct = _as_str(pb.get("type"))
        att = _as_str(ev.get("att"))
        tgt = _as_str(ev.get("tgt"))
        inf = _as_str(ev.get("inf"))
        att_pid = name_to_pid.get(att)
        tgt_pid = name_to_pid.get(tgt)
        val = _as_float(pb.get("value"))

        # Track last enemy-visible combat-log event per hero
        vis_r = bool(pb.get("isVisibleRadiant"))
        vis_d = bool(pb.get("isVisibleDire"))
        if att_pid is not None:
            if (att_pid < 5 and vis_d) or (att_pid >= 5 and vis_r):
                last_seen_enemy[att_pid] = max(last_seen_enemy[att_pid], g_t)
        if tgt_pid is not None:
            if (tgt_pid < 5 and vis_d) or (tgt_pid >= 5 and vis_r):
                last_seen_enemy[tgt_pid] = max(last_seen_enemy[tgt_pid], g_t)

        # Real modifier intervals (MODIFIER_ADD -> MODIFIER_REMOVE)
        if ct == "DOTA_COMBATLOG_MODIFIER_ADD" and tgt_pid is not None:
            ch = classify_modifier_channel(inf)
            if ch is not None:
                open_mods[(tgt_pid, inf)] = g_t
                if ch == HERO_INDEX["buff_smoke"]:
                    smoke_recent_times[2 if tgt_pid < 5 else 3].append(g_t)
                if (
                    att_pid is not None
                    and cl_f_idx is not None
                    and ch < HERO_INDEX["buff_debuff_immune"]
                ):
                    edges_cl[cl_f_idx, att_pid, tgt_pid, 2] += 1.0
        elif ct == "DOTA_COMBATLOG_MODIFIER_REMOVE" and tgt_pid is not None:
            t0 = open_mods.pop((tgt_pid, inf), None)
            ch = classify_modifier_channel(inf)
            if t0 is not None and ch is not None:
                t1 = max(t0, g_t)
                s0 = max(0, int(math.floor(t0)) + PREHORN_SECONDS)
                s1 = min(total_frames - 1, int(math.floor(t1)) + PREHORN_SECONDS)
                for s in range(s0, s1 + 1):
                    sec_lo = float(s - PREHORN_SECONDS)
                    sec_hi = sec_lo + 1.0
                    overlap = max(0.0, min(t1, sec_hi) - max(t0, sec_lo))
                    if overlap > 0.0:
                        hero_x[s, tgt_pid, ch] = min(1.0, float(hero_x[s, tgt_pid, ch]) + overlap)

        if cl_f_idx is None:
            continue

        if ct == "DOTA_COMBATLOG_DAMAGE":
            if att_pid is not None and tgt_pid is not None:
                scaled = _asinh(val / 150.0)
                hero_x[cl_f_idx, att_pid, HERO_INDEX["cl_dmg_dealt_heroes"]] += scaled
                hero_x[cl_f_idx, tgt_pid, HERO_INDEX["cl_dmg_taken_heroes"]] += scaled
                edges_cl[cl_f_idx, att_pid, tgt_pid, 0] += scaled
            elif att_pid is not None and bool(pb.get("isTargetBuilding")):
                hero_x[cl_f_idx, att_pid, HERO_INDEX["cl_dmg_dealt_buildings"]] += _asinh(
                    val / 150.0
                )
        elif ct == "DOTA_COMBATLOG_HEAL":
            scaled_h = _asinh(val / 150.0)
            if att_pid is not None:
                hero_x[cl_f_idx, att_pid, HERO_INDEX["cl_heal_dealt"]] += scaled_h
            if tgt_pid is not None:
                hero_x[cl_f_idx, tgt_pid, HERO_INDEX["cl_heal_received"]] += scaled_h
            if att_pid is not None and tgt_pid is not None:
                edges_cl[cl_f_idx, att_pid, tgt_pid, 1] += scaled_h
        elif ct == "DOTA_COMBATLOG_DEATH" and tgt_pid is not None:
            hero_x[cl_f_idx, tgt_pid, HERO_INDEX["cl_deaths_1s"]] += 1.0
            if att_pid is not None:
                hero_x[cl_f_idx, att_pid, HERO_INDEX["cl_kills_1s"]] += 1.0
                edges_cl[cl_f_idx, att_pid, tgt_pid, 3] += 1.0
            assists = pb.get("assistPlayers")
            if isinstance(assists, list):
                for a_pid in assists:
                    ap = _as_int(a_pid, -1)
                    if 0 <= ap < NUM_HEROES:
                        hero_x[cl_f_idx, ap, HERO_INDEX["cl_assists_1s"]] += 1.0
                        edges_cl[cl_f_idx, ap, tgt_pid, 3] += 0.5
        elif ct == "DOTA_COMBATLOG_ABILITY" and att_pid is not None:
            hero_x[cl_f_idx, att_pid, HERO_INDEX["cl_ability_casts_1s"]] += 1.0
        elif ct == "DOTA_COMBATLOG_ITEM" and att_pid is not None:
            hero_x[cl_f_idx, att_pid, HERO_INDEX["cl_item_uses_1s"]] += 1.0
        elif ct == "DOTA_COMBATLOG_PURCHASE" and tgt_pid is not None:
            hero_x[cl_f_idx, tgt_pid, HERO_INDEX["cl_purchase_value_1s"]] += 1.0

    # Fill enemy visibility exponential decay proxies from per-second last_seen_enemy
    # (Re-scan visibility timestamps causally on the 1 Hz grid)
    vis_events_by_frame: dict[int, list[int]] = defaultdict(list)
    for cl_t, ev in cl_events:
        vis_idx = to_idx(alignment.cl_to_game(cl_t))
        if vis_idx is None:
            continue
        pb = _as_dict(ev.get("pb"))
        vis_r = bool(pb.get("isVisibleRadiant"))
        vis_d = bool(pb.get("isVisibleDire"))
        for key in ("att", "tgt"):
            vis_pid = name_to_pid.get(_as_str(ev.get(key)))
            if vis_pid is not None and ((vis_pid < 5 and vis_d) or (vis_pid >= 5 and vis_r)):
                vis_events_by_frame[vis_idx].append(vis_pid)

    causal_last_vis = [-1e6] * NUM_HEROES
    for f_idx in range(total_frames):
        for pid in vis_events_by_frame.get(f_idx, ()):
            causal_last_vis[pid] = float(f_idx)
        for pid in range(NUM_HEROES):
            dt_vis = max(0.0, float(f_idx) - causal_last_vis[pid])
            hero_x[f_idx, pid, HERO_INDEX["vis_enemy_decay_5s"]] = math.exp(-dt_vis / 5.0)
            hero_x[f_idx, pid, HERO_INDEX["vis_enemy_decay_20s"]] = math.exp(-dt_vis / 20.0)
            hero_x[f_idx, pid, HERO_INDEX["vis_enemy_decay_60s"]] = math.exp(-dt_vis / 60.0)

    # Pings -> hero ping_nearby_1s + recent ping centroids
    pings_by_frame: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for tick_t, pid, px, py in ping_events:
        if alignment.is_in_pause(tick_t):
            continue
        ping_idx = to_idx(alignment.tick_to_game(tick_t))
        if ping_idx is not None:
            nx, ny = normalize_origin_coords(px, py)
            pings_by_frame[ping_idx].append((pid, nx, ny))
            hero_x[ping_idx, pid, HERO_INDEX["ping_nearby_1s"]] += 1.0

    # Chat signals -> Aegis, Glyph, Scan, Smoke recency in global_x & hero_x
    aegis_holder: int = -1
    aegis_expiry_s: float = -1e6
    glyph_last: dict[int, float] = {2: -1e6, 3: -1e6}
    scan_last: dict[int, float] = {2: -1e6, 3: -1e6}
    chat_by_frame: dict[int, list[tuple[str, int, int, float]]] = defaultdict(list)
    for g_t, ctype, pid1, val in chat_signals:
        chat_idx = to_idx(g_t)
        if chat_idx is not None:
            chat_by_frame[chat_idx].append((ctype, pid1, val, g_t))

    smoke_idx_r = sorted(t for t in smoke_recent_times[2])
    smoke_idx_d = sorted(t for t in smoke_recent_times[3])
    s_ptr_r = 0
    s_ptr_d = 0
    last_smoke_r = -1e6
    last_smoke_d = -1e6

    for f_idx in range(total_frames):
        g_t = float(f_idx - PREHORN_SECONDS)
        while s_ptr_r < len(smoke_idx_r) and smoke_idx_r[s_ptr_r] <= g_t:
            last_smoke_r = smoke_idx_r[s_ptr_r]
            s_ptr_r += 1
        while s_ptr_d < len(smoke_idx_d) and smoke_idx_d[s_ptr_d] <= g_t:
            last_smoke_d = smoke_idx_d[s_ptr_d]
            s_ptr_d += 1

        for ctype, pid1, val, ev_gt in chat_by_frame.get(f_idx, ()):
            if ctype == "CHAT_MESSAGE_AEGIS" and 0 <= pid1 < NUM_HEROES:
                aegis_holder = pid1
                aegis_expiry_s = ev_gt + 300.0
            elif ctype == "CHAT_MESSAGE_GLYPH_USED":
                if pid1 in (2, 3):
                    glyph_last[pid1] = ev_gt
                elif val in (2, 3):
                    glyph_last[val] = ev_gt
            elif ctype == "CHAT_MESSAGE_SCAN_USED":
                if val in (2, 3):
                    scan_last[val] = ev_gt
                elif pid1 in (2, 3):
                    scan_last[pid1] = ev_gt

        rem_aegis = max(0.0, aegis_expiry_s - g_t) if aegis_holder >= 0 else 0.0
        if rem_aegis > 0.0 and aegis_holder >= 0:
            hero_x[f_idx, aegis_holder, HERO_INDEX["has_aegis"]] = 1.0
            global_x[f_idx, GLOBAL_INDEX["aegis_time_remaining"]] = rem_aegis / 300.0
            global_x[f_idx, GLOBAL_INDEX["aegis_side"]] = -1.0 if aegis_holder < 5 else 1.0

        global_x[f_idx, GLOBAL_INDEX["glyph_radiant_recent"]] = math.exp(
            -max(0.0, g_t - glyph_last[2]) / 15.0
        )
        global_x[f_idx, GLOBAL_INDEX["glyph_dire_recent"]] = math.exp(
            -max(0.0, g_t - glyph_last[3]) / 15.0
        )
        global_x[f_idx, GLOBAL_INDEX["scan_radiant_recent"]] = math.exp(
            -max(0.0, g_t - scan_last[2]) / 20.0
        )
        global_x[f_idx, GLOBAL_INDEX["scan_dire_recent"]] = math.exp(
            -max(0.0, g_t - scan_last[3]) / 20.0
        )
        global_x[f_idx, GLOBAL_INDEX["smoke_radiant_recent"]] = math.exp(
            -max(0.0, g_t - last_smoke_r) / 45.0
        )
        global_x[f_idx, GLOBAL_INDEX["smoke_dire_recent"]] = math.exp(
            -max(0.0, g_t - last_smoke_d) / 45.0
        )

    # -----------------------------------------------------------------------
    # 3. Map entity tokens: structures, Roshan, active wards, wave equilibrium
    # -----------------------------------------------------------------------
    units_by_frame: dict[int, list[dict[str, object]]] = defaultdict(list)
    for tick_t, ev in unit_events:
        if alignment.is_in_pause(tick_t):
            continue
        f_idx = max(0, int(math.floor(alignment.tick_to_game(tick_t))) + PREHORN_SECONDS)
        if f_idx < total_frames:
            units_by_frame[f_idx].append(ev)

    wards_by_frame: dict[int, list[dict[str, object]]] = defaultdict(list)
    for tick_t, ev in ward_events:
        if alignment.is_in_pause(tick_t):
            continue
        f_idx = max(0, int(math.floor(alignment.tick_to_game(tick_t))) + PREHORN_SECONDS)
        if f_idx < total_frames:
            wards_by_frame[f_idx].append(ev)

    runes_by_frame: dict[int, list[dict[str, object]]] = defaultdict(list)
    for tick_t, ev in rune_events:
        if alignment.is_in_pause(tick_t):
            continue
        f_idx = max(0, int(math.floor(alignment.tick_to_game(tick_t))) + PREHORN_SECONDS)
        if f_idx < total_frames:
            runes_by_frame[f_idx].append(ev)

    creeps_by_frame: dict[int, list[tuple[int, float | None, float | None]]] = defaultdict(list)
    total_creeps = 0
    missing_creeps = 0
    for tick_t, team, cx, cy in creep_events:
        if alignment.is_in_pause(tick_t):
            continue
        total_creeps += 1
        if cx is None or cy is None:
            missing_creeps += 1
        creep_idx = to_idx(alignment.tick_to_game(tick_t))
        if creep_idx is not None:
            creeps_by_frame[creep_idx].append((team, cx, cy))
    creep_missing_frac = (missing_creeps / total_creeps) if total_creeps > 0 else 0.0

    # Active entity registries
    active_units: dict[
        int, tuple[str, int, float, float, float]
    ] = {}  # idx -> (cls, team, nx, ny, hp_frac)
    active_wards: dict[
        int, tuple[str, int, float, float, int]
    ] = {}  # idx -> (kind, team, nx, ny, spawn_f)
    active_runes: dict[int, tuple[float, float]] = {}

    # Wave equilibrium EMAs per lane (0=Top, 1=Mid, 2=Bot)
    wave_xy = np.array([[-0.6, 0.6], [0.0, 0.0], [0.6, -0.6]], dtype=np.float32)
    wave_bal = np.zeros(3, dtype=np.float32)
    wave_dens = np.zeros(3, dtype=np.float32)
    wave_miss_ema = 0.0
    ema_decay = math.exp(-1.0 / 15.0)
    type_denom = float(len(MAP_TYPE_INDEX) - 1)

    cls_to_type: dict[str, str] = {
        "BaseNPC_Tower": "tower",
        "BaseNPC_Barracks": "barracks",
        "BaseNPC_Fort": "ancient",
        "BaseNPC_Watch_Tower": "outpost",
        "Unit_Roshan": "roshan",
    }

    for f_idx in range(total_frames):
        for ev in units_by_frame.get(f_idx, ()):
            cls_name = _as_str(ev.get("cls"))
            if cls_name not in cls_to_type:
                continue
            uidx = _as_int(ev.get("idx"))
            team = _as_int(ev.get("team"))
            hp = _as_float(ev.get("hp"))
            maxhp = max(1.0, _as_float(ev.get("maxhp"), 1.0))
            nx, ny = normalize_entity_coords(
                _as_float(ev.get("x"), COORD_CENTER), _as_float(ev.get("y"), COORD_CENTER)
            )
            if hp <= 0.0:
                active_units.pop(uidx, None)
            else:
                active_units[uidx] = (cls_to_type[cls_name], team, nx, ny, min(1.0, hp / maxhp))

        for ev in wards_by_frame.get(f_idx, ()):
            widx = _as_int(ev.get("idx"))
            act = _as_str(ev.get("act"))
            if act == "spawn":
                kind = _as_str(ev.get("kind"))
                team = _as_int(ev.get("team"))
                nx, ny = normalize_entity_coords(
                    _as_float(ev.get("x"), COORD_CENTER), _as_float(ev.get("y"), COORD_CENTER)
                )
                active_wards[widx] = (kind, team, nx, ny, f_idx)
            else:
                active_wards.pop(widx, None)

        for ev in runes_by_frame.get(f_idx, ()):
            ridx = _as_int(ev.get("idx"))
            if _as_str(ev.get("act")) == "spawn":
                nx, ny = normalize_entity_coords(
                    _as_float(ev.get("x"), COORD_CENTER), _as_float(ev.get("y"), COORD_CENTER)
                )
                active_runes[ridx] = (nx, ny)
            else:
                active_runes.pop(ridx, None)

        # Update wave equilibrium EMAs
        wave_bal *= ema_decay
        wave_dens *= ema_decay
        c_list = creeps_by_frame.get(f_idx, ())
        if c_list:
            miss_n = sum(1 for _, cx, cy in c_list if cx is None or cy is None)
            wave_miss_ema = 0.9 * wave_miss_ema + 0.1 * (miss_n / len(c_list))
            for team, cx, cy in c_list:
                if cx is None or cy is None:
                    continue
                nx, ny = normalize_entity_coords(cx, cy)
                lane = _lane_of_xy(nx, ny)
                wave_xy[lane, 0] = 0.8 * wave_xy[lane, 0] + 0.2 * nx
                wave_xy[lane, 1] = 0.8 * wave_xy[lane, 1] + 0.2 * ny
                wave_bal[lane] += 1.0 if team == 2 else (-1.0 if team == 3 else 0.0)
                wave_dens[lane] += 1.0

        # Populate global structure / Roshan / observer diffs + hero min_dist_enemy_obs
        towers_r = towers_d = rax_r = rax_d = 0
        rosh_hp = 0.0
        rosh_alive = 0.0
        for utype, team, _, _, hp_f in active_units.values():
            if utype == "tower":
                if team == 2:
                    towers_r += 1
                elif team == 3:
                    towers_d += 1
            elif utype == "barracks":
                if team == 2:
                    rax_r += 1
                elif team == 3:
                    rax_d += 1
            elif utype == "roshan":
                rosh_alive = 1.0
                rosh_hp = hp_f

        obs_r_xy: list[tuple[float, float]] = []
        obs_d_xy: list[tuple[float, float]] = []
        for kind, team, wx, wy, _ in active_wards.values():
            if kind == "obs":
                if team == 2:
                    obs_r_xy.append((wx, wy))
                elif team == 3:
                    obs_d_xy.append((wx, wy))

        global_x[f_idx, GLOBAL_INDEX["roshan_alive"]] = rosh_alive
        global_x[f_idx, GLOBAL_INDEX["roshan_hp_frac"]] = rosh_hp
        global_x[f_idx, GLOBAL_INDEX["diff_towers_alive"]] = (towers_r - towers_d) / 11.0
        global_x[f_idx, GLOBAL_INDEX["diff_barracks_alive"]] = (rax_r - rax_d) / 6.0
        global_x[f_idx, GLOBAL_INDEX["diff_obs_active"]] = (len(obs_r_xy) - len(obs_d_xy)) / 6.0

        for pid in range(NUM_HEROES):
            enemy_obs = obs_d_xy if pid < 5 else obs_r_xy
            if enemy_obs:
                hx = float(hero_x[f_idx, pid, 0])
                hy = float(hero_x[f_idx, pid, 1])
                md = min(math.hypot(hx - wx, hy - wy) for wx, wy in enemy_obs)
                hero_x[f_idx, pid, HERO_INDEX["min_dist_enemy_obs"]] = min(1.0, md / 2.83)
            else:
                hero_x[f_idx, pid, HERO_INDEX["min_dist_enemy_obs"]] = 1.0

        # Pack up to MAX_MAP_TOKENS=48 map tokens (Roshan, waves, wards, structures, runes)
        tok_i = 0

        def push_token(
            tname: str,
            side: float,
            tx: float,
            ty: float,
            hp_or_d: float,
            age_or_r: float,
            bal: float = 0.0,
            miss_f: float = 0.0,
            cur_f: int = f_idx,
        ) -> None:
            nonlocal tok_i
            if tok_i >= MAX_MAP_TOKENS:
                return
            tid = MAP_TYPE_INDEX[tname]
            row = map_x[cur_f, tok_i]
            row[MAP_INDEX["type_id_norm"]] = tid / type_denom
            row[MAP_INDEX["side"]] = side
            row[MAP_INDEX["pos_x"]] = tx
            row[MAP_INDEX["pos_y"]] = ty
            row[MAP_INDEX["hp_or_density"]] = hp_or_d
            row[MAP_INDEX["age_or_reliability"]] = age_or_r
            row[MAP_INDEX["is_building"]] = (
                1.0 if tname in ("tower", "barracks", "ancient", "outpost") else 0.0
            )
            row[MAP_INDEX["is_roshan"]] = 1.0 if tname == "roshan" else 0.0
            row[MAP_INDEX["is_ward"]] = 1.0 if tname in ("obs_ward", "sen_ward") else 0.0
            row[MAP_INDEX["is_wave"]] = (
                1.0 if tname in ("wave_top", "wave_mid", "wave_bot") else 0.0
            )
            row[MAP_INDEX["wave_balance_signed"]] = bal
            row[MAP_INDEX["missingness_flag"]] = miss_f
            map_mask[cur_f, tok_i] = 1
            tok_i += 1

        # 1. Roshan
        for utype, _, ux, uy, hp_f in active_units.values():
            if utype == "roshan":
                push_token("roshan", 0.0, ux, uy, hp_f, 1.0)
        # 2. Wave equilibrium (3 fixed lanes)
        for lane_i, wname in enumerate(("wave_top", "wave_mid", "wave_bot")):
            dens = min(1.0, float(wave_dens[lane_i]) / 10.0)
            bal = max(-1.0, min(1.0, float(wave_bal[lane_i]) / 6.0))
            push_token(
                wname,
                0.0,
                float(wave_xy[lane_i, 0]),
                float(wave_xy[lane_i, 1]),
                dens,
                max(0.0, 1.0 - wave_miss_ema),
                bal=bal,
                miss_f=wave_miss_ema,
            )
        # 3. Active Observer wards (then Sentries)
        for kind, team, wx, wy, sf in active_wards.values():
            if kind == "obs":
                side = -1.0 if team == 2 else 1.0
                age = min(1.0, max(0.0, float(f_idx - sf)) / 360.0)
                push_token("obs_ward", side, wx, wy, 1.0, age)
        for kind, team, wx, wy, sf in active_wards.values():
            if kind == "sen":
                side = -1.0 if team == 2 else 1.0
                age = min(1.0, max(0.0, float(f_idx - sf)) / 420.0)
                push_token("sen_ward", side, wx, wy, 1.0, age)
        # 4. Structures (towers, barracks, ancient, outposts)
        for utype, team, ux, uy, hp_f in active_units.values():
            if utype != "roshan":
                side = -1.0 if team == 2 else (1.0 if team == 3 else 0.0)
                push_token(utype, side, ux, uy, hp_f, 1.0)
        # 5. Active runes
        for rx, ry in active_runes.values():
            push_token("rune", 0.0, rx, ry, 1.0, 1.0)

    # Final NaN/Inf audit & float16 conversion
    for arr in (hero_x, map_x, edges_cl, global_x):
        if not np.isfinite(arr).all():
            return MatchETLResult(
                match_id=match_id,
                quarantined=True,
                quarantine_reason="non_finite_tensor_values",
                num_frames=total_frames,
                duration_s=duration_s,
                alignment=alignment,
                hero_x=None,
                map_x=None,
                map_mask=None,
                edges_cl=None,
                global_x=None,
                hero_ids=hero_ids,
                creepdeath_missing_frac=creep_missing_frac,
            )

    return MatchETLResult(
        match_id=match_id,
        quarantined=False,
        quarantine_reason="",
        num_frames=total_frames,
        duration_s=duration_s,
        alignment=alignment,
        hero_x=hero_x.astype(np.float16),
        map_x=map_x.astype(np.float16),
        map_mask=map_mask,
        edges_cl=edges_cl.astype(np.float16),
        global_x=global_x.astype(np.float16),
        hero_ids=hero_ids,
        creepdeath_missing_frac=round(creep_missing_frac, 4),
    )


def write_sharded_dataset(
    results: list[MatchETLResult],
    out_dir: Path,
    *,
    shard_size: int = 256,
    overwrite: bool = False,
) -> dict[str, object]:
    """Write extracted match tensors into sharded .npy memmap files + index.json."""
    resolved = out_dir.expanduser().resolve()
    if resolved.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing shard directory: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)

    accepted = [r for r in results if not r.quarantined and r.hero_x is not None]
    quarantined = [r for r in results if r.quarantined or r.hero_x is None]

    match_index: dict[str, dict[str, object]] = {}
    shard_summaries: list[dict[str, object]] = []

    for shard_id, start in enumerate(range(0, len(accepted), shard_size)):
        chunk = accepted[start : start + shard_size]
        total_t = sum(r.num_frames for r in chunk)
        shard_dir = resolved / f"shard_{shard_id:04d}"
        shard_dir.mkdir(parents=True, exist_ok=True)

        hero_arr = np.empty((total_t, NUM_HEROES, HERO_DIM), dtype=np.float16)
        map_arr = np.empty((total_t, MAX_MAP_TOKENS, MAP_TOKEN_DIM), dtype=np.float16)
        mask_arr = np.empty((total_t, MAX_MAP_TOKENS), dtype=np.uint8)
        edge_arr = np.empty((total_t, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=np.float16)
        glob_arr = np.empty((total_t, GLOBAL_DIM), dtype=np.float16)

        cursor = 0
        for r in chunk:
            assert r.hero_x is not None
            assert r.map_x is not None
            assert r.map_mask is not None
            assert r.edges_cl is not None
            assert r.global_x is not None
            end = cursor + r.num_frames
            hero_arr[cursor:end] = r.hero_x
            map_arr[cursor:end] = r.map_x
            mask_arr[cursor:end] = r.map_mask
            edge_arr[cursor:end] = r.edges_cl
            glob_arr[cursor:end] = r.global_x

            match_index[str(r.match_id)] = {
                "match_id": r.match_id,
                "shard_id": shard_id,
                "offset": cursor,
                "num_frames": r.num_frames,
                "duration_s": r.duration_s,
                "hero_ids": list(r.hero_ids),
                "num_pauses": len(r.alignment.pause_intervals) if r.alignment else 0,
                "max_death_error_s": r.alignment.max_death_error_s if r.alignment else 0.0,
                "creepdeath_missing_frac": r.creepdeath_missing_frac,
            }
            cursor = end

        np.save(shard_dir / "hero_x.npy", hero_arr)
        np.save(shard_dir / "map_x.npy", map_arr)
        np.save(shard_dir / "map_mask.npy", mask_arr)
        np.save(shard_dir / "edges_cl.npy", edge_arr)
        np.save(shard_dir / "global_x.npy", glob_arr)
        shard_summaries.append(
            {"shard_id": shard_id, "num_matches": len(chunk), "num_frames": total_t}
        )

    # Write quarantine_matches.csv
    q_path = resolved / "quarantine_matches.csv"
    with q_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["match_id", "reason", "max_death_error_s", "num_pauses"])
        for r in quarantined:
            writer.writerow(
                [
                    r.match_id,
                    r.quarantine_reason,
                    r.alignment.max_death_error_s if r.alignment else "",
                    len(r.alignment.pause_intervals) if r.alignment else "",
                ]
            )

    death_errs = [r.alignment.max_death_error_s for r in accepted if r.alignment is not None]
    paused_cnt = sum(1 for r in accepted if r.alignment and len(r.alignment.pause_intervals) > 0)
    audit: dict[str, object] = {
        "schema_version": 1,
        "num_input": len(results),
        "num_accepted": len(accepted),
        "num_quarantined": len(quarantined),
        "paused_matches_accepted": paused_cnt,
        "max_death_error_s_overall": max(death_errs) if death_errs else 0.0,
        "p99_death_error_s_overall": float(np.percentile(death_errs, 99)) if death_errs else 0.0,
        "total_frames": sum(r.num_frames for r in accepted),
        "shards": shard_summaries,
    }

    write_json(
        resolved / "index.json", {"matches": match_index, "shards": shard_summaries}, overwrite=True
    )
    write_json(resolved / "etl_audit.json", audit, overwrite=True)
    return audit
