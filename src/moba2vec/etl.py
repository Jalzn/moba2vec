"""Streaming .jsonl.zst ETL into sharded float16 .npy memmap tensors (D2, D3, D4)."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast, final

import numpy as np
import orjson
import zstandard
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from moba2vec.clock_align import ClockAlignment, fit_clock_alignment
from moba2vec.config import write_json
from moba2vec.schema import (
    COORD_CENTER,
    COORD_SCALE,
    COORD_SCALE_V2,
    EDGE_CL_DIM,
    GLOBAL_INDEX,
    GLOBAL_INDEX_V2,
    HERO_INDEX,
    HERO_INDEX_V2,
    MAP_INDEX,
    MAP_INDEX_V2,
    MAP_TYPE_INDEX,
    NUM_HEROES,
    PREHORN_SECONDS,
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    get_schema_dims,
    normalize_entity_coords,
    normalize_origin_coords,
)

# Radiant fountain approx (-0.818, -0.818), Dire fountain approx (+0.818, +0.818) in v1
RADIANT_BASE_XY: tuple[float, float] = (-0.818, -0.818)
DIRE_BASE_XY: tuple[float, float] = (0.818, 0.818)
TP_JUMP_THRESHOLD: float = 0.25  # ~2048 Dota units in 1 second (v1 scale 8192)

RADIANT_BASE_XY_V2: tuple[float, float] = (-6700.0 / COORD_SCALE_V2, -6700.0 / COORD_SCALE_V2)
DIRE_BASE_XY_V2: tuple[float, float] = (6700.0 / COORD_SCALE_V2, 6700.0 / COORD_SCALE_V2)
TP_JUMP_THRESHOLD_V2: float = 2048.0 / COORD_SCALE_V2

# Compact keyword taxonomy for real modifier intervals -> 11 hero CC/buff channels (v1)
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

# Tightened Schema v2 keyword taxonomy (avoids passive item/aura false positives)
_MODIFIER_RULES_V2: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cc_stun", ("stun", "bashed", "ravage", "black_hole", "chronosphere", "fiends_grip")),
    ("cc_hex", ("hex", "sheepstick", "voodoo")),
    ("cc_root_leash", ("root", "entangle", "ensnare", "leash", "frostbite", "overgrowth")),
    ("cc_silence_mute", ("silence", "mute", "doom", "global_silence", "orchid", "bloodthorn")),
    ("cc_disarm", ("disarm", "halberd", "deafening_blast_disarm")),
    ("cc_break", ("break", "silver_edge_debuff", "viper_nethertoxin")),
    ("cc_taunt_fear", ("taunt", "berserkers_call", "fear", "savage_roar", "terrorize")),
    (
        "cc_slow",
        (
            "slow",
            "chill",
            "skadi_slow",
            "orb_of_venom_slow",
            "poison_sting_debuff",
            "shivas_guard_blast",
        ),
    ),
    (
        "buff_debuff_immune",
        (
            "black_king_bar_immune",
            "magic_immune",
            "debuff_immune",
            "life_stealer_rage",
            "rage_buff",
        ),
    ),
    ("buff_invisible", ("invisible", "shadow_blade", "silver_edge_windwalk", "glimmer_cape_fade")),
    ("buff_smoke", ("smoke_of_deceit",)),
)

# Realistic per-channel maximum duration caps (seconds) for v2 unclosed/refreshed modifier intervals
_MODIFIER_DURATION_CAP_S_V2: dict[int, float] = {
    HERO_INDEX_V2["mod_teleporting"]: 8.0,
    HERO_INDEX_V2["cc_stun"]: 12.0,
    HERO_INDEX_V2["cc_hex"]: 12.0,
    HERO_INDEX_V2["cc_root_leash"]: 12.0,
    HERO_INDEX_V2["cc_taunt_fear"]: 12.0,
    HERO_INDEX_V2["mod_banish_or_save"]: 12.0,
    HERO_INDEX_V2["buff_debuff_immune"]: 15.0,
    HERO_INDEX_V2["cc_slow"]: 20.0,
    HERO_INDEX_V2["cc_silence_mute"]: 20.0,
    HERO_INDEX_V2["cc_disarm"]: 20.0,
    HERO_INDEX_V2["cc_break"]: 20.0,
    HERO_INDEX_V2["buff_smoke"]: 45.0,
    HERO_INDEX_V2["buff_invisible"]: 60.0,
}

# Schema v2 banish / save / tactical lock modifiers
_BANISH_SAVE_KEYWORDS: tuple[str, ...] = (
    "cyclone",
    "eul",
    "astral_imprisonment",
    "obsidian_destroyer_astral",
    "disruption",
    "phase_shift",
    "song_of_the_siren",
    "flaming_lasso",
    "winters_curse",
    "cold_embrace",
    "shallow_grave",
    "false_promise",
)

# Schema v2 ally save/buff modifier keywords for edges_cl[..., 1]
_ALLY_BUFF_SAVE_KEYWORDS: tuple[str, ...] = (
    "glimmer",
    "solar_crest",
    "pavise",
    "lotus_orb",
    "crimson_guard",
    "pipe",
    "force_staff",
    "shallow_grave",
    "false_promise",
    "cold_embrace",
    "living_armor",
    "aphotic_shield",
    "press_the_attack",
    "surge",
    "bloodlust",
    "empower",
    "overcharge",
    "tether",
    "guardian_angel",
)

# Schema v2 persistent hero-agnostic item capability flags
_ITEM_FLAG_RULES: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "item_seen_blink",
        frozenset(
            {
                "item_blink",
                "item_overwhelming_blink",
                "item_swift_blink",
                "item_arcane_blink",
            }
        ),
    ),
    (
        "item_seen_bkb",
        frozenset({"item_black_king_bar"}),
    ),
    (
        "item_seen_save_mobility",
        frozenset(
            {
                "item_force_staff",
                "item_hurricane_pike",
                "item_glimmer_cape",
                "item_cyclone",
                "item_wind_waker",
                "item_lotus_orb",
            }
        ),
    ),
    (
        "item_seen_team_aura",
        frozenset(
            {
                "item_pipe",
                "item_crimson_guard",
                "item_mekansm",
                "item_guardian_greaves",
                "item_solar_crest",
                "item_vladmir",
                "item_assault",
            }
        ),
    ),
    (
        "item_seen_control_core",
        frozenset(
            {
                "item_sheepstick",
                "item_abyssal_blade",
                "item_orchid",
                "item_bloodthorn",
                "item_rod_of_atos",
                "item_gungir",
                "item_nullifier",
                "item_refresher",
            }
        ),
    ),
)

_RECENT_BKB_BLINK_ITEMS: frozenset[str] = frozenset(
    {
        "item_black_king_bar",
        "item_blink",
        "item_overwhelming_blink",
        "item_swift_blink",
        "item_arcane_blink",
        "item_refresher",
    }
)


def classify_modifier_channel(inflictor: str) -> int | None:
    """Map a Source-2 modifier name to its v1 hero schema channel index, or None."""
    low = inflictor.lower()
    for ch_name, keywords in _MODIFIER_RULES:
        for kw in keywords:
            if kw in low:
                return HERO_INDEX[ch_name]
    return None


def classify_modifier_channels_v2(inflictor: str) -> list[int]:
    """Map a Source-2 modifier name to all matching Schema v2 hero channel indices."""
    low = inflictor.lower()
    if "permanent_invisibility" in low or ("aura" in low and "smoke_of_deceit" not in low):
        return []
    channels: list[int] = []
    for ch_name, keywords in _MODIFIER_RULES_V2:
        if any(kw in low for kw in keywords):
            channels.append(HERO_INDEX_V2[ch_name])
            break
    if "teleporting" in low:
        channels.append(HERO_INDEX_V2["mod_teleporting"])
    is_duel = "legion_commander_duel" in low and "damage" not in low
    if is_duel or any(kw in low for kw in _BANISH_SAVE_KEYWORDS):
        channels.append(HERO_INDEX_V2["mod_banish_or_save"])
    return channels


def _is_ally_save_or_buff_modifier(inflictor: str, matched_channels: Sequence[int]) -> bool:
    low = inflictor.lower()
    if any(
        ch
        in (
            HERO_INDEX["buff_debuff_immune"],
            HERO_INDEX["buff_invisible"],
            HERO_INDEX["buff_smoke"],
            HERO_INDEX_V2["mod_banish_or_save"],
        )
        for ch in matched_channels
    ):
        return True
    return any(kw in low for kw in _ALLY_BUFF_SAVE_KEYWORDS)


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
    """Match combat-log hero names to pid 0..9 within each team via min-cost assignment (v1)."""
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


def _match_cl_heroes_to_pids_v2(
    st_max_lh: dict[int, int],
    st_max_deaths: dict[int, int],
    st_max_kills: dict[int, int],
    st_max_hero_dmg: dict[int, float],
    cl_hero_team: dict[str, int],
    cl_max_lh: dict[str, int],
    cl_deaths_count: dict[str, int],
    cl_kills_count: dict[str, int],
    cl_hero_dmg_dealt: dict[str, float],
) -> dict[str, int]:
    """Match combat-log hero names to pid 0..9 without the broken post-damage cl_init_hp bug."""
    mapping: dict[str, int] = {}
    has_st_hero_dmg = max(st_max_hero_dmg.values(), default=0.0) > 0.0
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
                k_diff = abs(cl_kills_count.get(h_name, 0) - st_max_kills.get(pid, 0))
                dmg_term = (
                    0.002 * abs(cl_hero_dmg_dealt.get(h_name, 0.0) - st_max_hero_dmg.get(pid, 0.0))
                    if has_st_hero_dmg
                    else 0.0
                )
                cost[r_i, c_i] = 10.0 * lh_diff + 25.0 * d_diff + 25.0 * k_diff + dmg_term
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
    schema_version: int = SCHEMA_VERSION_V1


def _asinh(x: float) -> float:
    return math.asinh(x)


def _lane_of_xy(nx: float, ny: float) -> int:
    """Classify normalized [-1, 1]^2 point into lane index: 0=Top, 1=Mid, 2=Bot (v1)."""
    if abs(nx - ny) <= 0.28:
        return 1  # Mid diagonal
    if ny > nx:
        return 0  # Top-left triangle (Top lane)
    return 2  # Bottom-right triangle (Bot lane)


def _lane_of_xy_v2(nx: float, ny: float) -> int:
    """Classify normalized [-1, 1]^2 point into lane index with T_180-symmetric base handling."""
    in_rad_base = nx < -0.55 and ny < -0.55
    in_dir_base = nx > 0.55 and ny > 0.55
    band = 0.08 if (in_rad_base or in_dir_base) else 0.28
    if abs(nx - ny) <= band:
        return 1  # Mid diagonal
    if ny > nx:
        return 0  # Top lane
    return 2  # Bot lane


def _compute_team_ranks(values: Sequence[float]) -> list[float]:
    """Compute S_5-invariant average normalized ranks in [0.0, 1.0] within a 5-hero team."""
    n = len(values)
    denom = float(max(1, n - 1))
    ranks: list[float] = []
    for v in values:
        less = sum(1 for u in values if u < v)
        equal = sum(1 for u in values if u == v)
        ranks.append((float(less) + 0.5 * float(equal - 1)) / denom)
    return ranks


def _building_tier_norm(
    utype: str,
    team: int,
    nx: float,
    ny: float,
    maxhp: float,
    unit_name: str,
) -> float:
    """Return normalized building tier: T1=0.25, T2=0.5, T3/Rax=0.75, T4/Ancient=1.0."""
    if utype == "ancient":
        return 1.0
    if utype == "barracks":
        return 0.75
    if utype == "outpost":
        return 0.25
    if utype == "tower":
        low = unit_name.lower()
        if "tower1" in low:
            return 0.25
        if "tower2" in low:
            return 0.5
        if "tower3" in low:
            return 0.75
        if "tower4" in low:
            return 1.0
        own_base = RADIANT_BASE_XY_V2 if team == 2 else DIRE_BASE_XY_V2
        d_own = math.hypot(nx - own_base[0], ny - own_base[1])
        if maxhp <= 1900.0:
            return 0.25
        if maxhp >= 2600.0 or d_own < 0.22:
            return 1.0
        if d_own < 0.45:
            return 0.75
        return 0.5
    return 0.0


def _structure_tier_priority(utype: str, tier_norm: float) -> int:
    """Lower integer = higher priority when packing structures into map tokens."""
    if utype == "ancient":
        return 0
    if utype == "tower" and tier_norm >= 0.99:
        return 1
    if utype == "barracks":
        return 2
    if utype == "tower" and tier_norm >= 0.74:
        return 3
    if utype == "tower" and tier_norm >= 0.49:
        return 4
    if utype == "tower":
        return 5
    if utype == "outpost":
        return 6
    return 7


def _take_interleaved_symmetric[T](
    rad_items: list[T],
    dir_items: list[T],
    remaining: int,
) -> list[T]:
    """Interleave Radiant & Dire 1-by-1; drop both items of a pair if only 1 slot remains."""
    out: list[T] = []
    if remaining <= 0:
        return out
    n_pairs = min(len(rad_items), len(dir_items))
    for i in range(n_pairs):
        if remaining - len(out) < 2:
            return out
        out.append(rad_items[i])
        out.append(dir_items[i])
    for item in rad_items[n_pairs:]:
        if len(out) >= remaining:
            return out
        out.append(item)
    for item in dir_items[n_pairs:]:
        if len(out) >= remaining:
            return out
        out.append(item)
    return out


def _paint_modifier_interval(
    hero_x: NDArray[np.float32],
    total_frames: int,
    pid: int,
    ch: int,
    t0: float,
    t1: float,
    duration_s: int,
    *,
    max_duration_s: float | None = None,
) -> None:
    """Paint per-second fractional overlap of modifier interval [t0, t1] onto hero_x."""
    t1_cap = min(t1, t0 + max_duration_s) if max_duration_s is not None else t1
    t1_c = max(t0, min(t1_cap, float(duration_s + 1)))
    s0 = max(0, int(math.floor(t0)) + PREHORN_SECONDS)
    s1 = min(total_frames - 1, int(math.floor(t1_c)) + PREHORN_SECONDS)
    for s in range(s0, s1 + 1):
        sec_lo = float(s - PREHORN_SECONDS)
        sec_hi = sec_lo + 1.0
        overlap = max(0.0, min(t1_c, sec_hi) - max(t0, sec_lo))
        if overlap > 0.0:
            hero_x[s, pid, ch] = min(1.0, float(hero_x[s, pid, ch]) + overlap)


def _bucket_quarantine_reason(reason: str) -> str:
    if reason.startswith("clock_error_"):
        return "clock_error"
    return reason or "unknown"


def extract_match_tensors(
    path: Path,
    match_id: int,
    *,
    max_death_error_s: float = 1.0,
    schema_version: int = SCHEMA_VERSION_V1,
    audit_mode: str | None = None,
) -> MatchETLResult:
    """Parse one .jsonl.zst replay into synchronized 1 Hz float16 tensors."""
    hero_dim, map_dim, global_dim, max_map_tokens = get_schema_dims(schema_version)
    is_v2 = schema_version == SCHEMA_VERSION_V2
    resolved_audit_mode = (
        audit_mode if audit_mode is not None else ("causal_v2" if is_v2 else "symmetric")
    )
    coord_scale = COORD_SCALE_V2 if is_v2 else COORD_SCALE
    rad_base_xy = RADIANT_BASE_XY_V2 if is_v2 else RADIANT_BASE_XY
    dir_base_xy = DIRE_BASE_XY_V2 if is_v2 else DIRE_BASE_XY
    tp_jump_thresh = TP_JUMP_THRESHOLD_V2 if is_v2 else TP_JUMP_THRESHOLD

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
    cl_offset_anchors: list[tuple[float, float]] = []
    wraith_delay_raw: list[tuple[str, float]] = []

    st_max_lh: dict[int, int] = defaultdict(int)
    st_max_deaths: dict[int, int] = defaultdict(int)
    st_max_kills: dict[int, int] = defaultdict(int)
    st_max_hero_dmg: dict[int, float] = defaultdict(float)
    st_init_maxhp: dict[int, int] = {}
    st_prev_deaths: dict[int, int] = {}
    st_deaths: list[tuple[int, float]] = []

    cl_hero_team: dict[str, int] = {}
    cl_max_lh: dict[str, int] = defaultdict(int)
    cl_deaths_count: dict[str, int] = defaultdict(int)
    cl_kills_count: dict[str, int] = defaultdict(int)
    cl_hero_dmg_dealt: dict[str, float] = defaultdict(float)
    cl_init_hp: dict[str, int] = {}
    cl_raw_hero_deaths: list[tuple[str, float]] = []

    cl_keep_types = {
        "DOTA_COMBATLOG_DAMAGE",
        "DOTA_COMBATLOG_HEAL",
        "DOTA_COMBATLOG_DEATH",
        "DOTA_COMBATLOG_MODIFIER_ADD",
        "DOTA_COMBATLOG_MODIFIER_REMOVE",
        "DOTA_COMBATLOG_ABILITY",
        "DOTA_COMBATLOG_ITEM",
        "DOTA_COMBATLOG_PURCHASE",
    }
    if is_v2:
        cl_keep_types.add("DOTA_COMBATLOG_BUYBACK")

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
                if "Kills" in d:
                    st_max_kills[pid] = max(st_max_kills[pid], _as_int(d["Kills"]))
                if "HeroDamage" in d:
                    st_max_hero_dmg[pid] = max(st_max_hero_dmg[pid], _as_float(d["HeroDamage"]))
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
            inf = _as_str(ev.get("inf"))
            if is_v2 and "timestamp" in pb and "timestampRaw" in pb:
                ts_val = _as_float(pb.get("timestamp"), float("nan"))
                ts_raw_val = _as_float(pb.get("timestampRaw"), float("nan"))
                if math.isfinite(ts_val) and math.isfinite(ts_raw_val):
                    cl_offset_anchors.append((ts_val, ts_raw_val - ts_val))
            is_tgt_hero = bool(pb.get("isTargetHero")) and not bool(pb.get("isTargetIllusion"))
            is_att_hero = bool(pb.get("isAttackerHero")) and not bool(pb.get("isAttackerIllusion"))
            att_team_raw = _as_int(pb.get("attackerTeam"))
            tgt_team_raw = _as_int(pb.get("targetTeam"))
            is_enemy_hero_pair = (
                att_team_raw in (2, 3) and tgt_team_raw in (2, 3) and att_team_raw != tgt_team_raw
            )
            if is_tgt_hero and tgt.startswith("npc_dota_hero_"):
                if tgt_team_raw in (2, 3):
                    cl_hero_team[tgt] = tgt_team_raw
                if tgt not in cl_init_hp:
                    hpv = _as_int(pb.get("health"))
                    if hpv > 0:
                        cl_init_hp[tgt] = hpv
                if ct == "DOTA_COMBATLOG_DEATH":
                    cl_deaths_count[tgt] += 1
                    cl_raw_hero_deaths.append((tgt, t))
                    if (
                        is_att_hero
                        and att.startswith("npc_dota_hero_")
                        and att != tgt
                        and is_enemy_hero_pair
                    ):
                        cl_kills_count[att] += 1
                inf_low_p1 = inf.lower()
                if (
                    is_v2
                    and ct in ("DOTA_COMBATLOG_MODIFIER_ADD", "DOTA_COMBATLOG_MODIFIER_REMOVE")
                    and (
                        "skeleton_king_reincarnation_scepter_active" in inf_low_p1
                        or "wraith_form" in inf_low_p1
                    )
                ):
                    wraith_delay_raw.append((tgt, t))
            if is_att_hero and att.startswith("npc_dota_hero_"):
                if att_team_raw in (2, 3):
                    cl_hero_team[att] = att_team_raw
                if "lastHits" in pb:
                    cl_max_lh[att] = max(cl_max_lh[att], _as_int(pb["lastHits"]))
                if (
                    ct == "DOTA_COMBATLOG_DAMAGE"
                    and is_tgt_hero
                    and att != tgt
                    and is_enemy_hero_pair
                ):
                    cl_hero_dmg_dealt[att] += max(0.0, _as_float(pb.get("value")))
            if ct in cl_keep_types:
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
            schema_version=schema_version,
        )

    tick_at_horn = _as_float(meta.get("tick_at_horn"))
    game_start = _as_float(meta.get("game_start"))
    heroes_map = _as_dict(meta.get("heroes"))
    hero_ids = tuple(_as_int(heroes_map.get(str(p)), 0) for p in range(NUM_HEROES))

    if is_v2:
        name_to_pid = _match_cl_heroes_to_pids_v2(
            st_max_lh=st_max_lh,
            st_max_deaths=st_max_deaths,
            st_max_kills=st_max_kills,
            st_max_hero_dmg=st_max_hero_dmg,
            cl_hero_team=cl_hero_team,
            cl_max_lh=cl_max_lh,
            cl_deaths_count=cl_deaths_count,
            cl_kills_count=cl_kills_count,
            cl_hero_dmg_dealt=cl_hero_dmg_dealt,
        )
    else:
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
    excluded_cl_death_times: list[tuple[int, float]] | None = None
    if is_v2 and wraith_delay_raw:
        excluded_cl_death_times = [
            (name_to_pid[h], cl_t) for h, cl_t in wraith_delay_raw if h in name_to_pid
        ]

    alignment = fit_clock_alignment(
        tick_at_horn=tick_at_horn,
        game_start=game_start,
        pause_events=pause_events,
        chatevent_anchors=chatevent_anchors,
        st_deaths=st_deaths,
        cl_deaths=cl_deaths_pid,
        max_allowed_error_s=max_death_error_s,
        cl_offset_anchors=cl_offset_anchors if is_v2 else None,
        audit_mode=resolved_audit_mode,
        excluded_cl_death_times=excluded_cl_death_times,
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
            schema_version=schema_version,
        )

    # Determine valid game-time horizon [-PREHORN_SECONDS, duration_s]
    non_paused_times = [
        alignment.tick_to_game(t) for t, _, _ in st_events if not alignment.is_in_pause(t)
    ]
    if not non_paused_times:
        return MatchETLResult(
            match_id=match_id,
            quarantined=True,
            quarantine_reason="no_non_paused_st_events",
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
            schema_version=schema_version,
        )
    max_game_t = max(non_paused_times)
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
    hero_x = np.zeros((total_frames, NUM_HEROES, hero_dim), dtype=np.float32)
    edges_cl = np.zeros((total_frames, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=np.float32)
    global_x = np.zeros((total_frames, global_dim), dtype=np.float32)
    map_x = np.zeros((total_frames, max_map_tokens, map_dim), dtype=np.float32)
    map_mask = np.zeros((total_frames, max_map_tokens), dtype=np.uint8)

    # Pre-index buyback events from chat & combat log for v2 buyback tracker
    buyback_events_by_frame: dict[int, list[tuple[int, float]]] = defaultdict(list)
    if is_v2:
        for g_t, ctype, pid1, _ in chat_signals:
            if ctype == "CHAT_MESSAGE_BUYBACK" and 0 <= pid1 < NUM_HEROES:
                bb_idx = to_idx(g_t)
                if bb_idx is not None:
                    buyback_events_by_frame[bb_idx].append((pid1, g_t))
        for cl_t, ev in cl_events:
            pb = _as_dict(ev.get("pb"))
            if _as_str(pb.get("type")) == "DOTA_COMBATLOG_BUYBACK":
                g_t = alignment.cl_to_game(cl_t)
                bb_idx = to_idx(g_t)
                if bb_idx is None:
                    continue
                bb_pid = (
                    None
                    if bool(pb.get("isTargetIllusion"))
                    else name_to_pid.get(_as_str(ev.get("tgt")))
                )
                if bb_pid is None and not bool(pb.get("isAttackerIllusion")):
                    bb_pid = name_to_pid.get(_as_str(ev.get("att")))
                if bb_pid is None:
                    v_pid = _as_int(pb.get("value"), -1)
                    if 0 <= v_pid < NUM_HEROES:
                        bb_pid = v_pid
                if bb_pid is not None:
                    buyback_events_by_frame[bb_idx].append((bb_pid, g_t))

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
    prev_has_pos: list[bool] = [False] * NUM_HEROES
    seen_pos: list[bool] = [False] * NUM_HEROES
    prev_last_bb_time: list[float] = [0.0] * NUM_HEROES
    prev_bb_cd_time: list[float] = [0.0] * NUM_HEROES
    bb_expiry_game_t: list[float] = [-1e6] * NUM_HEROES

    def _safe_bb_cd_duration(lbt: float, bbct: float) -> float:
        diff = bbct - lbt
        return diff if (lbt > 0.0 and 60.0 <= diff <= 600.0) else 480.0

    for f_idx in range(total_frames):
        game_sec = f_idx - PREHORN_SECONDS
        cur_game_t = float(game_sec)
        for pid, d in st_by_frame.get(f_idx, ()):
            st_p = state[pid]
            if "x" in d or "y" in d:
                seen_pos[pid] = True
            for k, v in d.items():
                if isinstance(v, (int, float)):
                    st_p[k] = float(v)

        if is_v2:
            # Update clock-offset-free buyback expiration tracker
            for pid in range(NUM_HEROES):
                lbt = state[pid].get("LastBuybackTime", 0.0)
                bbct = state[pid].get("BuybackCooldownTime", 0.0)
                if lbt > prev_last_bb_time[pid] + 1e-3:
                    if bb_expiry_game_t[pid] < cur_game_t + 1.0:
                        bb_expiry_game_t[pid] = cur_game_t + _safe_bb_cd_duration(lbt, bbct)
                    prev_last_bb_time[pid] = lbt
                    prev_bb_cd_time[pid] = max(prev_bb_cd_time[pid], bbct)
                elif bbct > prev_bb_cd_time[pid] + 1e-3:
                    if bb_expiry_game_t[pid] < cur_game_t + 1.0:
                        bb_expiry_game_t[pid] = cur_game_t + _safe_bb_cd_duration(lbt, bbct)
                    prev_bb_cd_time[pid] = bbct
            for bb_pid, ev_gt in buyback_events_by_frame.get(f_idx, ()):
                if bb_expiry_game_t[bb_pid] < ev_gt + 1.0:
                    lbt = state[bb_pid].get("LastBuybackTime", 0.0)
                    bbct = state[bb_pid].get("BuybackCooldownTime", 0.0)
                    bb_expiry_game_t[bb_pid] = ev_gt + _safe_bb_cd_duration(lbt, bbct)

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

        nw_ranks_v2: list[float] = []
        xp_ranks_v2: list[float] = []
        if is_v2:
            nw_ranks_v2 = _compute_team_ranks(
                [float(nw_hist[f_idx, p]) for p in range(0, 5)]
            ) + _compute_team_ranks([float(nw_hist[f_idx, p]) for p in range(5, 10)])
            xp_ranks_v2 = _compute_team_ranks(
                [float(xp_hist[f_idx, p]) for p in range(0, 5)]
            ) + _compute_team_ranks([float(xp_hist[f_idx, p]) for p in range(5, 10)])

        prev_idx_15 = max(0, f_idx - 15)
        for pid in range(NUM_HEROES):
            st_p = state[pid]
            nx, ny = normalize_entity_coords(
                st_p.get("x", COORD_CENTER),
                st_p.get("y", COORD_CENTER),
                coord_scale=coord_scale,
            )
            if is_v2:
                if not prev_has_pos[pid]:
                    vx, vy = 0.0, 0.0
                    if seen_pos[pid]:
                        prev_has_pos[pid] = True
                else:
                    vx = nx - float(prev_xy[pid, 0])
                    vy = ny - float(prev_xy[pid, 1])
            else:
                if f_idx == 0:
                    vx, vy = 0.0, 0.0
                else:
                    vx = nx - float(prev_xy[pid, 0])
                    vy = ny - float(prev_xy[pid, 1])
            prev_xy[pid, 0] = nx
            prev_xy[pid, 1] = ny
            spd = math.hypot(vx, vy)
            dist_river = (nx + ny) / math.sqrt(2.0)

            ally_base = rad_base_xy if pid < 5 else dir_base_xy
            enemy_base = dir_base_xy if pid < 5 else rad_base_xy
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
            if is_v2:
                bb_cd = max(0.0, bb_expiry_game_t[pid] - cur_game_t)
            else:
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
            h[9] = 1.0 if spd > tp_jump_thresh else 0.0

            h[10] = min(1.0, hp / maxhp)
            h[11] = min(1.0, mana / maxmana)
            h[12] = math.log1p(maxhp) / 10.0
            h[13] = math.log1p(maxmana) / 10.0
            h[14] = is_alive
            h[15] = math.log1p(respawn_s) / 5.0
            h[16] = 1.0 if bb_cd <= 0.0 else 0.0
            h[17] = math.log1p(bb_cd) / 7.0
            # h[18] has_aegis filled below from chat/cl signals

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

            if is_v2:
                unspent_gold = max(
                    0.0, st_p.get("ReliableGold", 0.0) + st_p.get("UnreliableGold", 0.0)
                )
                bb_cost = 200.0 + max(0.0, nw_v) / 13.0
                h[HERO_INDEX_V2["unspent_gold_asinh"]] = _asinh(unspent_gold / 1000.0)
                h[HERO_INDEX_V2["buyback_affordable"]] = (
                    1.0 if (bb_cd <= 0.0 and unspent_gold >= bb_cost) else 0.0
                )
                h[HERO_INDEX_V2["nw_team_rank"]] = nw_ranks_v2[pid]
                h[HERO_INDEX_V2["xp_team_rank"]] = xp_ranks_v2[pid]
                h[HERO_INDEX_V2["st_healing_asinh"]] = _asinh(
                    max(0.0, st_p.get("Healing", 0.0)) / 1000.0
                )
                h[HERO_INDEX_V2["st_stuns_asinh"]] = _asinh(max(0.0, st_p.get("Stuns", 0.0)) / 10.0)
                h[HERO_INDEX_V2["st_teamfight_part"]] = max(
                    0.0, min(1.0, st_p.get("TeamFightParticipation", 0.0))
                )

        # Global time & team diffs
        g = global_x[f_idx]
        g[0] = math.log1p(max(0, game_sec)) / 10.0
        g[1] = math.sin(2.0 * math.pi * game_sec / 1800.0)
        g[2] = math.cos(2.0 * math.pi * game_sec / 1800.0)
        g[3] = math.sin(2.0 * math.pi * game_sec / 600.0)
        g[4] = math.cos(2.0 * math.pi * game_sec / 600.0)
        g[5] = 1.0 if game_sec < 0 else 0.0
        if is_v2:
            dn_phase = 2.0 * math.pi * (float(game_sec) % 600.0) / 600.0
            g[6] = math.sin(dn_phase)
            g[7] = math.cos(dn_phase)
        else:
            g[6] = math.sin(2.0 * math.pi * game_sec / 300.0)
            g[7] = math.cos(2.0 * math.pi * game_sec / 300.0)
        g[GLOBAL_INDEX["diff_net_worth"]] = _asinh((team_nw[0] - team_nw[1]) / 2000.0)
        g[GLOBAL_INDEX["diff_total_xp"]] = _asinh((team_xp[0] - team_xp[1]) / 2000.0)
        g[GLOBAL_INDEX["diff_kills"]] = _asinh((team_kills[0] - team_kills[1]) / 5.0)

    # -----------------------------------------------------------------------
    # 2. Combat log: real modifier intervals, 1s action aggregates, edges & vis
    # -----------------------------------------------------------------------
    open_mods: dict[tuple[int, str], float] = {}
    vis_events_by_frame: dict[int, list[int]] = defaultdict(list)
    smoke_recent_times: dict[int, list[float]] = {2: [], 3: []}

    # v2 raw float64 accumulators (apply asinh/log1p ONCE per frame!)
    raw_dmg_dealt_heroes: NDArray[np.float64] | None = None
    raw_dmg_taken_heroes: NDArray[np.float64] | None = None
    raw_dmg_dealt_buildings: NDArray[np.float64] | None = None
    raw_roshan_dmg: NDArray[np.float64] | None = None
    raw_heal_dealt: NDArray[np.float64] | None = None
    raw_heal_received: NDArray[np.float64] | None = None
    raw_edge_dmg: NDArray[np.float64] | None = None
    raw_edge_heal: NDArray[np.float64] | None = None
    raw_edge_ally_buff: NDArray[np.float64] | None = None
    raw_edge_cc: NDArray[np.float64] | None = None

    st_deaths_game_by_pid: dict[int, list[float]] = defaultdict(list)
    aegis_transitions: list[tuple[float, int, int]] = []  # (g_t, action_code, pid)
    roshan_death_times: list[float] = []
    item_first_seen: list[dict[str, int]] = [{} for _ in range(NUM_HEROES)]
    bkb_blink_times: list[list[float]] = [[] for _ in range(NUM_HEROES)]

    if is_v2:
        raw_dmg_dealt_heroes = np.zeros((total_frames, NUM_HEROES), dtype=np.float64)
        raw_dmg_taken_heroes = np.zeros((total_frames, NUM_HEROES), dtype=np.float64)
        raw_dmg_dealt_buildings = np.zeros((total_frames, NUM_HEROES), dtype=np.float64)
        raw_roshan_dmg = np.zeros((total_frames, NUM_HEROES), dtype=np.float64)
        raw_heal_dealt = np.zeros((total_frames, NUM_HEROES), dtype=np.float64)
        raw_heal_received = np.zeros((total_frames, NUM_HEROES), dtype=np.float64)
        raw_edge_dmg = np.zeros((total_frames, NUM_HEROES, NUM_HEROES), dtype=np.float64)
        raw_edge_heal = np.zeros((total_frames, NUM_HEROES, NUM_HEROES), dtype=np.float64)
        raw_edge_ally_buff = np.zeros((total_frames, NUM_HEROES, NUM_HEROES), dtype=np.float64)
        raw_edge_cc = np.zeros((total_frames, NUM_HEROES, NUM_HEROES), dtype=np.float64)
        for d_pid, d_tick in st_deaths:
            st_deaths_game_by_pid[d_pid].append(alignment.tick_to_game(d_tick))

    def _record_item_flag(pid: int, item_name: str, f_idx_obs: int) -> None:
        low_item = item_name.lower()
        for flag_name, item_set in _ITEM_FLAG_RULES:
            if low_item in item_set:
                prev_f = item_first_seen[pid].get(flag_name)
                if prev_f is None or f_idx_obs < prev_f:
                    item_first_seen[pid][flag_name] = f_idx_obs

    for cl_t, ev in cl_events:
        g_t = alignment.cl_to_game(cl_t)
        cl_f_idx = to_idx(g_t)
        pb = _as_dict(ev.get("pb"))
        ct = _as_str(pb.get("type"))
        att = _as_str(ev.get("att"))
        tgt = _as_str(ev.get("tgt"))
        inf = _as_str(ev.get("inf"))
        att_pid = None if bool(pb.get("isAttackerIllusion")) else name_to_pid.get(att)
        tgt_pid = None if bool(pb.get("isTargetIllusion")) else name_to_pid.get(tgt)
        val = max(0.0, _as_float(pb.get("value")))

        # Record enemy-visible combat-log events causally per frame (illusion-filtered)
        if cl_f_idx is not None:
            vis_r = bool(pb.get("isVisibleRadiant"))
            vis_d = bool(pb.get("isVisibleDire"))
            if att_pid is not None and ((att_pid < 5 and vis_d) or (att_pid >= 5 and vis_r)):
                vis_events_by_frame[cl_f_idx].append(att_pid)
            if tgt_pid is not None and ((tgt_pid < 5 and vis_d) or (tgt_pid >= 5 and vis_r)):
                vis_events_by_frame[cl_f_idx].append(tgt_pid)

        # Real modifier intervals (MODIFIER_ADD -> MODIFIER_REMOVE)
        if ct == "DOTA_COMBATLOG_MODIFIER_ADD" and tgt_pid is not None:
            if is_v2:
                chs = classify_modifier_channels_v2(inf)
                inf_low = inf.lower()
                if "aegis_regen" in inf_low:
                    aegis_transitions.append((g_t, 1, tgt_pid))
                if "black_king_bar_immune" in inf_low:
                    obs_f = max(0, min(total_frames - 1, int(math.floor(g_t)) + PREHORN_SECONDS))
                    _record_item_flag(tgt_pid, "item_black_king_bar", obs_f)
                    bkb_blink_times[tgt_pid].append(g_t)
                if chs:
                    key_mod = (tgt_pid, inf)
                    prev_t0 = open_mods.get(key_mod)
                    if prev_t0 is not None:
                        for ch in chs:
                            _paint_modifier_interval(
                                hero_x,
                                total_frames,
                                tgt_pid,
                                ch,
                                prev_t0,
                                g_t,
                                duration_s,
                                max_duration_s=_MODIFIER_DURATION_CAP_S_V2.get(ch, 20.0),
                            )
                    open_mods[key_mod] = g_t
                    if HERO_INDEX["buff_smoke"] in chs:
                        smoke_recent_times[2 if tgt_pid < 5 else 3].append(g_t)
                    if (
                        att_pid is not None
                        and cl_f_idx is not None
                        and raw_edge_cc is not None
                        and any(ch < HERO_INDEX["buff_debuff_immune"] for ch in chs)
                    ):
                        raw_edge_cc[cl_f_idx, att_pid, tgt_pid] += 1.0
                if (
                    att_pid is not None
                    and att_pid != tgt_pid
                    and ((att_pid < 5) == (tgt_pid < 5))
                    and cl_f_idx is not None
                    and raw_edge_ally_buff is not None
                    and _is_ally_save_or_buff_modifier(inf, chs)
                ):
                    raw_edge_ally_buff[cl_f_idx, att_pid, tgt_pid] += 1.0
            else:
                ch_v1 = classify_modifier_channel(inf)
                if ch_v1 is not None:
                    open_mods[(tgt_pid, inf)] = g_t
                    if ch_v1 == HERO_INDEX["buff_smoke"]:
                        smoke_recent_times[2 if tgt_pid < 5 else 3].append(g_t)
                    if (
                        att_pid is not None
                        and cl_f_idx is not None
                        and ch_v1 < HERO_INDEX["buff_debuff_immune"]
                    ):
                        edges_cl[cl_f_idx, att_pid, tgt_pid, 2] += 1.0
        elif ct == "DOTA_COMBATLOG_MODIFIER_REMOVE" and tgt_pid is not None:
            t0 = open_mods.pop((tgt_pid, inf), None)
            if t0 is not None:
                if is_v2:
                    for ch in classify_modifier_channels_v2(inf):
                        _paint_modifier_interval(
                            hero_x,
                            total_frames,
                            tgt_pid,
                            ch,
                            t0,
                            g_t,
                            duration_s,
                            max_duration_s=_MODIFIER_DURATION_CAP_S_V2.get(ch, 20.0),
                        )
                else:
                    ch_v1 = classify_modifier_channel(inf)
                    if ch_v1 is not None:
                        t1 = max(t0, g_t)
                        s0 = max(0, int(math.floor(t0)) + PREHORN_SECONDS)
                        s1 = min(total_frames - 1, int(math.floor(t1)) + PREHORN_SECONDS)
                        for s in range(s0, s1 + 1):
                            sec_lo = float(s - PREHORN_SECONDS)
                            sec_hi = sec_lo + 1.0
                            overlap = max(0.0, min(t1, sec_hi) - max(t0, sec_lo))
                            if overlap > 0.0:
                                hero_x[s, tgt_pid, ch_v1] = min(
                                    1.0, float(hero_x[s, tgt_pid, ch_v1]) + overlap
                                )

        # v2: flush hero's open modifiers on death, track Aegis death & Roshan death
        if is_v2 and ct == "DOTA_COMBATLOG_DEATH":
            if "roshan" in tgt.lower():
                roshan_death_times.append(g_t)
            if tgt_pid is not None:
                to_flush = [mk for mk in open_mods if mk[0] == tgt_pid]
                for mk in to_flush:
                    m_t0 = open_mods.pop(mk)
                    for ch in classify_modifier_channels_v2(mk[1]):
                        _paint_modifier_interval(
                            hero_x,
                            total_frames,
                            tgt_pid,
                            ch,
                            m_t0,
                            g_t,
                            duration_s,
                            max_duration_s=_MODIFIER_DURATION_CAP_S_V2.get(ch, 20.0),
                        )
                # Detect Aegis death: cl hero death without st.Deaths increment within 2s
                st_d_times = st_deaths_game_by_pid.get(tgt_pid, ())
                has_st_death = any(-0.5 <= (sd_gt - g_t) <= 2.5 for sd_gt in st_d_times)
                if not has_st_death:
                    aegis_transitions.append((g_t, 1, tgt_pid))

        # v2: persistent item tracking even if event occurred slightly pre-window
        if is_v2:
            if ct == "DOTA_COMBATLOG_ITEM" and att_pid is not None and inf:
                obs_f = max(0, min(total_frames - 1, int(math.floor(g_t)) + PREHORN_SECONDS))
                _record_item_flag(att_pid, inf, obs_f)
                if inf.lower() in _RECENT_BKB_BLINK_ITEMS:
                    bkb_blink_times[att_pid].append(g_t)
            elif ct == "DOTA_COMBATLOG_PURCHASE" and tgt_pid is not None:
                item_bought = (
                    inf
                    or _as_str(pb.get("valueName"))
                    or _as_str(pb.get("valuename"))
                    or _as_str(ev.get("val"))
                )
                if item_bought:
                    obs_f = max(0, min(total_frames - 1, int(math.floor(g_t)) + PREHORN_SECONDS))
                    _record_item_flag(tgt_pid, item_bought, obs_f)

        if cl_f_idx is None:
            continue

        if ct == "DOTA_COMBATLOG_DAMAGE":
            if is_v2:
                assert raw_dmg_dealt_heroes is not None
                assert raw_dmg_taken_heroes is not None
                assert raw_dmg_dealt_buildings is not None
                assert raw_roshan_dmg is not None
                assert raw_edge_dmg is not None
                if att_pid is not None and tgt_pid is not None:
                    raw_dmg_dealt_heroes[cl_f_idx, att_pid] += val
                    raw_dmg_taken_heroes[cl_f_idx, tgt_pid] += val
                    raw_edge_dmg[cl_f_idx, att_pid, tgt_pid] += val
                elif att_pid is not None and bool(pb.get("isTargetBuilding")):
                    raw_dmg_dealt_buildings[cl_f_idx, att_pid] += val
                elif att_pid is not None and "roshan" in tgt.lower():
                    raw_roshan_dmg[cl_f_idx, att_pid] += val
            else:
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
            if is_v2:
                assert raw_heal_dealt is not None
                assert raw_heal_received is not None
                assert raw_edge_heal is not None
                if att_pid is not None:
                    raw_heal_dealt[cl_f_idx, att_pid] += val
                if tgt_pid is not None:
                    raw_heal_received[cl_f_idx, tgt_pid] += val
                if att_pid is not None and tgt_pid is not None:
                    raw_edge_heal[cl_f_idx, att_pid, tgt_pid] += val
            else:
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

    # v2: flush remaining still-open modifiers to match end & apply per-frame asinh/log1p ONCE
    if is_v2:
        assert raw_dmg_dealt_heroes is not None
        assert raw_dmg_taken_heroes is not None
        assert raw_dmg_dealt_buildings is not None
        assert raw_roshan_dmg is not None
        assert raw_heal_dealt is not None
        assert raw_heal_received is not None
        assert raw_edge_dmg is not None
        assert raw_edge_heal is not None
        assert raw_edge_ally_buff is not None
        assert raw_edge_cc is not None

        for (m_pid, m_inf), m_t0 in list(open_mods.items()):
            for ch in classify_modifier_channels_v2(m_inf):
                _paint_modifier_interval(
                    hero_x,
                    total_frames,
                    m_pid,
                    ch,
                    m_t0,
                    float(duration_s + 1),
                    duration_s,
                    max_duration_s=_MODIFIER_DURATION_CAP_S_V2.get(ch, 20.0),
                )
        open_mods.clear()

        hero_x[:, :, HERO_INDEX["cl_dmg_dealt_heroes"]] = np.arcsinh(
            raw_dmg_dealt_heroes / 150.0
        ).astype(np.float32)
        hero_x[:, :, HERO_INDEX["cl_dmg_taken_heroes"]] = np.arcsinh(
            raw_dmg_taken_heroes / 150.0
        ).astype(np.float32)
        hero_x[:, :, HERO_INDEX["cl_dmg_dealt_buildings"]] = np.arcsinh(
            raw_dmg_dealt_buildings / 150.0
        ).astype(np.float32)
        hero_x[:, :, HERO_INDEX_V2["cl_roshan_dmg_1s"]] = np.arcsinh(raw_roshan_dmg / 150.0).astype(
            np.float32
        )
        hero_x[:, :, HERO_INDEX["cl_heal_dealt"]] = np.arcsinh(raw_heal_dealt / 150.0).astype(
            np.float32
        )
        hero_x[:, :, HERO_INDEX["cl_heal_received"]] = np.arcsinh(raw_heal_received / 150.0).astype(
            np.float32
        )
        edges_cl[:, :, :, 0] = np.arcsinh(raw_edge_dmg / 150.0).astype(np.float32)
        edges_cl[:, :, :, 1] = (
            np.arcsinh(raw_edge_heal / 150.0) + np.log1p(raw_edge_ally_buff)
        ).astype(np.float32)
        edges_cl[:, :, :, 2] = np.log1p(raw_edge_cc).astype(np.float32)

        hero_x[:, :, HERO_INDEX["cl_ability_casts_1s"]] = np.log1p(
            hero_x[:, :, HERO_INDEX["cl_ability_casts_1s"]]
        )
        hero_x[:, :, HERO_INDEX["cl_item_uses_1s"]] = np.log1p(
            hero_x[:, :, HERO_INDEX["cl_item_uses_1s"]]
        )

        # Fill persistent item flags & BKB/Blink/Refresher 30s recency decay
        for pid in range(NUM_HEROES):
            for flag_name, first_f in item_first_seen[pid].items():
                hero_x[first_f:, pid, HERO_INDEX_V2[flag_name]] = 1.0
            act_times = sorted(bkb_blink_times[pid])
            if act_times:
                ptr = 0
                last_act = -1e6
                rec_col = HERO_INDEX_V2["item_bkb_blink_recent_30s"]
                for f_idx in range(total_frames):
                    g_t = float(f_idx - PREHORN_SECONDS)
                    while ptr < len(act_times) and act_times[ptr] < g_t + 1.0:
                        last_act = act_times[ptr]
                        ptr += 1
                    if last_act > -1e5:
                        hero_x[f_idx, pid, rec_col] = math.exp(-max(0.0, g_t - last_act) / 30.0)

    # Fill enemy visibility exponential decay proxies causally on the 1 Hz grid
    causal_last_vis = [-1e6] * NUM_HEROES
    for f_idx in range(total_frames):
        for pid in vis_events_by_frame.get(f_idx, ()):
            causal_last_vis[pid] = float(f_idx)
        for pid in range(NUM_HEROES):
            dt_vis = max(0.0, float(f_idx) - causal_last_vis[pid])
            hero_x[f_idx, pid, HERO_INDEX["vis_enemy_decay_5s"]] = math.exp(-dt_vis / 5.0)
            hero_x[f_idx, pid, HERO_INDEX["vis_enemy_decay_20s"]] = math.exp(-dt_vis / 20.0)
            hero_x[f_idx, pid, HERO_INDEX["vis_enemy_decay_60s"]] = math.exp(-dt_vis / 60.0)
        if is_v2:
            alive_dire = [
                pid for pid in range(5, 10) if hero_x[f_idx, pid, HERO_INDEX["is_alive"]] > 0.5
            ]
            alive_rad = [
                pid for pid in range(0, 5) if hero_x[f_idx, pid, HERO_INDEX["is_alive"]] > 0.5
            ]
            if alive_dire:
                off_d = sum(
                    1 for pid in alive_dire if (float(f_idx) - causal_last_vis[pid]) > 15.0
                ) / float(len(alive_dire))
                global_x[f_idx, GLOBAL_INDEX_V2["rad_enemies_offmap_15s_frac"]] = off_d
            if alive_rad:
                off_r = sum(
                    1 for pid in alive_rad if (float(f_idx) - causal_last_vis[pid]) > 15.0
                ) / float(len(alive_rad))
                global_x[f_idx, GLOBAL_INDEX_V2["dir_enemies_offmap_15s_frac"]] = off_r

    # Pings -> hero ping_nearby_1s + recent ping centroids
    pings_by_frame: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for tick_t, pid, px, py in ping_events:
        if alignment.is_in_pause(tick_t):
            continue
        ping_idx = to_idx(alignment.tick_to_game(tick_t))
        if ping_idx is not None:
            nx, ny = normalize_origin_coords(px, py, coord_scale=coord_scale)
            pings_by_frame[ping_idx].append((pid, nx, ny))
            hero_x[ping_idx, pid, HERO_INDEX["ping_nearby_1s"]] += 1.0
    if is_v2:
        hero_x[:, :, HERO_INDEX["ping_nearby_1s"]] = np.log1p(
            hero_x[:, :, HERO_INDEX["ping_nearby_1s"]]
        )

    # Chat signals -> Aegis, Glyph, Scan, Smoke recency in global_x & hero_x
    aegis_holder: int = -1
    aegis_expiry_s: float = -1e6
    glyph_last: dict[int, float] = {2: -1e6, 3: -1e6}
    scan_last: dict[int, float] = {2: -1e6, 3: -1e6}
    chat_by_frame: dict[int, list[tuple[str, int, int, float]]] = defaultdict(list)
    for g_t, ctype, pid1, val_i in chat_signals:
        if is_v2:
            if (
                ctype in ("CHAT_MESSAGE_AEGIS", "CHAT_MESSAGE_AEGIS_STOLEN")
                and 0 <= pid1 < NUM_HEROES
            ):
                aegis_transitions.append((g_t, 2, pid1))
            elif ctype == "CHAT_MESSAGE_AEGIS_DENIED":
                aegis_transitions.append((g_t, 0, -1))
            elif ctype == "CHAT_MESSAGE_ROSHAN_KILL":
                roshan_death_times.append(g_t)
        chat_idx = to_idx(g_t)
        if chat_idx is not None:
            chat_by_frame[chat_idx].append((ctype, pid1, val_i, g_t))

    aegis_transitions.sort(key=lambda item: (item[0], item[1]))
    aeg_ptr = 0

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

        if is_v2:
            while aeg_ptr < len(aegis_transitions) and aegis_transitions[aeg_ptr][0] < g_t + 1.0:
                ev_gt, act_code, act_pid = aegis_transitions[aeg_ptr]
                if act_code == 2 and 0 <= act_pid < NUM_HEROES:
                    aegis_holder = act_pid
                    aegis_expiry_s = ev_gt + 300.0
                elif act_code == 0:
                    aegis_holder = -1
                    aegis_expiry_s = -1e6
                elif act_code == 1 and act_pid == aegis_holder:
                    aegis_holder = -1
                    aegis_expiry_s = -1e6
                aeg_ptr += 1

        for ctype, pid1, val_i, ev_gt in chat_by_frame.get(f_idx, ()):
            if not is_v2 and ctype == "CHAT_MESSAGE_AEGIS" and 0 <= pid1 < NUM_HEROES:
                aegis_holder = pid1
                aegis_expiry_s = ev_gt + 300.0
            elif ctype == "CHAT_MESSAGE_GLYPH_USED":
                if pid1 in (2, 3):
                    glyph_last[pid1] = ev_gt
                elif val_i in (2, 3):
                    glyph_last[val_i] = ev_gt
            elif ctype == "CHAT_MESSAGE_SCAN_USED":
                if val_i in (2, 3):
                    scan_last[val_i] = ev_gt
                elif pid1 in (2, 3):
                    scan_last[pid1] = ev_gt

        rem_aegis = max(0.0, aegis_expiry_s - g_t) if aegis_holder >= 0 else 0.0
        if rem_aegis > 0.0 and aegis_holder >= 0:
            hero_x[f_idx, aegis_holder, HERO_INDEX["has_aegis"]] = 1.0
            global_x[f_idx, GLOBAL_INDEX["aegis_time_remaining"]] = min(1.0, rem_aegis / 300.0)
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

    neutrals_by_frame: dict[int, list[tuple[float, float]]] = defaultdict(list)
    if is_v2:
        for tick_t, nx_raw, ny_raw in neutral_events:
            if alignment.is_in_pause(tick_t):
                continue
            n_idx = to_idx(alignment.tick_to_game(tick_t))
            if n_idx is not None:
                nnx, nny = normalize_entity_coords(nx_raw, ny_raw, coord_scale=coord_scale)
                neutrals_by_frame[n_idx].append((nnx, nny))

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
    # idx -> (utype, team, nx, ny, hp_frac, tier_norm)
    active_units: dict[int, tuple[str, int, float, float, float, float]] = {}
    # idx -> (kind, team, nx, ny, spawn_f)
    active_wards: dict[int, tuple[str, int, float, float, int]] = {}
    # idx -> (nx, ny, kind)
    active_runes: dict[int, tuple[float, float, int]] = {}

    # Wave equilibrium EMAs per lane (0=Top, 1=Mid, 2=Bot)
    wave_xy = np.array([[-0.6, 0.6], [0.0, 0.0], [0.6, -0.6]], dtype=np.float32)
    wave_bal = np.zeros(3, dtype=np.float32)
    wave_dens = np.zeros(3, dtype=np.float32)
    wave_miss_ema_scalar = 0.0
    wave_miss_ema_lanes = np.zeros(3, dtype=np.float32)
    ema_decay = math.exp(-1.0 / 15.0)
    type_denom = float(len(MAP_TYPE_INDEX) - 1)

    # v2 recent 15s neutral-farm & ping centroids per team (2=Radiant, 3=Dire)
    recent_farm_ping: dict[int, deque[tuple[int, float, float]]] = {2: deque(), 3: deque()}

    roshan_death_times.sort()
    rosh_ptr = 0
    last_rosh_death_gt = -1e6

    cls_to_type: dict[str, str] = {
        "BaseNPC_Tower": "tower",
        "BaseNPC_Barracks": "barracks",
        "BaseNPC_Fort": "ancient",
        "BaseNPC_Watch_Tower": "outpost",
        "Unit_Roshan": "roshan",
    }

    for f_idx in range(total_frames):
        g_t = float(f_idx - PREHORN_SECONDS)
        if is_v2:
            while rosh_ptr < len(roshan_death_times) and roshan_death_times[rosh_ptr] < g_t + 1.0:
                last_rosh_death_gt = roshan_death_times[rosh_ptr]
                rosh_ptr += 1

        for ev in units_by_frame.get(f_idx, ()):
            cls_name = _as_str(ev.get("cls"))
            if cls_name not in cls_to_type:
                continue
            uidx = _as_int(ev.get("idx"))
            team = _as_int(ev.get("team"))
            hp = _as_float(ev.get("hp"))
            maxhp = max(1.0, _as_float(ev.get("maxhp"), 1.0))
            nx, ny = normalize_entity_coords(
                _as_float(ev.get("x"), COORD_CENTER),
                _as_float(ev.get("y"), COORD_CENTER),
                coord_scale=coord_scale,
            )
            utype = cls_to_type[cls_name]
            if hp <= 0.0:
                prev_u = active_units.pop(uidx, None)
                if is_v2 and utype == "roshan" and prev_u is not None:
                    last_rosh_death_gt = max(last_rosh_death_gt, g_t)
            else:
                tier_n = (
                    _building_tier_norm(utype, team, nx, ny, maxhp, _as_str(ev.get("name")))
                    if is_v2
                    else 0.0
                )
                active_units[uidx] = (utype, team, nx, ny, min(1.0, hp / maxhp), tier_n)

        for ev in wards_by_frame.get(f_idx, ()):
            widx = _as_int(ev.get("idx"))
            act = _as_str(ev.get("act"))
            if act == "spawn":
                kind = _as_str(ev.get("kind"))
                team = _as_int(ev.get("team"))
                nx, ny = normalize_entity_coords(
                    _as_float(ev.get("x"), COORD_CENTER),
                    _as_float(ev.get("y"), COORD_CENTER),
                    coord_scale=coord_scale,
                )
                active_wards[widx] = (kind, team, nx, ny, f_idx)
            else:
                active_wards.pop(widx, None)

        for ev in runes_by_frame.get(f_idx, ()):
            ridx = _as_int(ev.get("idx"))
            if _as_str(ev.get("act")) == "spawn":
                nx, ny = normalize_entity_coords(
                    _as_float(ev.get("x"), COORD_CENTER),
                    _as_float(ev.get("y"), COORD_CENTER),
                    coord_scale=coord_scale,
                )
                rkind = _as_int(ev.get("kind"), 0)
                active_runes[ridx] = (nx, ny, rkind)
            else:
                active_runes.pop(ridx, None)

        # Update v2 recent 15s neutral-farm + ping centroids
        if is_v2:
            for team_key in (2, 3):
                dq = recent_farm_ping[team_key]
                while dq and dq[0][0] <= f_idx - 15:
                    dq.popleft()
            for p_pid, pnx, pny in pings_by_frame.get(f_idx, ()):
                recent_farm_ping[2 if p_pid < 5 else 3].append((f_idx, pnx, pny))
            for nnx, nny in neutrals_by_frame.get(f_idx, ()):
                # Assign neutral death to nearest hero on frame (strictly T_180 symmetric)
                best_d_r = min(
                    math.hypot(float(hero_x[f_idx, p, 0]) - nnx, float(hero_x[f_idx, p, 1]) - nny)
                    for p in range(0, 5)
                )
                best_d_d = min(
                    math.hypot(float(hero_x[f_idx, p, 0]) - nnx, float(hero_x[f_idx, p, 1]) - nny)
                    for p in range(5, 10)
                )
                if best_d_r < best_d_d:
                    recent_farm_ping[2].append((f_idx, nnx, nny))
                elif best_d_d < best_d_r:
                    recent_farm_ping[3].append((f_idx, nnx, nny))

        # Update wave equilibrium EMAs
        wave_bal *= ema_decay
        wave_dens *= ema_decay
        c_list = creeps_by_frame.get(f_idx, ())
        if c_list:
            miss_n = sum(1 for _, cx, cy in c_list if cx is None or cy is None)
            miss_ratio = miss_n / len(c_list)
            lane_counts = [0, 0, 0]
            if not is_v2:
                wave_miss_ema_scalar = 0.9 * wave_miss_ema_scalar + 0.1 * miss_ratio
            for team, cx, cy in c_list:
                if cx is None or cy is None:
                    continue
                nx, ny = normalize_entity_coords(cx, cy, coord_scale=coord_scale)
                lane = _lane_of_xy_v2(nx, ny) if is_v2 else _lane_of_xy(nx, ny)
                lane_counts[lane] += 1
                wave_xy[lane, 0] = 0.8 * wave_xy[lane, 0] + 0.2 * nx
                wave_xy[lane, 1] = 0.8 * wave_xy[lane, 1] + 0.2 * ny
                wave_bal[lane] += 1.0 if team == 2 else (-1.0 if team == 3 else 0.0)
                wave_dens[lane] += 1.0
            if is_v2:
                for lane in range(3):
                    if lane_counts[lane] > 0 or miss_n > 0:
                        wave_miss_ema_lanes[lane] = (
                            0.9 * float(wave_miss_ema_lanes[lane]) + 0.1 * miss_ratio
                        )

        # Populate global structure / Roshan / observer diffs + hero min_dist_enemy_obs
        towers_r = towers_d = rax_r = rax_d = 0
        rosh_hp = 0.0
        rosh_alive = 0.0
        for utype, team, _, _, hp_f, _ in active_units.values():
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

        if is_v2:
            global_x[f_idx, GLOBAL_INDEX_V2["rad_towers_alive_norm"]] = towers_r / 11.0
            global_x[f_idx, GLOBAL_INDEX_V2["dir_towers_alive_norm"]] = towers_d / 11.0
            global_x[f_idx, GLOBAL_INDEX_V2["rad_rax_alive_norm"]] = rax_r / 6.0
            global_x[f_idx, GLOBAL_INDEX_V2["dir_rax_alive_norm"]] = rax_d / 6.0
            if rosh_alive < 0.5 and last_rosh_death_gt > -1e5:
                dt_rosh = max(0.0, g_t - last_rosh_death_gt)
                global_x[f_idx, GLOBAL_INDEX_V2["roshan_respawn_window"]] = (
                    1.0 if 480.0 <= dt_rosh <= 660.0 else 0.0
                )
                global_x[f_idx, GLOBAL_INDEX_V2["time_since_roshan_death_norm"]] = min(
                    1.0, dt_rosh / 660.0
                )

        for pid in range(NUM_HEROES):
            enemy_obs = obs_d_xy if pid < 5 else obs_r_xy
            if enemy_obs:
                hx = float(hero_x[f_idx, pid, 0])
                hy = float(hero_x[f_idx, pid, 1])
                md = min(math.hypot(hx - wx, hy - wy) for wx, wy in enemy_obs)
                hero_x[f_idx, pid, HERO_INDEX["min_dist_enemy_obs"]] = min(1.0, md / 2.83)
            else:
                hero_x[f_idx, pid, HERO_INDEX["min_dist_enemy_obs"]] = 1.0

        # Pack map tokens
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
            tier_norm: float = 0.0,
            rune_kind: int = 0,
            cur_f: int = f_idx,
        ) -> None:
            nonlocal tok_i
            if tok_i >= max_map_tokens:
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
            if is_v2:
                row[MAP_INDEX_V2["building_tier_norm"]] = tier_norm
                row[MAP_INDEX_V2["rune_kind_norm"]] = (
                    max(0.0, min(1.0, float(rune_kind) / 8.0)) if tname == "rune" else 0.0
                )
                row[MAP_INDEX_V2["is_rune_token"]] = 1.0 if tname == "rune" else 0.0
                row[MAP_INDEX_V2["is_farm_or_ping_token"]] = (
                    1.0 if tname == "farm_or_ping_centroid" else 0.0
                )
            map_mask[cur_f, tok_i] = 1
            tok_i += 1

        if is_v2:
            # 1. Roshan (1)
            for utype, _, ux, uy, hp_f, _ in active_units.values():
                if utype == "roshan":
                    push_token("roshan", 0.0, ux, uy, hp_f, 1.0)
            # 2. Wave equilibrium (3 fixed lanes, per-lane wave_miss_ema)
            for lane_i, wname in enumerate(("wave_top", "wave_mid", "wave_bot")):
                dens = min(1.0, float(wave_dens[lane_i]) / 10.0)
                bal = max(-1.0, min(1.0, float(wave_bal[lane_i]) / 6.0))
                lane_miss = float(wave_miss_ema_lanes[lane_i])
                push_token(
                    wname,
                    0.0,
                    float(wave_xy[lane_i, 0]),
                    float(wave_xy[lane_i, 1]),
                    dens,
                    max(0.0, 1.0 - lane_miss),
                    bal=bal,
                    miss_f=lane_miss,
                )
            # 3. Structures sorted symmetrically by (tier_priority, abs_pos), interleaved R/D
            rad_structs: list[tuple[str, float, float, float, float, float]] = []
            dir_structs: list[tuple[str, float, float, float, float, float]] = []
            neu_structs: list[tuple[str, float, float, float, float, float]] = []
            for utype, team, ux, uy, hp_f, tier_n in active_units.values():
                if utype == "roshan":
                    continue
                side = -1.0 if team == 2 else (1.0 if team == 3 else 0.0)
                item_s = (utype, side, ux, uy, hp_f, tier_n)
                if team == 2:
                    rad_structs.append(item_s)
                elif team == 3:
                    dir_structs.append(item_s)
                else:
                    neu_structs.append(item_s)

            def _struct_sort_key(
                s: tuple[str, float, float, float, float, float],
            ) -> tuple[int, float, float, float, str]:
                utype_s, _, ux_s, uy_s, _, tier_s = s
                return (
                    _structure_tier_priority(utype_s, tier_s),
                    round(abs(ux_s) + abs(uy_s), 4),
                    round(abs(ux_s), 4),
                    round(abs(uy_s), 4),
                    utype_s,
                )

            rad_structs.sort(key=_struct_sort_key)
            dir_structs.sort(key=_struct_sort_key)
            neu_structs.sort(key=_struct_sort_key)
            for utype, side, ux, uy, hp_f, tier_n in _take_interleaved_symmetric(
                rad_structs, dir_structs, max_map_tokens - tok_i
            ):
                push_token(utype, side, ux, uy, hp_f, 1.0, tier_norm=tier_n)
            for utype, side, ux, uy, hp_f, tier_n in neu_structs:
                push_token(utype, side, ux, uy, hp_f, 1.0, tier_norm=tier_n)

            def _ward_sort_key(
                w: tuple[float, float, float, float],
            ) -> tuple[float, float, float]:
                _, wx_s, wy_s, age_s = w
                return (
                    round(age_s, 4),
                    round(abs(wx_s) + abs(wy_s), 4),
                    round(abs(wx_s), 4),
                )

            def _push_wards_symmetric(
                w_kind: str,
                w_tname: str,
                w_max_age: float,
                rem_slots: int,
                cur_f: int = f_idx,
            ) -> None:
                rad_w: list[tuple[float, float, float, float]] = []
                dir_w: list[tuple[float, float, float, float]] = []
                for kind, team, wx, wy, sf in active_wards.values():
                    if kind != w_kind:
                        continue
                    age = min(1.0, max(0.0, float(cur_f - sf)) / w_max_age)
                    if team == 2:
                        rad_w.append((-1.0, wx, wy, age))
                    elif team == 3:
                        dir_w.append((1.0, wx, wy, age))
                rad_w.sort(key=_ward_sort_key)
                dir_w.sort(key=_ward_sort_key)
                for side, wx, wy, age in _take_interleaved_symmetric(rad_w, dir_w, rem_slots):
                    push_token(w_tname, side, wx, wy, 1.0, age)

            # 4. Active Observer Wards interleaved Radiant/Dire (symmetric odd-slot drop)
            _push_wards_symmetric("obs", "obs_ward", 360.0, max_map_tokens - tok_i)

            # 5. Active Runes (with kind) BEFORE sentry wards
            runes_sorted = sorted(
                active_runes.values(),
                key=lambda r: (r[2], round(abs(r[0]) + abs(r[1]), 4), round(abs(r[0]), 4)),
            )
            for rx, ry, rkind in runes_sorted:
                push_token("rune", 0.0, rx, ry, 1.0, 1.0, rune_kind=rkind)

            # 6. Farm/Ping Centroids (1 Radiant + 1 Dire) BEFORE sentry wards (symmetric drop)
            rad_fp: list[tuple[float, float, float, float, float]] = []
            dir_fp: list[tuple[float, float, float, float, float]] = []
            for team_key, side, target_list in ((2, -1.0, rad_fp), (3, 1.0, dir_fp)):
                dq = recent_farm_ping[team_key]
                if dq:
                    cx = sum(item[1] for item in dq) / float(len(dq))
                    cy = sum(item[2] for item in dq) / float(len(dq))
                    dens_fp = min(1.0, float(len(dq)) / 10.0)
                    rec_fp = max(0.0, 1.0 - float(f_idx - dq[-1][0]) / 15.0)
                    target_list.append((side, cx, cy, dens_fp, rec_fp))
            for side, cx, cy, dens_fp, rec_fp in _take_interleaved_symmetric(
                rad_fp, dir_fp, max_map_tokens - tok_i
            ):
                push_token("farm_or_ping_centroid", side, cx, cy, dens_fp, rec_fp)

            # 7. Active Sentry Wards interleaved Radiant/Dire (symmetric odd-slot drop)
            _push_wards_symmetric("sen", "sen_ward", 420.0, max_map_tokens - tok_i)
        else:
            # v1 packing (100% preserved)
            # 1. Roshan
            for utype, _, ux, uy, hp_f, _ in active_units.values():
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
                    max(0.0, 1.0 - wave_miss_ema_scalar),
                    bal=bal,
                    miss_f=wave_miss_ema_scalar,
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
            for utype, team, ux, uy, hp_f, _ in active_units.values():
                if utype != "roshan":
                    side = -1.0 if team == 2 else (1.0 if team == 3 else 0.0)
                    push_token(utype, side, ux, uy, hp_f, 1.0)
            # 5. Active runes
            for rx, ry, _ in active_runes.values():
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
                schema_version=schema_version,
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
        schema_version=schema_version,
    )


@final
class ShardedDatasetWriter:
    """Streaming shard writer flushing fixed-size shards with O(shard_size) peak RAM."""

    def __init__(
        self,
        out_dir: Path,
        *,
        shard_size: int = 256,
        overwrite: bool = False,
        schema_version: int | None = None,
    ) -> None:
        if shard_size <= 0:
            raise ValueError(f"shard_size must be positive, got {shard_size}")
        self.out_dir: Path = out_dir.expanduser().resolve()
        if self.out_dir.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing shard directory: {self.out_dir}")
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.shard_size: int = shard_size
        self._schema_version: int | None = schema_version
        if schema_version is not None:
            get_schema_dims(schema_version)

        self._buffer: list[MatchETLResult] = []
        self._shard_id: int = 0
        self._match_index: dict[str, dict[str, object]] = {}
        self._shard_summaries: list[dict[str, object]] = []
        self._quarantine_rows: list[list[object]] = []
        self._death_errs: list[float] = []
        self._audit_modes: set[str] = set()
        self._reason_counts: Counter[str] = Counter()
        self._num_input: int = 0
        self._num_accepted: int = 0
        self._num_quarantined: int = 0
        self._paused_cnt: int = 0
        self._wraith_excluded_total: int = 0
        self._total_frames: int = 0
        self._finalized: bool = False

    def add(self, result: MatchETLResult) -> None:
        """Ingest one MatchETLResult, flushing to disk whenever shard_size accepted accumulate."""
        if self._finalized:
            raise RuntimeError("Cannot add results after ShardedDatasetWriter.finalize()")
        if self._schema_version is None:
            self._schema_version = result.schema_version
            get_schema_dims(self._schema_version)

        self._num_input += 1
        if result.alignment is not None:
            self._wraith_excluded_total += result.alignment.n_wraith_delay_excluded
            self._audit_modes.add(result.alignment.audit_mode)

        if result.quarantined or result.hero_x is None:
            self._num_quarantined += 1
            self._reason_counts[_bucket_quarantine_reason(result.quarantine_reason)] += 1
            self._quarantine_rows.append(
                [
                    result.match_id,
                    result.quarantine_reason,
                    result.alignment.max_death_error_s if result.alignment else "",
                    len(result.alignment.pause_intervals) if result.alignment else "",
                ]
            )
            return

        if result.schema_version != self._schema_version:
            raise ValueError(
                f"Mixed schema versions in shard dataset: expected {self._schema_version}, "
                f"got {result.schema_version} for match_id={result.match_id}"
            )

        self._num_accepted += 1
        self._total_frames += result.num_frames
        if result.alignment is not None:
            self._death_errs.append(result.alignment.max_death_error_s)
            if len(result.alignment.pause_intervals) > 0:
                self._paused_cnt += 1

        self._buffer.append(result)
        if len(self._buffer) >= self.shard_size:
            self._flush_buffer()

    def _flush_buffer(self) -> None:
        if not self._buffer:
            return
        resolved_sv = (
            self._schema_version if self._schema_version is not None else SCHEMA_VERSION_V1
        )
        hero_dim, map_dim, global_dim, max_map_tokens = get_schema_dims(resolved_sv)

        chunk = self._buffer
        total_t = sum(r.num_frames for r in chunk)
        shard_id = self._shard_id
        shard_dir = self.out_dir / f"shard_{shard_id:04d}"
        shard_dir.mkdir(parents=True, exist_ok=True)

        hero_arr = np.empty((total_t, NUM_HEROES, hero_dim), dtype=np.float16)
        map_arr = np.empty((total_t, max_map_tokens, map_dim), dtype=np.float16)
        mask_arr = np.empty((total_t, max_map_tokens), dtype=np.uint8)
        edge_arr = np.empty((total_t, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=np.float16)
        glob_arr = np.empty((total_t, global_dim), dtype=np.float16)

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

            self._match_index[str(r.match_id)] = {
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
        self._shard_summaries.append(
            {"shard_id": shard_id, "num_matches": len(chunk), "num_frames": total_t}
        )
        self._shard_id += 1
        self._buffer.clear()

    def finalize(self, *, extra_audit: dict[str, object] | None = None) -> dict[str, object]:
        """Flush any remaining buffered matches and write index.json, quarantine CSV, and audit."""
        if self._finalized:
            raise RuntimeError("ShardedDatasetWriter.finalize() already called")
        self._flush_buffer()
        self._finalized = True

        resolved_sv = (
            self._schema_version if self._schema_version is not None else SCHEMA_VERSION_V1
        )
        hero_dim, map_dim, global_dim, max_map_tokens = get_schema_dims(resolved_sv)

        q_path = self.out_dir / "quarantine_matches.csv"
        with q_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["match_id", "reason", "max_death_error_s", "num_pauses"])
            writer.writerows(self._quarantine_rows)

        resolved_audit_mode = (
            next(iter(self._audit_modes))
            if len(self._audit_modes) == 1
            else ("causal_v2" if resolved_sv == SCHEMA_VERSION_V2 else "symmetric")
        )
        audit: dict[str, object] = {
            "schema_version": resolved_sv,
            "audit_mode": resolved_audit_mode,
            "hero_dim": hero_dim,
            "map_dim": map_dim,
            "global_dim": global_dim,
            "max_map_tokens": max_map_tokens,
            "num_input": self._num_input,
            "num_accepted": self._num_accepted,
            "num_quarantined": self._num_quarantined,
            "accepted": self._num_accepted,
            "quarantined": self._num_quarantined,
            "quarantine_reason_counts": dict(sorted(self._reason_counts.items())),
            "wraith_delay_excluded_total": self._wraith_excluded_total,
            "paused_matches_accepted": self._paused_cnt,
            "max_death_error_s_overall": max(self._death_errs) if self._death_errs else 0.0,
            "p99_death_error_s_overall": (
                float(np.percentile(self._death_errs, 99)) if self._death_errs else 0.0
            ),
            "total_frames": self._total_frames,
            "shards": self._shard_summaries,
        }
        if extra_audit:
            audit.update(extra_audit)

        write_json(
            self.out_dir / "index.json",
            {
                "schema_version": resolved_sv,
                "hero_dim": hero_dim,
                "map_dim": map_dim,
                "global_dim": global_dim,
                "max_map_tokens": max_map_tokens,
                "matches": self._match_index,
                "shards": self._shard_summaries,
            },
            overwrite=True,
        )
        write_json(self.out_dir / "etl_audit.json", audit, overwrite=True)
        return audit


def write_sharded_dataset(
    results: list[MatchETLResult],
    out_dir: Path,
    *,
    shard_size: int = 256,
    overwrite: bool = False,
    schema_version: int | None = None,
) -> dict[str, object]:
    """Write extracted match tensors into sharded .npy memmap files + index.json."""
    resolved_sv = schema_version
    if resolved_sv is None:
        accepted = [r for r in results if not r.quarantined and r.hero_x is not None]
        if accepted:
            resolved_sv = accepted[0].schema_version
        elif results:
            resolved_sv = results[0].schema_version
        else:
            resolved_sv = SCHEMA_VERSION_V1

    writer = ShardedDatasetWriter(
        out_dir,
        shard_size=shard_size,
        overwrite=overwrite,
        schema_version=resolved_sv,
    )
    for res in results:
        writer.add(res)
    return writer.finalize()
