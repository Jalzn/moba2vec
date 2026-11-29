"""Single source of truth for 1 Hz feature channels, T_180 swap rules, and B1 masking.

All ETL, dataset augmentations, modality ablations, and Event-Tag-Masked evaluation
MUST reference channel indices from this module rather than hardcoding integers.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Spatial & temporal constants (Decisions D2, D4, D5)
# ---------------------------------------------------------------------------
NUM_HEROES: int = 10
RADIANT_SLOTS: tuple[int, ...] = (0, 1, 2, 3, 4)
DIRE_SLOTS: tuple[int, ...] = (5, 6, 7, 8, 9)

COORD_CENTER: float = 16384.0
COORD_SCALE: float = 8192.0
PREHORN_SECONDS: int = 60
DEFAULT_WINDOW_S: int = 30
DEFAULT_STRIDE_S: int = 15

MAX_MAP_TOKENS: int = 48
HERO_DIM: int = 64
MAP_TOKEN_DIM: int = 12
EDGE_CL_DIM: int = 4
GLOBAL_DIM: int = 24

# ---------------------------------------------------------------------------
# Hero node channels: (10, 64)
# All non-coordinate quantities are already expressed relative to the hero's
# own team (ally vs. enemy), so under T_swap only world-space vectors flip sign.
# ---------------------------------------------------------------------------
HERO_CHANNELS: tuple[str, ...] = (
    # Kinematics (10: 0..9)
    "pos_x",  # 0  flips under T_180
    "pos_y",  # 1  flips under T_180
    "vel_x",  # 2  flips under T_180
    "vel_y",  # 3  flips under T_180
    "speed",  # 4
    "dist_river_signed",  # 5  flips under T_180 (negative Radiant, positive Dire)
    "dist_ally_base",  # 6
    "dist_enemy_base",  # 7
    "dist_mid_center",  # 8
    "is_teleport_jump",  # 9
    # Vitals & availability (9: 10..18)
    "hp_frac",  # 10
    "mana_frac",  # 11
    "log_max_hp",  # 12
    "log_max_mana",  # 13
    "is_alive",  # 14
    "log_respawn_s",  # 15
    "buyback_ready",  # 16
    "log_buyback_cd_s",  # 17
    "has_aegis",  # 18  [B1 Event-Tag-Masked]
    # Economy, vision & progression (18: 19..36)
    "asinh_net_worth",  # 19  [no_networth ablation]
    "nw_team_share",  # 20  [no_networth ablation]
    "asinh_nw_delta_15s",  # 21  [no_networth ablation]
    "asinh_total_xp",  # 22
    "xp_team_share",  # 23
    "asinh_xp_delta_15s",  # 24
    "level_norm",  # 25
    "asinh_last_hits",  # 26
    "asinh_denies",  # 27
    "asinh_camps_stacked",  # 28
    "asinh_obs_placed",  # 29
    "asinh_sen_placed",  # 30
    "asinh_wards_destroyed",  # 31
    "asinh_smokes_used",  # 32  [B1 Event-Tag-Masked]
    "asinh_commands_15s",  # 33
    "asinh_hero_dmg_cum",  # 34
    "asinh_tower_dmg_cum",  # 35
    "asinh_heal_and_stuns_cum",  # 36
    # Real CC & modifier intervals in second t (11: 37..47)
    "cc_stun",  # 37
    "cc_hex",  # 38
    "cc_root_leash",  # 39
    "cc_silence_mute",  # 40
    "cc_disarm",  # 41
    "cc_break",  # 42
    "cc_taunt_fear",  # 43
    "cc_slow",  # 44
    "buff_debuff_immune",  # 45
    "buff_invisible",  # 46
    "buff_smoke",  # 47  [B1 Event-Tag-Masked]
    # Discrete 1s combat-log & ping aggregates in (t-1, t] (12: 48..59)
    "cl_dmg_dealt_heroes",  # 48
    "cl_dmg_taken_heroes",  # 49
    "cl_dmg_dealt_buildings",  # 50  [B1 Event-Tag-Masked]
    "cl_heal_dealt",  # 51
    "cl_heal_received",  # 52
    "cl_kills_1s",  # 53
    "cl_deaths_1s",  # 54
    "cl_assists_1s",  # 55
    "cl_ability_casts_1s",  # 56
    "cl_item_uses_1s",  # 57
    "cl_purchase_value_1s",  # 58
    "ping_nearby_1s",  # 59
    # Honest partial-visibility proxies (4: 60..63)
    "vis_enemy_decay_5s",  # 60
    "vis_enemy_decay_20s",  # 61
    "vis_enemy_decay_60s",  # 62
    "min_dist_enemy_obs",  # 63
)
assert len(HERO_CHANNELS) == HERO_DIM
HERO_INDEX: dict[str, int] = {name: i for i, name in enumerate(HERO_CHANNELS)}

# ---------------------------------------------------------------------------
# Map entity token channels: (48, 12)
# ---------------------------------------------------------------------------
MAP_TOKEN_TYPES: tuple[str, ...] = (
    "tower",  # 0
    "barracks",  # 1
    "ancient",  # 2
    "outpost",  # 3
    "roshan",  # 4
    "obs_ward",  # 5
    "sen_ward",  # 6
    "wave_top",  # 7
    "wave_mid",  # 8
    "wave_bot",  # 9
    "rune",  # 10
    "farm_or_ping_centroid",  # 11
)
MAP_TYPE_INDEX: dict[str, int] = {name: i for i, name in enumerate(MAP_TOKEN_TYPES)}

MAP_CHANNELS: tuple[str, ...] = (
    "type_id_norm",  # 0  type_id / (len(MAP_TOKEN_TYPES) - 1)
    "side",  # 1  -1.0 Radiant, 0.0 Neutral, +1.0 Dire (flips under T_180)
    "pos_x",  # 2  flips under T_180
    "pos_y",  # 3  flips under T_180
    "hp_or_density",  # 4  HP frac for structures/Roshan, or event density
    "age_or_reliability",  # 5  normalized ward age or wave reliability [0, 1]
    "is_building",  # 6
    "is_roshan",  # 7
    "is_ward",  # 8
    "is_wave",  # 9
    "wave_balance_signed",  # 10 Radiant-Dire creep death balance (flips under T_180)
    "missingness_flag",  # 11 fraction of positionless creepdeaths in window
)
assert len(MAP_CHANNELS) == MAP_TOKEN_DIM
MAP_INDEX: dict[str, int] = {name: i for i, name in enumerate(MAP_CHANNELS)}

# ---------------------------------------------------------------------------
# Direct combat-log hero-to-hero edges: (10, 10, 4)
# ---------------------------------------------------------------------------
EDGE_CL_CHANNELS: tuple[str, ...] = (
    "dmg_i_to_j",  # 0
    "heal_or_buff_i_to_j",  # 1
    "cc_i_to_j",  # 2
    "kill_or_assist_i_to_j",  # 3
)
assert len(EDGE_CL_CHANNELS) == EDGE_CL_DIM

# ---------------------------------------------------------------------------
# Global context channels: (24,)
# Signed team diffs follow (Radiant - Dire) convention and flip sign under T_180.
# ---------------------------------------------------------------------------
GLOBAL_CHANNELS: tuple[str, ...] = (
    "log_game_time",  # 0
    "time_sin_1",  # 1
    "time_cos_1",  # 2
    "time_sin_2",  # 3
    "time_cos_2",  # 4
    "is_prehorn",  # 5
    "day_night_sin",  # 6
    "day_night_cos",  # 7
    "roshan_alive",  # 8   [B1 Event-Tag-Masked]
    "roshan_hp_frac",  # 9  [B1 Event-Tag-Masked]
    "aegis_time_remaining",  # 10 [B1 Event-Tag-Masked]
    "aegis_side",  # 11 flips under T_180 [B1 Event-Tag-Masked]
    "glyph_radiant_recent",  # 12 swaps with 13 [B1 Event-Tag-Masked]
    "glyph_dire_recent",  # 13 swaps with 12 [B1 Event-Tag-Masked]
    "scan_radiant_recent",  # 14 swaps with 15
    "scan_dire_recent",  # 15 swaps with 14
    "smoke_radiant_recent",  # 16 swaps with 17 [B1 Event-Tag-Masked]
    "smoke_dire_recent",  # 17 swaps with 16 [B1 Event-Tag-Masked]
    "diff_net_worth",  # 18 flips under T_180 [no_networth ablation]
    "diff_total_xp",  # 19 flips under T_180
    "diff_kills",  # 20 flips under T_180
    "diff_towers_alive",  # 21 flips under T_180 [B1 Event-Tag-Masked]
    "diff_barracks_alive",  # 22 flips under T_180 [B1 Event-Tag-Masked]
    "diff_obs_active",  # 23 flips under T_180
)
assert len(GLOBAL_CHANNELS) == GLOBAL_DIM
GLOBAL_INDEX: dict[str, int] = {name: i for i, name in enumerate(GLOBAL_CHANNELS)}

# ---------------------------------------------------------------------------
# Symmetry (T_180 / T_swap) index tables
# ---------------------------------------------------------------------------
HERO_SIGN_FLIP_INDICES: tuple[int, ...] = tuple(
    HERO_INDEX[name] for name in ("pos_x", "pos_y", "vel_x", "vel_y", "dist_river_signed")
)
MAP_SIGN_FLIP_INDICES: tuple[int, ...] = tuple(
    MAP_INDEX[name] for name in ("side", "pos_x", "pos_y", "wave_balance_signed")
)
GLOBAL_SIGN_FLIP_INDICES: tuple[int, ...] = tuple(
    GLOBAL_INDEX[name]
    for name in (
        "aegis_side",
        "diff_net_worth",
        "diff_total_xp",
        "diff_kills",
        "diff_towers_alive",
        "diff_barracks_alive",
        "diff_obs_active",
    )
)
GLOBAL_SWAP_PAIRS: tuple[tuple[int, int], ...] = (
    (GLOBAL_INDEX["glyph_radiant_recent"], GLOBAL_INDEX["glyph_dire_recent"]),
    (GLOBAL_INDEX["scan_radiant_recent"], GLOBAL_INDEX["scan_dire_recent"]),
    (GLOBAL_INDEX["smoke_radiant_recent"], GLOBAL_INDEX["smoke_dire_recent"]),
)

# ---------------------------------------------------------------------------
# Benchmark 1 Event-Tag-Masked indices (Decision D5: anti-circularity)
# ---------------------------------------------------------------------------
B1_MASKED_HERO_INDICES: tuple[int, ...] = tuple(
    HERO_INDEX[name]
    for name in (
        "has_aegis",
        "asinh_smokes_used",
        "buff_smoke",
        "cl_dmg_dealt_buildings",
    )
)
B1_MASKED_GLOBAL_INDICES: tuple[int, ...] = tuple(
    GLOBAL_INDEX[name]
    for name in (
        "roshan_alive",
        "roshan_hp_frac",
        "aegis_time_remaining",
        "aegis_side",
        "glyph_radiant_recent",
        "glyph_dire_recent",
        "smoke_radiant_recent",
        "smoke_dire_recent",
        "diff_towers_alive",
        "diff_barracks_alive",
    )
)

# ---------------------------------------------------------------------------
# Modality & confounder ablation channel groups
# ---------------------------------------------------------------------------
HERO_ST_ONLY_INDICES: tuple[int, ...] = tuple(range(0, 37))
HERO_CL_ONLY_INDICES: tuple[int, ...] = tuple(range(37, 64))
HERO_NETWORTH_INDICES: tuple[int, ...] = tuple(
    HERO_INDEX[name] for name in ("asinh_net_worth", "nw_team_share", "asinh_nw_delta_15s")
)
GLOBAL_NETWORTH_INDICES: tuple[int, ...] = (GLOBAL_INDEX["diff_net_worth"],)

# Macro-state / cumulative match-identity channels dropped selectively in SSL contrastive views
HERO_MACRO_SHORTCUT_INDICES: tuple[int, ...] = tuple(
    HERO_INDEX[name]
    for name in (
        "asinh_net_worth",
        "asinh_total_xp",
        "level_norm",
        "asinh_last_hits",
        "asinh_denies",
        "asinh_camps_stacked",
        "asinh_obs_placed",
        "asinh_sen_placed",
        "asinh_wards_destroyed",
        "asinh_hero_dmg_cum",
        "asinh_tower_dmg_cum",
        "asinh_heal_and_stuns_cum",
    )
)
GLOBAL_MACRO_SHORTCUT_INDICES: tuple[int, ...] = tuple(
    GLOBAL_INDEX[name]
    for name in (
        "log_game_time",
        "time_sin_1",
        "time_cos_1",
        "time_sin_2",
        "time_cos_2",
        "diff_net_worth",
        "diff_total_xp",
        "diff_kills",
        "diff_towers_alive",
        "diff_barracks_alive",
    )
)


def normalize_entity_coords(x: float, y: float) -> tuple[float, float]:
    """Map Source-2 entity coordinates [0, 32768]^2 to clipped [-1, 1]^2."""
    nx = max(-1.0, min(1.0, (x - COORD_CENTER) / COORD_SCALE))
    ny = max(-1.0, min(1.0, (y - COORD_CENTER) / COORD_SCALE))
    return nx, ny


def normalize_origin_coords(x: float, y: float) -> tuple[float, float]:
    """Map origin-centered ping/combat-log coordinates to clipped [-1, 1]^2."""
    nx = max(-1.0, min(1.0, x / COORD_SCALE))
    ny = max(-1.0, min(1.0, y / COORD_SCALE))
    return nx, ny


def apply_t_swap_window(
    hero_x: NDArray[np.floating],
    map_x: NDArray[np.floating],
    edges_cl: NDArray[np.floating],
    global_x: NDArray[np.floating],
) -> tuple[
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
]:
    """Apply canonical Radiant<->Dire T_180 swap operator on a (T, ...) window.

    This operator is an exact involution: T_swap(T_swap(X)) == X.
    """
    swap_order = np.array([5, 6, 7, 8, 9, 0, 1, 2, 3, 4], dtype=np.int64)

    out_hero = hero_x[:, swap_order, :].copy()
    out_hero[:, :, list(HERO_SIGN_FLIP_INDICES)] *= -1.0

    out_map = map_x.copy()
    out_map[:, :, list(MAP_SIGN_FLIP_INDICES)] *= -1.0

    out_edges = edges_cl[:, swap_order, :, :][:, :, swap_order, :].copy()

    out_global = global_x.copy()
    out_global[:, list(GLOBAL_SIGN_FLIP_INDICES)] *= -1.0
    for idx_r, idx_d in GLOBAL_SWAP_PAIRS:
        tmp = out_global[:, idx_r].copy()
        out_global[:, idx_r] = out_global[:, idx_d]
        out_global[:, idx_d] = tmp

    return out_hero, out_map, out_edges, out_global


def apply_event_tag_mask(
    hero_x: NDArray[np.floating],
    map_x: NDArray[np.floating],
    global_x: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """Zero out explicit event-tag channels for Benchmark 1 Event-Tag-Masked mode."""
    out_hero = hero_x.copy()
    out_hero[:, :, list(B1_MASKED_HERO_INDICES)] = 0.0

    out_map = map_x.copy()
    # Zero HP channel on Roshan and building tokens so death/damage events cannot leak.
    hp_col = MAP_INDEX["hp_or_density"]
    is_bldg = out_map[:, :, MAP_INDEX["is_building"]] > 0.5
    is_rosh = out_map[:, :, MAP_INDEX["is_roshan"]] > 0.5
    out_map[:, :, hp_col] = np.where(is_bldg | is_rosh, 0.0, out_map[:, :, hp_col])

    out_global = global_x.copy()
    out_global[:, list(B1_MASKED_GLOBAL_INDICES)] = 0.0

    return out_hero, out_map, out_global
