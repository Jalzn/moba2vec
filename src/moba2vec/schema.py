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
SCHEMA_VERSION_V1: int = 1
SCHEMA_VERSION_V2: int = 2

NUM_HEROES: int = 10
RADIANT_SLOTS: tuple[int, ...] = (0, 1, 2, 3, 4)
DIRE_SLOTS: tuple[int, ...] = (5, 6, 7, 8, 9)

COORD_CENTER: float = 16384.0
COORD_SCALE: float = 8192.0
COORD_SCALE_V2: float = 9600.0
PREHORN_SECONDS: int = 60
DEFAULT_WINDOW_S: int = 30
DEFAULT_STRIDE_S: int = 15

MAX_MAP_TOKENS: int = 48
HERO_DIM: int = 64
MAP_TOKEN_DIM: int = 12
EDGE_CL_DIM: int = 4
GLOBAL_DIM: int = 24

MAX_MAP_TOKENS_V2: int = 80
HERO_DIM_V2: int = 80
MAP_DIM_V2: int = 16
MAP_TOKEN_DIM_V2: int = MAP_DIM_V2
GLOBAL_DIM_V2: int = 32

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
    "asinh_tower_dmg_cum",  # 35  [B1 Event-Tag-Masked]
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
    "cl_item_uses_1s",  # 57  [B1 Event-Tag-Masked]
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
    "heal_or_buff_i_to_j",  # 1  [B1 Event-Tag-Masked]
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
        "asinh_tower_dmg_cum",
        "buff_smoke",
        "cl_dmg_dealt_buildings",
        "cl_item_uses_1s",
    )
)
B1_MASKED_EDGE_CL_INDICES: tuple[int, ...] = (EDGE_CL_CHANNELS.index("heal_or_buff_i_to_j"),)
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


# ---------------------------------------------------------------------------
# Schema v2 channel extensions (80 hero, 16 map, 32 global, 80 map tokens)
# All v1 indices [0..63], [0..11], [0..23] remain identical for backward compat.
# ---------------------------------------------------------------------------
HERO_CHANNELS_V2_EXTRA: tuple[str, ...] = (
    "unspent_gold_asinh",  # 64  asinh((ReliableGold + UnreliableGold) / 1000)
    "buyback_affordable",  # 65  1.0 iff bb_rem <= 0 and unspent >= 200 + NW/13
    "nw_team_rank",  # 66  [0..1] normalized NW rank within team (0=Pos5, 1=Pos1)
    "xp_team_rank",  # 67  [0..1] normalized XP rank within team
    "st_healing_asinh",  # 68  asinh(Healing / 1000)
    "st_stuns_asinh",  # 69  asinh(Stuns / 10)
    "st_teamfight_part",  # 70  clip(TeamFightParticipation, 0, 1)
    "mod_teleporting",  # 71  modifier_teleporting active overlap
    "mod_banish_or_save",  # 72  Cyclone/Eul/Astral/Disruption/Phase/Song/Duel/Lasso/Curse
    "item_seen_blink",  # 73  persistent flag once Blink variant observed
    "item_seen_bkb",  # 74  persistent flag once BKB or BKB immune observed
    "item_seen_save_mobility",  # 75  Force/Pike/Glimmer/Eul/Wind Waker/Lotus
    "item_seen_team_aura",  # 76  Pipe/Crimson/Mek/Greaves/Solar/Vladmir/Assault
    "item_seen_control_core",  # 77  Hex/Abyssal/Orchid/Bloodthorn/Atos/Gleipnir/Nullifier/Refresher
    "item_bkb_blink_recent_30s",  # 78  exp(-dt / 30) after BKB/Blink/Refresher activation
    "cl_roshan_dmg_1s",  # 79  asinh(roshan_dmg_sum / 150) [B1 Event-Tag-Masked v2]
)
HERO_CHANNELS_V2: tuple[str, ...] = HERO_CHANNELS + HERO_CHANNELS_V2_EXTRA
assert len(HERO_CHANNELS_V2) == HERO_DIM_V2
HERO_INDEX_V2: dict[str, int] = {name: i for i, name in enumerate(HERO_CHANNELS_V2)}

MAP_CHANNELS_V2_EXTRA: tuple[str, ...] = (
    "building_tier_norm",  # 12  T1=0.25, T2=0.5, T3=0.75, T4/Ancient=1.0
    "rune_kind_norm",  # 13  clip(kind / 8.0, 0, 1) for runes
    "is_rune_token",  # 14  1.0 for rune tokens
    "is_farm_or_ping_token",  # 15  1.0 for farm_or_ping_centroid tokens
)
MAP_CHANNELS_V2: tuple[str, ...] = MAP_CHANNELS + MAP_CHANNELS_V2_EXTRA
assert len(MAP_CHANNELS_V2) == MAP_DIM_V2
MAP_INDEX_V2: dict[str, int] = {name: i for i, name in enumerate(MAP_CHANNELS_V2)}

GLOBAL_CHANNELS_V2_EXTRA: tuple[str, ...] = (
    "rad_towers_alive_norm",  # 24  swaps with 25 [B1 Event-Tag-Masked v2]
    "dir_towers_alive_norm",  # 25  swaps with 24 [B1 Event-Tag-Masked v2]
    "rad_rax_alive_norm",  # 26  swaps with 27 [B1 Event-Tag-Masked v2]
    "dir_rax_alive_norm",  # 27  swaps with 26 [B1 Event-Tag-Masked v2]
    "roshan_respawn_window",  # 28  1.0 if 480 <= dt_rosh <= 660 [B1 Event-Tag-Masked v2]
    "time_since_roshan_death_norm",  # 29  clip(dt_rosh / 660, 0, 1) [B1 Event-Tag-Masked v2]
    "rad_enemies_offmap_15s_frac",  # 30  swaps with 31
    "dir_enemies_offmap_15s_frac",  # 31  swaps with 30
)
GLOBAL_CHANNELS_V2: tuple[str, ...] = GLOBAL_CHANNELS + GLOBAL_CHANNELS_V2_EXTRA
assert len(GLOBAL_CHANNELS_V2) == GLOBAL_DIM_V2
GLOBAL_INDEX_V2: dict[str, int] = {name: i for i, name in enumerate(GLOBAL_CHANNELS_V2)}

# Schema v2 T_180 / T_swap symmetry tables
HERO_SIGN_FLIP_INDICES_V2: tuple[int, ...] = HERO_SIGN_FLIP_INDICES
MAP_SIGN_FLIP_INDICES_V2: tuple[int, ...] = MAP_SIGN_FLIP_INDICES
GLOBAL_SIGN_FLIP_INDICES_V2: tuple[int, ...] = GLOBAL_SIGN_FLIP_INDICES
GLOBAL_SWAP_PAIRS_V2: tuple[tuple[int, int], ...] = GLOBAL_SWAP_PAIRS + (
    (GLOBAL_INDEX_V2["rad_towers_alive_norm"], GLOBAL_INDEX_V2["dir_towers_alive_norm"]),
    (GLOBAL_INDEX_V2["rad_rax_alive_norm"], GLOBAL_INDEX_V2["dir_rax_alive_norm"]),
    (
        GLOBAL_INDEX_V2["rad_enemies_offmap_15s_frac"],
        GLOBAL_INDEX_V2["dir_enemies_offmap_15s_frac"],
    ),
)

# Schema v2 Benchmark 1 Event-Tag-Masked indices (anti-circularity)
HERO_EVENT_TAG_MASK_INDICES_V2: tuple[int, ...] = B1_MASKED_HERO_INDICES + (
    HERO_INDEX_V2["cl_roshan_dmg_1s"],
)
GLOBAL_EVENT_TAG_MASK_INDICES_V2: tuple[int, ...] = B1_MASKED_GLOBAL_INDICES + (
    GLOBAL_INDEX_V2["rad_towers_alive_norm"],
    GLOBAL_INDEX_V2["dir_towers_alive_norm"],
    GLOBAL_INDEX_V2["rad_rax_alive_norm"],
    GLOBAL_INDEX_V2["dir_rax_alive_norm"],
    GLOBAL_INDEX_V2["roshan_respawn_window"],
    GLOBAL_INDEX_V2["time_since_roshan_death_norm"],
)

B1_MASKED_HERO_INDICES_V2: tuple[int, ...] = HERO_EVENT_TAG_MASK_INDICES_V2
B1_MASKED_GLOBAL_INDICES_V2: tuple[int, ...] = GLOBAL_EVENT_TAG_MASK_INDICES_V2

# Schema v2 modality & confounder ablation channel groups
HERO_ST_ONLY_INDICES_V2: tuple[int, ...] = HERO_ST_ONLY_INDICES + tuple(range(64, 71))
HERO_CL_ONLY_INDICES_V2: tuple[int, ...] = HERO_CL_ONLY_INDICES + tuple(range(71, 80))
HERO_NETWORTH_INDICES_V2: tuple[int, ...] = HERO_NETWORTH_INDICES + (
    HERO_INDEX_V2["unspent_gold_asinh"],
    HERO_INDEX_V2["buyback_affordable"],
    HERO_INDEX_V2["nw_team_rank"],
)
GLOBAL_NETWORTH_INDICES_V2: tuple[int, ...] = GLOBAL_NETWORTH_INDICES
HERO_MACRO_SHORTCUT_INDICES_V2: tuple[int, ...] = HERO_MACRO_SHORTCUT_INDICES + (
    HERO_INDEX_V2["unspent_gold_asinh"],
    HERO_INDEX_V2["st_healing_asinh"],
    HERO_INDEX_V2["st_stuns_asinh"],
)
GLOBAL_MACRO_SHORTCUT_INDICES_V2: tuple[int, ...] = GLOBAL_MACRO_SHORTCUT_INDICES + (
    GLOBAL_INDEX_V2["rad_towers_alive_norm"],
    GLOBAL_INDEX_V2["dir_towers_alive_norm"],
    GLOBAL_INDEX_V2["rad_rax_alive_norm"],
    GLOBAL_INDEX_V2["dir_rax_alive_norm"],
)


def get_schema_dims(schema_version: int) -> tuple[int, int, int, int]:
    """Return (hero_dim, map_dim, global_dim, max_map_tokens) for a schema version."""
    if schema_version == SCHEMA_VERSION_V1:
        return (HERO_DIM, MAP_TOKEN_DIM, GLOBAL_DIM, MAX_MAP_TOKENS)
    if schema_version == SCHEMA_VERSION_V2:
        return (HERO_DIM_V2, MAP_DIM_V2, GLOBAL_DIM_V2, MAX_MAP_TOKENS_V2)
    raise ValueError(f"Unsupported schema_version: {schema_version} (expected 1 or 2)")


def infer_schema_version(hero_dim: int, map_dim: int, global_dim: int) -> int:
    """Validate and infer schema version (1 or 2) from trailing tensor dimensions."""
    if (hero_dim, map_dim, global_dim) == (HERO_DIM, MAP_TOKEN_DIM, GLOBAL_DIM):
        return SCHEMA_VERSION_V1
    if (hero_dim, map_dim, global_dim) == (HERO_DIM_V2, MAP_DIM_V2, GLOBAL_DIM_V2):
        return SCHEMA_VERSION_V2
    raise ValueError(
        "Unsupported tensor dimensions for schema v1/v2: "
        f"hero_dim={hero_dim}, map_dim={map_dim}, global_dim={global_dim}. "
        f"Expected ({HERO_DIM}, {MAP_TOKEN_DIM}, {GLOBAL_DIM}) or "
        f"({HERO_DIM_V2}, {MAP_DIM_V2}, {GLOBAL_DIM_V2})."
    )


def normalize_entity_coords(
    x: float,
    y: float,
    *,
    coord_scale: float = COORD_SCALE,
) -> tuple[float, float]:
    """Map Source-2 entity coordinates [0, 32768]^2 to clipped [-1, 1]^2."""
    nx = max(-1.0, min(1.0, (x - COORD_CENTER) / coord_scale))
    ny = max(-1.0, min(1.0, (y - COORD_CENTER) / coord_scale))
    return nx, ny


def normalize_origin_coords(
    x: float,
    y: float,
    *,
    coord_scale: float = COORD_SCALE,
) -> tuple[float, float]:
    """Map origin-centered ping/combat-log coordinates to clipped [-1, 1]^2."""
    nx = max(-1.0, min(1.0, x / coord_scale))
    ny = max(-1.0, min(1.0, y / coord_scale))
    return nx, ny


def normalize_entity_coords_v2(x: float, y: float) -> tuple[float, float]:
    """Map Source-2 entity coordinates using Schema v2 scale (COORD_SCALE_V2=9600)."""
    return normalize_entity_coords(x, y, coord_scale=COORD_SCALE_V2)


def normalize_origin_coords_v2(x: float, y: float) -> tuple[float, float]:
    """Map origin-centered coordinates using Schema v2 scale (COORD_SCALE_V2=9600)."""
    return normalize_origin_coords(x, y, coord_scale=COORD_SCALE_V2)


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

    Supports both Schema v1 (64/12/24) and Schema v2 (80/16/32) seamlessly.
    This operator is an exact involution: T_swap(T_swap(X)) == X.
    """
    schema_ver = infer_schema_version(
        int(hero_x.shape[-1]), int(map_x.shape[-1]), int(global_x.shape[-1])
    )
    hero_flip = (
        HERO_SIGN_FLIP_INDICES_V2 if schema_ver == SCHEMA_VERSION_V2 else HERO_SIGN_FLIP_INDICES
    )
    map_flip = (
        MAP_SIGN_FLIP_INDICES_V2 if schema_ver == SCHEMA_VERSION_V2 else MAP_SIGN_FLIP_INDICES
    )
    glob_flip = (
        GLOBAL_SIGN_FLIP_INDICES_V2 if schema_ver == SCHEMA_VERSION_V2 else GLOBAL_SIGN_FLIP_INDICES
    )
    glob_pairs = GLOBAL_SWAP_PAIRS_V2 if schema_ver == SCHEMA_VERSION_V2 else GLOBAL_SWAP_PAIRS

    swap_order = np.array([5, 6, 7, 8, 9, 0, 1, 2, 3, 4], dtype=np.int64)

    out_hero = hero_x[:, swap_order, :].copy()
    out_hero[:, :, list(hero_flip)] = (out_hero[:, :, list(hero_flip)] * -1.0) + 0.0

    out_map = map_x.copy()
    out_map[:, :, list(map_flip)] = (out_map[:, :, list(map_flip)] * -1.0) + 0.0
    # Under T_180, top<->bot lanes swap: exchange wave_top (7/11) <-> wave_bot (9/11)
    # using same-binade delta so T_swap(T_swap(X)) == X is bit-for-bit exact in fp16/fp32/fp64.
    tid_col = MAP_INDEX["type_id_norm"]
    is_wave = out_map[:, :, MAP_INDEX["is_wave"]] > 0.5
    if np.any(is_wave):
        dtype = out_map.dtype.type
        denom = float(len(MAP_TOKEN_TYPES) - 1)
        top_val = dtype(float(MAP_TYPE_INDEX["wave_top"]) / denom)
        bot_val = dtype(float(MAP_TYPE_INDEX["wave_bot"]) / denom)
        delta_wave = bot_val - top_val
        tid = out_map[:, :, tid_col]
        is_top = is_wave & (np.abs(tid - top_val) < 1e-3)
        is_bot = is_wave & (np.abs(tid - bot_val) < 1e-3)
        out_map[:, :, tid_col] = np.where(
            is_top, tid + delta_wave, np.where(is_bot, tid - delta_wave, tid)
        )

    out_edges = edges_cl[:, swap_order, :, :][:, :, swap_order, :].copy()

    out_global = global_x.copy()
    out_global[:, list(glob_flip)] = (out_global[:, list(glob_flip)] * -1.0) + 0.0
    for idx_r, idx_d in glob_pairs:
        tmp = out_global[:, idx_r].copy()
        out_global[:, idx_r] = out_global[:, idx_d]
        out_global[:, idx_d] = tmp

    return out_hero, out_map, out_edges, out_global


def apply_event_tag_mask_window[FloatT: np.floating](
    hero_x: NDArray[FloatT],
    map_x: NDArray[FloatT],
    map_mask: NDArray[np.bool_] | NDArray[np.integer],
    edges_cl: NDArray[FloatT],
    global_x: NDArray[FloatT],
) -> tuple[
    NDArray[FloatT],
    NDArray[FloatT],
    NDArray[np.bool_],
    NDArray[FloatT],
    NDArray[FloatT],
]:
    """Zero out all explicit event-tag channels and strip Roshan/building map tokens.

    Eliminates every Benchmark 1 Event-Tag-Masked circularity leak across both Schema v1
    (64/12/24) and Schema v2 (80/16/32):
      - Masked hero channels (aegis, smokes, cumulative/1s building dmg, item uses, Roshan dmg).
      - Masked global channels (Roshan/aegis state, glyph/smoke flags, tower/rax counts).
      - Roshan & building map tokens removed from both ``map_mask`` and ``map_x`` so token
        disappearance on Roshan/tower death cannot leak through entity presence indicators.
      - Combat-log ``heal_or_buff_i_to_j`` edges zeroed so smoke ally-buff edges cannot leak.

    Commutes cleanly with :func:`apply_t_swap_window` and keeps all masked entries at ``+0.0``.
    """
    schema_ver = infer_schema_version(
        int(hero_x.shape[-1]), int(map_x.shape[-1]), int(global_x.shape[-1])
    )
    hero_mask_cols = (
        HERO_EVENT_TAG_MASK_INDICES_V2
        if schema_ver == SCHEMA_VERSION_V2
        else B1_MASKED_HERO_INDICES
    )
    glob_mask_cols = (
        GLOBAL_EVENT_TAG_MASK_INDICES_V2
        if schema_ver == SCHEMA_VERSION_V2
        else B1_MASKED_GLOBAL_INDICES
    )

    out_hero = hero_x.copy()
    out_hero[:, :, list(hero_mask_cols)] = 0.0

    out_map = map_x.copy()
    out_map_mask = np.asarray(map_mask, dtype=np.bool_).copy()
    is_bldg = out_map[:, :, MAP_INDEX["is_building"]] > 0.5
    is_rosh = out_map[:, :, MAP_INDEX["is_roshan"]] > 0.5
    bldg_or_rosh = is_bldg | is_rosh
    out_map_mask[bldg_or_rosh] = False
    out_map[bldg_or_rosh, :] = 0.0

    out_edges = edges_cl.copy()
    out_edges[:, :, :, list(B1_MASKED_EDGE_CL_INDICES)] = 0.0

    out_global = global_x.copy()
    out_global[:, list(glob_mask_cols)] = 0.0

    return out_hero, out_map, out_map_mask, out_edges, out_global


def apply_event_tag_mask[FloatT: np.floating](
    hero_x: NDArray[FloatT],
    map_x: NDArray[FloatT],
    global_x: NDArray[FloatT],
) -> tuple[NDArray[FloatT], NDArray[FloatT], NDArray[FloatT]]:
    """Zero out explicit event-tag channels for Benchmark 1 Event-Tag-Masked mode.

    Prefer :func:`apply_event_tag_mask_window` whenever ``map_mask`` and ``edges_cl`` are
    available so Roshan/building presence and smoke-buff edge leaks are also closed.
    """
    n_t = int(hero_x.shape[0])
    n_map = int(map_x.shape[1])
    dummy_mask = np.ones((n_t, n_map), dtype=np.bool_)
    dummy_edges = np.zeros((n_t, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=hero_x.dtype)
    out_hero, out_map, _, _, out_global = apply_event_tag_mask_window(
        hero_x, map_x, dummy_mask, dummy_edges, global_x
    )
    return out_hero, out_map, out_global
