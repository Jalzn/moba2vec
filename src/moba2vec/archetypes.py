"""Frozen deterministic extractors for Benchmark 1 archetypes and Benchmark 4 targets (D5, D6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from moba2vec.schema import (
    COORD_SCALE,
    COORD_SCALE_V2,
    DEFAULT_STRIDE_S,
    DEFAULT_WINDOW_S,
    GLOBAL_DIM_V2,
    GLOBAL_INDEX,
    GLOBAL_INDEX_V2,
    HERO_DIM_V2,
    HERO_INDEX,
    MAP_INDEX,
    PREHORN_SECONDS,
)

ArchetypeName = Literal[
    "roshan_contest",
    "smoke_gank",
    "high_ground_siege",
    "early_laning_dive",
    "major_teamfight",
    "split_push_trade",
    "neutral",
]

ARCHETYPE_NAMES: tuple[ArchetypeName, ...] = (
    "roshan_contest",
    "smoke_gank",
    "high_ground_siege",
    "early_laning_dive",
    "major_teamfight",
    "split_push_trade",
    "neutral",
)
ARCHETYPE_TO_ID: dict[ArchetypeName, int] = {name: i for i, name in enumerate(ARCHETYPE_NAMES)}

B4A_CHECKPOINT_MINUTES: tuple[int, ...] = (5, 10, 15, 20, 25, 30, 35, 40)
B4B_HORIZON_S: int = 60
B4B_OBJECTIVE_NAMES: tuple[str, ...] = (
    "radiant_tower_gain",
    "dire_tower_gain",
    "radiant_rax_gain",
    "dire_rax_gain",
    "radiant_roshan",
    "dire_roshan",
    "radiant_multikill",
    "dire_multikill",
)
B4C_EARLY_K_SECONDS: tuple[int, ...] = (0, 3, 5)


@dataclass(frozen=True)
class ArchetypeWindow:
    """One labeled 30s tactical segment for Benchmark 1 retrieval."""

    match_id: int
    series_group_id: str
    start_frame: int
    window_s: int
    archetype: ArchetypeName
    archetype_id: int
    outcome_bucket: int  # -1 Dire favored, 0 even, +1 Radiant favored


@dataclass(frozen=True)
class B4AWinProbSample:
    """Causal sample for Benchmark 4a (In-Match Win Probability at fixed minute marks)."""

    match_id: int
    series_group_id: str
    query_frame: int
    minute_mark: int
    radiant_win: int


@dataclass(frozen=True)
class B4BVaepSample:
    """Causal sample for Benchmark 4b (Short-Horizon VAEP at Delta t = 60s)."""

    match_id: int
    series_group_id: str
    query_frame: int
    objective_labels: tuple[int, ...]  # length 8 matching B4B_OBJECTIVE_NAMES
    delta_nw_60s: float


@dataclass(frozen=True)
class B4CTeamfightSample:
    """Causal sample for Benchmark 4c (Early Teamfight Outcome at t_onset - 1 + k)."""

    match_id: int
    series_group_id: str
    fight_id: int
    query_frame: int
    k_seconds: int
    radiant_won_fight: int
    onset_frame: int = -1


def _classify_window_archetype(
    hero_w: NDArray[np.floating],
    map_w: NDArray[np.floating],
    mask_w: NDArray[np.unsignedinteger],
    glob_w: NDArray[np.floating],
    start_game_s: int,
) -> ArchetypeName:
    """Deterministically classify a 30s window into one of 6 archetypes or neutral."""
    # Hero-level signals inside the window
    # Rescale Schema v2 coordinates (COORD_SCALE_V2=9600) back to Schema v1 physical units
    # (COORD_SCALE=8192) so all B1 spatial thresholds (0.35, 0.30, 0.85) stay physically identical.
    coord_ratio = (COORD_SCALE_V2 / COORD_SCALE) if int(hero_w.shape[-1]) == HERO_DIM_V2 else 1.0

    dmg_dealt = hero_w[:, :, HERO_INDEX["cl_dmg_dealt_heroes"]]
    dmg_taken = hero_w[:, :, HERO_INDEX["cl_dmg_taken_heroes"]]
    bldg_dmg = hero_w[:, :, HERO_INDEX["cl_dmg_dealt_buildings"]]
    deaths = hero_w[:, :, HERO_INDEX["cl_deaths_1s"]]
    kills = hero_w[:, :, HERO_INDEX["cl_kills_1s"]]
    assists = hero_w[:, :, HERO_INDEX["cl_assists_1s"]]
    smoke_buff = hero_w[:, :, HERO_INDEX["buff_smoke"]]
    tp_jump = hero_w[:, :, HERO_INDEX["is_teleport_jump"]]
    dist_enemy_base = hero_w[:, :, HERO_INDEX["dist_enemy_base"]] * coord_ratio
    pos_x = hero_w[:, :, HERO_INDEX["pos_x"]] * coord_ratio
    pos_y = hero_w[:, :, HERO_INDEX["pos_y"]] * coord_ratio

    total_deaths = float(np.sum(deaths))
    hero_combat = (dmg_dealt + dmg_taken) > 0.0
    heroes_in_combat = int(np.sum(np.any(hero_combat, axis=0)))

    # 1. Roshan Contest
    rosh_hp = glob_w[:, GLOBAL_INDEX["roshan_hp_frac"]]
    rosh_alive = glob_w[:, GLOBAL_INDEX["roshan_alive"]]
    rosh_hp_drop = float(np.max(rosh_hp) - np.min(rosh_hp)) >= 0.20
    rosh_died = bool(np.any(rosh_alive[:-1] > 0.5) and np.any(rosh_alive[1:] < 0.5))
    if rosh_hp_drop or rosh_died:
        # Locate Roshan token if present; otherwise fall back to river corners (+/-0.70, -/+0.70)
        is_rosh_tok = (map_w[:, :, MAP_INDEX["is_roshan"]] > 0.5) & (mask_w > 0)
        if np.any(is_rosh_tok):
            rx = float(np.median(map_w[:, :, MAP_INDEX["pos_x"]][is_rosh_tok])) * coord_ratio
            ry = float(np.median(map_w[:, :, MAP_INDEX["pos_y"]][is_rosh_tok])) * coord_ratio
            dists = np.hypot(pos_x - rx, pos_y - ry)
        else:
            d1 = np.hypot(pos_x + 0.65, pos_y - 0.65)
            d2 = np.hypot(pos_x - 0.65, pos_y + 0.65)
            dists = np.minimum(d1, d2)
        near_r = int(np.sum(np.any(dists[:, :5] <= 0.35, axis=0)))
        near_d = int(np.sum(np.any(dists[:, 5:] <= 0.35, axis=0)))
        if (near_r >= 2 and near_d >= 2) or (near_r + near_d >= 5):
            return "roshan_contest"

    # 2. High-Ground Siege / Base Defense
    bldg_sec = int(np.sum(np.any(bldg_dmg > 0.0, axis=1)))
    if bldg_sec >= 3:
        in_enemy_base_r = int(np.sum(np.any(dist_enemy_base[:, :5] <= 0.30, axis=0)))
        in_enemy_base_d = int(np.sum(np.any(dist_enemy_base[:, 5:] <= 0.30, axis=0)))
        if in_enemy_base_r >= 3 or in_enemy_base_d >= 3:
            return "high_ground_siege"

    # 3. Major Teamfight
    if heroes_in_combat >= 6 and total_deaths >= 3.0:
        return "major_teamfight"

    # 4. Coordinated Smoke Gank
    smoke_r = np.sum(smoke_buff[:, :5] > 0.1, axis=1) >= 2
    smoke_d = np.sum(smoke_buff[:, 5:] > 0.1, axis=1) >= 2
    if (bool(np.any(smoke_r)) or bool(np.any(smoke_d))) and (
        total_deaths >= 1.0 or heroes_in_combat >= 3
    ):
        return "smoke_gank"

    # 5. Split-Push / Cross-Map Objective Trade
    if bldg_sec >= 2 and heroes_in_combat >= 4:
        combat_mask = hero_combat
        cx = float(np.mean(pos_x[combat_mask]))
        cy = float(np.mean(pos_y[combat_mask]))
        bldg_mask = bldg_dmg > 0.0
        b_dists = np.hypot(pos_x[bldg_mask] - cx, pos_y[bldg_mask] - cy)
        if b_dists.size > 0 and float(np.max(b_dists)) >= 0.85:
            return "split_push_trade"

    # 6. Early Laning Dive / Rotation Gank
    if 0 <= start_game_s <= 600 and total_deaths >= 1.0:
        total_particip = float(np.sum(kills) + np.sum(deaths) + np.sum(assists))
        if total_particip >= 3.0 or bool(np.any(tp_jump > 0.5)) or heroes_in_combat >= 3:
            return "early_laning_dive"

    return "neutral"


def extract_b1_archetypes(
    match_id: int,
    series_group_id: str,
    hero_x: NDArray[np.floating],
    map_x: NDArray[np.floating],
    map_mask: NDArray[np.unsignedinteger],
    global_x: NDArray[np.floating],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    stride_s: int = DEFAULT_STRIDE_S,
) -> list[ArchetypeWindow]:
    """Slide over a match's 1 Hz tensors and label 30s tactical segments for Benchmark 1."""
    num_frames = int(hero_x.shape[0])
    out: list[ArchetypeWindow] = []
    # Start after horn (PREHORN_SECONDS)
    for start_f in range(PREHORN_SECONDS, num_frames - window_s + 1, stride_s):
        end_f = start_f + window_s
        hw = hero_x[start_f:end_f].astype(np.float32, copy=False)
        mw = map_x[start_f:end_f].astype(np.float32, copy=False)
        mk = map_mask[start_f:end_f]
        gw = global_x[start_f:end_f].astype(np.float32, copy=False)

        start_game_s = start_f - PREHORN_SECONDS
        arch = _classify_window_archetype(hw, mw, mk, gw, start_game_s)

        # Graded relevance outcome bucket: net NW swing during window
        dnw = float(gw[-1, GLOBAL_INDEX["diff_net_worth"]] - gw[0, GLOBAL_INDEX["diff_net_worth"]])
        if dnw > 0.15:
            bucket = 1
        elif dnw < -0.15:
            bucket = -1
        else:
            bucket = 0

        out.append(
            ArchetypeWindow(
                match_id=match_id,
                series_group_id=series_group_id,
                start_frame=start_f,
                window_s=window_s,
                archetype=arch,
                archetype_id=ARCHETYPE_TO_ID[arch],
                outcome_bucket=bucket,
            )
        )
    return out


def sample_b1_gallery(
    windows: list[ArchetypeWindow],
    *,
    distractor_ratio: int = 5,
    seed: int = 0,
) -> list[ArchetypeWindow]:
    """Keep all positive tactical windows plus deterministic neutral distractors (5:1)."""
    positives = [w for w in windows if w.archetype != "neutral"]
    neutrals = [w for w in windows if w.archetype == "neutral"]
    target_neutrals = min(len(neutrals), len(positives) * distractor_ratio)
    if target_neutrals == 0:
        return positives
    rng = np.random.default_rng(seed)
    chosen_idx = sorted(rng.choice(len(neutrals), size=target_neutrals, replace=False).tolist())
    return positives + [neutrals[i] for i in chosen_idx]


def extract_b4a_winprob_samples(
    match_id: int,
    series_group_id: str,
    num_frames: int,
    radiant_win: bool,
    *,
    window_s: int = DEFAULT_WINDOW_S,
) -> list[B4AWinProbSample]:
    """Extract causal Benchmark 4a (Win Probability) query frames at fixed minute marks."""
    duration_s = num_frames - PREHORN_SECONDS - 1
    samples: list[B4AWinProbSample] = []
    for minute in B4A_CHECKPOINT_MINUTES:
        game_s = minute * 60
        q_frame = PREHORN_SECONDS + game_s
        if game_s <= duration_s - 5 and q_frame >= window_s - 1 and q_frame < num_frames:
            samples.append(
                B4AWinProbSample(
                    match_id=match_id,
                    series_group_id=series_group_id,
                    query_frame=q_frame,
                    minute_mark=minute,
                    radiant_win=1 if radiant_win else 0,
                )
            )
    return samples


def extract_b4b_vaep_samples(
    match_id: int,
    series_group_id: str,
    hero_x: NDArray[np.floating],
    global_x: NDArray[np.floating],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    step_s: int = 30,
    horizon_s: int = B4B_HORIZON_S,
) -> list[B4BVaepSample]:
    """Extract strictly causal Benchmark 4b (Short-Horizon VAEP, Delta t = 60s) samples."""
    num_frames = int(hero_x.shape[0])
    start_f = max(window_s - 1, PREHORN_SECONDS + 120)
    end_f = num_frames - horizon_s - 1
    if end_f <= start_f:
        return []

    is_v2 = int(global_x.shape[-1]) == GLOBAL_DIM_V2
    tw_diff = global_x[:, GLOBAL_INDEX["diff_towers_alive"]].astype(np.float32, copy=False)
    rx_diff = global_x[:, GLOBAL_INDEX["diff_barracks_alive"]].astype(np.float32, copy=False)
    rad_tw = (
        global_x[:, GLOBAL_INDEX_V2["rad_towers_alive_norm"]].astype(np.float32, copy=False)
        if is_v2
        else None
    )
    dir_tw = (
        global_x[:, GLOBAL_INDEX_V2["dir_towers_alive_norm"]].astype(np.float32, copy=False)
        if is_v2
        else None
    )
    rad_rx = (
        global_x[:, GLOBAL_INDEX_V2["rad_rax_alive_norm"]].astype(np.float32, copy=False)
        if is_v2
        else None
    )
    dir_rx = (
        global_x[:, GLOBAL_INDEX_V2["dir_rax_alive_norm"]].astype(np.float32, copy=False)
        if is_v2
        else None
    )
    rosh_alive = global_x[:, GLOBAL_INDEX["roshan_alive"]].astype(np.float32, copy=False)
    aegis_side = global_x[:, GLOBAL_INDEX["aegis_side"]].astype(np.float32, copy=False)
    nw_diff = global_x[:, GLOBAL_INDEX["diff_net_worth"]].astype(np.float32, copy=False)
    deaths_r = np.sum(hero_x[:, :5, HERO_INDEX["cl_deaths_1s"]].astype(np.float32), axis=1)
    deaths_d = np.sum(hero_x[:, 5:, HERO_INDEX["cl_deaths_1s"]].astype(np.float32), axis=1)

    samples: list[B4BVaepSample] = []
    for q_f in range(start_f, end_f, step_s):
        fut_f = q_f + horizon_s
        if rad_tw is not None and dir_tw is not None and rad_rx is not None and dir_rx is not None:
            # Schema v2: per-team structure loss prevents simultaneous trades canceling to (0, 0).
            r_tw = 1 if float(dir_tw[fut_f]) < float(dir_tw[q_f]) - 0.05 else 0
            d_tw_g = 1 if float(rad_tw[fut_f]) < float(rad_tw[q_f]) - 0.05 else 0
            r_rx = 1 if float(dir_rx[fut_f]) < float(dir_rx[q_f]) - 0.10 else 0
            d_rx_g = 1 if float(rad_rx[fut_f]) < float(rad_rx[q_f]) - 0.10 else 0
        else:
            # Schema v1 fallback: Radiant gains a tower when diff_towers_alive increases.
            d_tw = float(tw_diff[fut_f] - tw_diff[q_f])
            d_rx = float(rx_diff[fut_f] - rx_diff[q_f])
            r_tw = 1 if d_tw > 0.05 else 0
            d_tw_g = 1 if d_tw < -0.05 else 0
            r_rx = 1 if d_rx > 0.10 else 0
            d_rx_g = 1 if d_rx < -0.10 else 0

        # Roshan kill: strict alive->dead (1 -> 0) consecutive-frame transition in (q_f, fut_f].
        rosh_fell = bool(
            np.any((rosh_alive[q_f:fut_f] > 0.5) & (rosh_alive[q_f + 1 : fut_f + 1] < 0.5))
        )
        r_rosh = 1 if (rosh_fell and bool(np.any(aegis_side[q_f + 1 : fut_f + 1] < -0.5))) else 0
        d_rosh = 1 if (rosh_fell and bool(np.any(aegis_side[q_f + 1 : fut_f + 1] > 0.5))) else 0

        # Multi-kill (>= 2 enemy deaths in horizon)
        r_mk = 1 if float(np.sum(deaths_d[q_f + 1 : fut_f + 1])) >= 2.0 else 0
        d_mk = 1 if float(np.sum(deaths_r[q_f + 1 : fut_f + 1])) >= 2.0 else 0

        delta_nw = float(nw_diff[fut_f] - nw_diff[q_f])
        samples.append(
            B4BVaepSample(
                match_id=match_id,
                series_group_id=series_group_id,
                query_frame=q_f,
                objective_labels=(r_tw, d_tw_g, r_rx, d_rx_g, r_rosh, d_rosh, r_mk, d_mk),
                delta_nw_60s=delta_nw,
            )
        )
    return samples


def extract_b4c_teamfight_samples(
    match_id: int,
    series_group_id: str,
    hero_x: NDArray[np.floating],
    global_x: NDArray[np.floating],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    fight_span_s: int = 25,
    min_gap_s: int = 30,
) -> list[B4CTeamfightSample]:
    """Detect true teamfight onsets and build strictly causal samples at (f_onset - 1) + k.

    Anchoring ``f_onset`` to the first active combat frame (with quiet pre-onset context and
    sustained immediate engagement) ensures:
      - Fight outcomes are labeled over ``[f_onset, f_onset + fight_span_s)``.
      - ``k = 0s`` ends at ``query_frame = f_onset - 1`` (strictly pre-damage, zero overlap).
      - ``k = 3s`` and ``k = 5s`` end at ``f_onset + 2`` and ``f_onset + 4`` (exact 3s / 5s).
    """
    num_frames = int(hero_x.shape[0])
    dmg_dealt = hero_x[:, :, HERO_INDEX["cl_dmg_dealt_heroes"]].astype(np.float32, copy=False)
    dmg_taken = hero_x[:, :, HERO_INDEX["cl_dmg_taken_heroes"]].astype(np.float32, copy=False)
    dmg_pair = dmg_dealt + dmg_taken
    dmg = dmg_pair > 0.0
    hero_dmg_total = np.sum(dmg_pair, axis=1)
    deaths_r = np.sum(hero_x[:, :5, HERO_INDEX["cl_deaths_1s"]].astype(np.float32), axis=1)
    deaths_d = np.sum(hero_x[:, 5:, HERO_INDEX["cl_deaths_1s"]].astype(np.float32), axis=1)
    deaths_total = deaths_r + deaths_d
    combat_active = (hero_dmg_total > 0.0) | (deaths_total > 0.0)
    nw_diff = global_x[:, GLOBAL_INDEX["diff_net_worth"]].astype(np.float32, copy=False)

    samples: list[B4CTeamfightSample] = []
    fight_id = 0
    # Require f_onset >= window_s so k=0s query_frame = f_onset - 1 >= window_s - 1.
    min_start_frame = max(window_s, PREHORN_SECONDS + 30)
    f = min_start_frame
    limit = num_frames - max(fight_span_s, max(B4C_EARLY_K_SECONDS))

    while f < limit:
        # True fight onset: active combat at f, strictly quiet pre-onset [f-3, f), and sustained
        # multi-hero engagement in [f, f+5) so a 1v1 lane poke 15-20s earlier cannot trigger.
        if not bool(combat_active[f]):
            f += 1
            continue
        if int(np.sum(combat_active[max(0, f - 3) : f])) > 0:
            f += 1
            continue
        early_end = min(num_frames, f + 5)
        early_heroes = int(np.sum(np.any(dmg[f:early_end], axis=0)))
        if not (
            (early_heroes >= 3 and int(np.sum(combat_active[f:early_end])) >= 2)
            or float(np.sum(deaths_total[f:early_end])) >= 1.0
        ):
            f += 1
            continue

        span_end = f + fight_span_s
        heroes_involved = int(np.sum(np.any(dmg[f:span_end], axis=0)))
        kills_r = float(np.sum(deaths_d[f:span_end]))
        kills_d = float(np.sum(deaths_r[f:span_end]))
        if heroes_involved >= 5 and (kills_r + kills_d) >= 2.0:
            # Winner determined by kill differential (tie-broken by NW swing over [f, span_end)).
            dnw = float(nw_diff[span_end - 1] - nw_diff[f - 1])
            r_won = 1 if (kills_r > kills_d or (kills_r == kills_d and dnw >= 0.0)) else 0
            for k in B4C_EARLY_K_SECONDS:
                q_f = (f - 1) + k
                if q_f >= window_s - 1 and q_f < num_frames:
                    samples.append(
                        B4CTeamfightSample(
                            match_id=match_id,
                            series_group_id=series_group_id,
                            fight_id=fight_id,
                            query_frame=q_f,
                            k_seconds=k,
                            radiant_won_fight=r_won,
                            onset_frame=f,
                        )
                    )
            fight_id += 1
            f += min_gap_s
        else:
            f += 1
    return samples
