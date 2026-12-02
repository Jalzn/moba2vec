"""Stage 1A tabular baselines: Confounders, 1 Hz vs 1/60 Hz aggregators, PCA, and LightGBM."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Literal

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from moba2vec.archetypes import B4B_OBJECTIVE_NAMES
from moba2vec.dataset import ShardedMatchStore, WindowArrays, apply_ablation_and_masks
from moba2vec.metrics import binary_prob_metrics, cluster_bootstrap_ci
from moba2vec.probes import series_subsample_mask
from moba2vec.schema import (
    DEFAULT_WINDOW_S,
    GLOBAL_INDEX,
    HERO_DIM_V2,
    HERO_INDEX,
    HERO_INDEX_V2,
    MAP_INDEX,
    MAP_TOKEN_TYPES,
    MAP_TYPE_INDEX,
    MAX_MAP_TOKENS,
    MAX_MAP_TOKENS_V2,
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    apply_t_swap_window,
    get_schema_dims,
)

ConfounderKind = Literal["draft_only", "economy_only", "duration_score"]
LGBM_LEAVES_GRID: tuple[int, ...] = (15, 31)
LGBM_RICH_LEAVES_GRID: tuple[int, ...] = (15, 31, 63, 127)
LGBM_LR_GRID: tuple[float, ...] = (0.05, 0.1)
LGBM_REG_LAMBDA_GRID: tuple[float, ...] = (1.0, 10.0)
LGBM_RICH_REG_LAMBDA_GRID: tuple[float, ...] = (1.0, 5.0, 10.0, 25.0)
LGBM_MIN_CHILD_GRID: tuple[int, ...] = (50, 100)

_RICH_HERO_KEY_NAMES_V1: tuple[str, ...] = (
    "hp_frac",
    "mana_frac",
    "dist_enemy_base",
    "cl_dmg_dealt_heroes",
    "cl_dmg_taken_heroes",
    "cc_stun",
    "is_alive",
    "asinh_net_worth",
    "buyback_ready",
    "is_teleport_jump",
)
_RICH_HERO_KEY_NAMES_V2: tuple[str, ...] = _RICH_HERO_KEY_NAMES_V1 + (
    "buyback_affordable",
    "mod_teleporting",
)
_RICH_HERO_KEY_IDX_V1: tuple[int, ...] = tuple(HERO_INDEX[n] for n in _RICH_HERO_KEY_NAMES_V1)
_RICH_HERO_KEY_IDX_V2: tuple[int, ...] = tuple(HERO_INDEX_V2[n] for n in _RICH_HERO_KEY_NAMES_V2)

_WAVE_TOP_ID: int = MAP_TYPE_INDEX["wave_top"]
_WAVE_MID_ID: int = MAP_TYPE_INDEX["wave_mid"]
_WAVE_BOT_ID: int = MAP_TYPE_INDEX["wave_bot"]
_NUM_MAP_TYPES: int = len(MAP_TOKEN_TYPES)


def b4b_objective_t_swap_indices() -> tuple[int, ...]:
    """Return dynamic column permutation swapping Radiant<->Dire objectives under T_swap."""
    name_to_idx = {name: i for i, name in enumerate(B4B_OBJECTIVE_NAMES)}
    perm: list[int] = []
    for name in B4B_OBJECTIVE_NAMES:
        if name.startswith("radiant_"):
            partner = "dire_" + name.removeprefix("radiant_")
        elif name.startswith("dire_"):
            partner = "radiant_" + name.removeprefix("dire_")
        else:
            raise ValueError(f"Unrecognized B4b objective side prefix in {name!r}")
        if partner not in name_to_idx:
            raise ValueError(f"Missing T_swap partner {partner!r} for B4b objective {name!r}")
        perm.append(name_to_idx[partner])
    return tuple(perm)


def _fit_lgbm_with_early_stopping(
    estimator: lgb.LGBMClassifier | lgb.LGBMRegressor,
    x_tr: NDArray[np.float32],
    y_tr: NDArray[np.int64] | NDArray[np.float32],
    x_va: NDArray[np.float32],
    y_va: NDArray[np.int64] | NDArray[np.float32],
    *,
    stopping_rounds: int = 25,
) -> None:
    """Fit LightGBM with early stopping across LightGBM 4.5–4.7+ without deprecation warnings."""
    cb: list[Callable[..., object]] = [
        lgb.early_stopping(stopping_rounds=stopping_rounds, verbose=False)
    ]
    if "eval_X" in inspect.signature(estimator.fit).parameters:
        estimator.fit(x_tr, y_tr, eval_X=x_va, eval_y=y_va, callbacks=cb)
    else:
        estimator.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], callbacks=cb)


def extract_window_tabular_features(win: WindowArrays) -> NDArray[np.float32]:
    """Aggregate a (W, ...) window into a fixed rich tabular vector (267d v1 / 339d v2)."""
    h = win.hero_x  # (W, 10, 64 or 80)
    g = win.global_x  # (W, 24 or 32)
    mk = win.map_mask  # (W, 48 or 80)

    # Global mean, final state, and delta (final - start): 3 * global_dim
    g_mean = g.mean(axis=0)
    g_end = g[-1]
    g_delta = g[-1] - g[0]

    # Per-team hero averages over time: Radiant, Dire, Diff (R - D): 3 * hero_dim
    h_time_mean = h.mean(axis=0)
    rad_mean = h_time_mean[:5].mean(axis=0)
    dir_mean = h_time_mean[5:].mean(axis=0)
    team_diff = rad_mean - dir_mean

    # Spatial dispersion (team spread in xy) + normalized active map token count
    rad_xy = h[:, :5, [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]]
    dir_xy = h[:, 5:, [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]]
    rad_spread = float(np.mean(np.std(rad_xy, axis=1)))
    dir_spread = float(np.mean(np.std(dir_xy, axis=1)))
    active_map_mean = float(np.mean(mk.sum(axis=1)))
    map_denom = float(MAX_MAP_TOKENS_V2 if int(h.shape[-1]) == HERO_DIM_V2 else MAX_MAP_TOKENS)
    extra = np.array([rad_spread, dir_spread, active_map_mean / map_denom], dtype=np.float32)

    return np.concatenate([g_mean, g_end, g_delta, rad_mean, dir_mean, team_diff, extra]).astype(
        np.float32
    )


def _extract_typed_map_14d_per_frame(
    map_x: NDArray[np.float32],
    map_mask: NDArray[np.bool_],
) -> NDArray[np.float32]:
    """Compute exact 14d typed map summaries per frame matching build_v4_state_recon_target.

    Strictly respects ``map_mask`` so Event-Tag-Masked windows produce exact 0.0 sensitivity
    to stripped Roshan and building tokens.
    """
    mx = np.asarray(map_x, dtype=np.float32)  # (W, K, M)
    mk = np.asarray(map_mask, dtype=np.bool_)  # (W, K)

    hp = mx[:, :, MAP_INDEX["hp_or_density"]]
    side = mx[:, :, MAP_INDEX["side"]]
    is_bldg = mk & (mx[:, :, MAP_INDEX["is_building"]] > 0.5)
    is_rosh = mk & (mx[:, :, MAP_INDEX["is_roshan"]] > 0.5)
    is_ward = mk & (mx[:, :, MAP_INDEX["is_ward"]] > 0.5)
    is_wave = mk & (mx[:, :, MAP_INDEX["is_wave"]] > 0.5)
    raw_tid = np.rint(mx[:, :, MAP_INDEX["type_id_norm"]] * float(_NUM_MAP_TYPES - 1)).astype(
        np.int64
    )

    def _masked_mean_min_cnt(
        mask_t: NDArray[np.bool_], vals: NDArray[np.float32], scale: float
    ) -> NDArray[np.float32]:
        mf = mask_t.astype(np.float32)
        cnt = mf.sum(axis=-1, keepdims=True)
        has = cnt > 0.5
        mean_v = (vals * mf).sum(axis=-1, keepdims=True) / np.maximum(cnt, np.float32(1.0))
        min_v = np.where(mask_t, vals, np.float32(1e4)).min(axis=-1, keepdims=True)
        min_v = np.where(has, min_v, np.float32(0.0))
        return np.concatenate([mean_v, min_v, cnt / np.float32(scale)], axis=-1)

    rad_bldg = _masked_mean_min_cnt(is_bldg & (side < -0.5), hp, 18.0)
    dir_bldg = _masked_mean_min_cnt(is_bldg & (side > 0.5), hp, 18.0)

    rosh_f = is_rosh.astype(np.float32)
    rosh_cnt = rosh_f.sum(axis=-1, keepdims=True)
    rosh_hp = (hp * rosh_f).sum(axis=-1, keepdims=True) / np.maximum(rosh_cnt, np.float32(1.0))
    rosh_alive = (rosh_cnt > 0.5).astype(np.float32)

    wbal = mx[:, :, MAP_INDEX["wave_balance_signed"]]
    lane_wbal: list[NDArray[np.float32]] = []
    for tid_lane in (_WAVE_TOP_ID, _WAVE_MID_ID, _WAVE_BOT_ID):
        lm = (is_wave & (raw_tid == tid_lane)).astype(np.float32)
        lcnt = lm.sum(axis=-1, keepdims=True)
        lmean = (wbal * lm).sum(axis=-1, keepdims=True) / np.maximum(lcnt, np.float32(1.0))
        lane_wbal.append(lmean)

    rad_wards = (is_ward & (side < -0.5)).astype(np.float32).sum(
        axis=-1, keepdims=True
    ) / np.float32(10.0)
    dir_wards = (is_ward & (side > 0.5)).astype(np.float32).sum(
        axis=-1, keepdims=True
    ) / np.float32(10.0)
    map_frac = mk.astype(np.float32).mean(axis=-1, keepdims=True)

    return np.concatenate(
        [rad_bldg, dir_bldg, rosh_hp, rosh_alive, *lane_wbal, rad_wards, dir_wards, map_frac],
        axis=-1,
    ).astype(np.float32, copy=False)


def extract_window_tabular_features_rich(win: WindowArrays) -> NDArray[np.float32]:
    """Aggregate a (W, ...) window into a fair rich tabular vector (728d v1 / 896d v2).

    Includes global mean/end/delta, per-team hero mean/last/delta + key-channel [min, max]
    order stats at last & mean, exact 14d typed map summaries at last & mean (respecting
    ``win.map_mask``), per-team combat-log edge sum/max at last & mean (32d), and spatial
    dispersion at last & mean (4d).
    """
    h = np.asarray(win.hero_x, dtype=np.float32)  # (W, 10, 64 or 80)
    g = np.asarray(win.global_x, dtype=np.float32)  # (W, 24 or 32)
    mk = np.asarray(win.map_mask, dtype=np.bool_)  # (W, 48 or 80)
    e = np.asarray(win.edges_cl, dtype=np.float32)  # (W, 10, 10, 4)

    # 1. Global summaries: 3 * G
    g_mean = g.mean(axis=0)
    g_end = g[-1]
    g_delta = g[-1] - g[0]

    # 2. Hero mean, last (t = W - 1), and delta (t = W - 1 minus t = 0): 8 * H
    h_time_mean = h.mean(axis=0)  # (10, H)
    rad_mean = h_time_mean[:5].mean(axis=0)
    dir_mean = h_time_mean[5:].mean(axis=0)
    diff_mean = rad_mean - dir_mean

    rad_last = h[-1, :5].mean(axis=0)
    dir_last = h[-1, 5:].mean(axis=0)
    diff_last = rad_last - dir_last

    rad_delta = rad_last - h[0, :5].mean(axis=0)
    dir_delta = dir_last - h[0, 5:].mean(axis=0)

    # 3. Per-team [min, max] order statistics over key hero channels at last & mean: 8 * K_key
    is_v2 = int(h.shape[-1]) == HERO_DIM_V2
    key_idx = list(_RICH_HERO_KEY_IDX_V2 if is_v2 else _RICH_HERO_KEY_IDX_V1)
    rad_k = h[:, :5, key_idx]  # (W, 5, K_key)
    dir_k = h[:, 5:, key_idx]  # (W, 5, K_key)
    key_order_stats = np.concatenate(
        [
            rad_k[-1].min(axis=0),
            rad_k[-1].max(axis=0),
            dir_k[-1].min(axis=0),
            dir_k[-1].max(axis=0),
            rad_k.min(axis=1).mean(axis=0),
            rad_k.max(axis=1).mean(axis=0),
            dir_k.min(axis=1).mean(axis=0),
            dir_k.max(axis=1).mean(axis=0),
        ],
        axis=0,
    )

    # 4. Typed map summaries (14d * 2 = 28d) at last & mean
    map_14 = _extract_typed_map_14d_per_frame(win.map_x, mk)  # (W, 14)
    map_last = map_14[-1]
    map_mean = map_14.mean(axis=0)

    # 5. Combat-log edge summaries per team (sum & max over 4 channels at last & mean = 32d)
    e_rad = e[:, :5, :, :]  # (W, 5, 10, 4)
    e_dir = e[:, 5:, :, :]  # (W, 5, 10, 4)
    rad_e_sum = e_rad.sum(axis=(1, 2))  # (W, 4)
    rad_e_max = e_rad.max(axis=(1, 2))  # (W, 4)
    dir_e_sum = e_dir.sum(axis=(1, 2))  # (W, 4)
    dir_e_max = e_dir.max(axis=(1, 2))  # (W, 4)
    edge_summary = np.concatenate(
        [
            rad_e_sum[-1],
            rad_e_max[-1],
            dir_e_sum[-1],
            dir_e_max[-1],
            rad_e_sum.mean(axis=0),
            rad_e_max.mean(axis=0),
            dir_e_sum.mean(axis=0),
            dir_e_max.mean(axis=0),
        ],
        axis=0,
    )

    # 6. Spatial dispersion (rad_spread, dir_spread at last & mean = 4d)
    pos_cols = [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]
    rad_spread_t = np.std(h[:, :5, pos_cols], axis=1).mean(axis=-1)  # (W,)
    dir_spread_t = np.std(h[:, 5:, pos_cols], axis=1).mean(axis=-1)  # (W,)
    spread = np.array(
        [
            float(rad_spread_t[-1]),
            float(dir_spread_t[-1]),
            float(rad_spread_t.mean()),
            float(dir_spread_t.mean()),
        ],
        dtype=np.float32,
    )

    return np.concatenate(
        [
            g_mean,
            g_end,
            g_delta,
            rad_mean,
            dir_mean,
            diff_mean,
            rad_last,
            dir_last,
            diff_last,
            rad_delta,
            dir_delta,
            key_order_stats,
            map_last,
            map_mean,
            edge_summary,
            spread,
        ]
    ).astype(np.float32, copy=False)


def extract_window_tabular_matrix(
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    event_tag_masked: bool = False,
    rich_features: bool = False,
    apply_t_swap: bool = False,
) -> NDArray[np.float32]:
    """Extract a 2D tabular feature matrix (N, D) from window items with optional T_swap/mask."""
    extractor = (
        extract_window_tabular_features_rich if rich_features else extract_window_tabular_features
    )
    if not items:
        dim = (
            tabular_rich_feature_dim(store.schema_version)
            if rich_features
            else tabular_feature_dim(store.schema_version)
        )
        return np.zeros((0, dim), dtype=np.float32)

    rows: list[NDArray[np.float32]] = []
    for mid, sf in items:
        win = store.read_window(mid, sf, window_s)
        # Apply T_swap BEFORE Event-Tag-Masking so masked entries remain strictly +0.0.
        if apply_t_swap:
            h_s, m_s, e_s, g_s = apply_t_swap_window(
                win.hero_x, win.map_x, win.edges_cl, win.global_x
            )
            win = WindowArrays(
                hero_x=h_s.astype(np.float32, copy=False),
                map_x=m_s.astype(np.float32, copy=False),
                map_mask=win.map_mask.copy(),
                edges_cl=e_s.astype(np.float32, copy=False),
                global_x=g_s.astype(np.float32, copy=False),
            )
        if event_tag_masked:
            win = apply_ablation_and_masks(win, event_tag_masked=True)
        rows.append(extractor(win))
    return np.stack(rows, axis=0)


def extract_confounder_features(
    win: WindowArrays,
    hero_ids: Sequence[int],
    kind: ConfounderKind,
    *,
    hero_vocab_size: int = 200,
) -> NDArray[np.float32]:
    """Build confounder-only feature vector (Draft-Only, Economy-Only, or Duration+Score)."""
    if kind == "draft_only":
        vec = np.zeros(2 * hero_vocab_size, dtype=np.float32)
        for pid, hid in enumerate(hero_ids[:10]):
            if 0 <= hid < hero_vocab_size:
                offset = 0 if pid < 5 else hero_vocab_size
                vec[offset + hid] = 1.0
        return vec

    g = win.global_x
    mid_t = g.shape[0] // 2
    if kind == "economy_only":
        nw_col = GLOBAL_INDEX["diff_net_worth"]
        xp_col = GLOBAL_INDEX["diff_total_xp"]
        h_nw = win.hero_x[:, :, HERO_INDEX["nw_team_share"]].mean(axis=0)  # (10,)
        vals = np.array(
            [
                float(g[0, nw_col]),
                float(g[mid_t, nw_col]),
                float(g[-1, nw_col]),
                float(g[-1, nw_col] - g[0, nw_col]),
                float(g[0, xp_col]),
                float(g[-1, xp_col]),
                float(g[-1, xp_col] - g[0, xp_col]),
            ],
            dtype=np.float32,
        )
        return np.concatenate([vals, h_nw.astype(np.float32)])

    # duration_score
    return np.array(
        [
            float(g[-1, GLOBAL_INDEX["log_game_time"]]),
            float(g[-1, GLOBAL_INDEX["diff_kills"]]),
            float(g[-1, GLOBAL_INDEX["diff_towers_alive"]]),
            float(g[-1, GLOBAL_INDEX["diff_net_worth"]]),
        ],
        dtype=np.float32,
    )


def fit_pca_retrieval_embeddings(
    x_train: NDArray[np.floating],
    x_eval: NDArray[np.floating],
    *,
    n_components: int = 64,
    seed: int = 0,
    x_train_swap: NDArray[np.floating] | None = None,
    x_eval_swap: NDArray[np.floating] | None = None,
    symmetrize_t_swap: bool = False,
) -> NDArray[np.float32]:
    """Fit StandardScaler + PCA on train features and return L2-normalized eval embeddings.

    When ``symmetrize_t_swap=True``, applies exact Z_2 symmetrization by concatenating
    ``[0.5 * (f(X) + f(T_swap(X))), 0.5 * |f(X) - f(T_swap(X))|]`` and dropping zero-variance
    columns (``var < 1e-12`` on train fit) before StandardScaler + PCA so both even and
    ``|diff|`` magnitude tactical features are preserved cleanly.
    """
    tr_raw = np.asarray(x_train, dtype=np.float64)
    ev_raw = np.asarray(x_eval, dtype=np.float64)
    if symmetrize_t_swap:
        if x_train_swap is None or x_eval_swap is None:
            raise ValueError("symmetrize_t_swap=True requires x_train_swap and x_eval_swap")
        tr_sw = np.asarray(x_train_swap, dtype=np.float64)
        ev_sw = np.asarray(x_eval_swap, dtype=np.float64)
        tr_raw = np.concatenate([0.5 * (tr_raw + tr_sw), 0.5 * np.abs(tr_raw - tr_sw)], axis=1)
        ev_raw = np.concatenate([0.5 * (ev_raw + ev_sw), 0.5 * np.abs(ev_raw - ev_sw)], axis=1)
        keep_cols = np.var(tr_raw, axis=0) >= 1e-12
        if bool(np.any(keep_cols)):
            tr_raw = tr_raw[:, keep_cols]
            ev_raw = ev_raw[:, keep_cols]

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(tr_raw)
    x_ev = scaler.transform(ev_raw)
    k = max(1, min(n_components, x_tr.shape[0], x_tr.shape[1]))
    pca = PCA(n_components=k, random_state=seed)
    pca.fit(x_tr)
    z = np.asarray(pca.transform(x_ev), dtype=np.float32)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    return (z / np.maximum(norms, np.float32(1e-8))).astype(np.float32, copy=False)


def fit_eval_lgbm_binary(
    x_train: NDArray[np.floating],
    y_train: NDArray[np.int64],
    train_series: Sequence[str],
    x_val: NDArray[np.floating],
    y_val: NDArray[np.int64],
    x_eval: NDArray[np.floating],
    y_eval: NDArray[np.int64],
    eval_series: Sequence[str],
    *,
    label_fraction: float = 1.0,
    seed: int = 0,
    n_estimators: int = 150,
    n_jobs: int = 1,
    bootstrap_resamples: int = 2000,
    regularized: bool = False,
    rich_features: bool = False,
    augment_t_swap: bool = False,
    x_train_swap: NDArray[np.floating] | None = None,
    y_train_swap: NDArray[np.int64] | None = None,
    leaves_grid: Sequence[int] | None = None,
    reg_lambda_grid: Sequence[float] | None = None,
    val_series: Sequence[str] | None = None,
    out_preds: dict[str, NDArray[np.float64]] | None = None,
) -> dict[str, object]:
    """Tune LightGBM binary classifier on val and evaluate with series-level bootstrap CI."""
    mask = series_subsample_mask(train_series, label_fraction, seed)
    x_tr = np.asarray(x_train, dtype=np.float32)[mask]
    y_tr = np.asarray(y_train, dtype=np.int64)[mask]

    if augment_t_swap:
        if x_train_swap is None:
            raise ValueError("augment_t_swap=True requires x_train_swap")
        x_tr_sw = np.asarray(x_train_swap, dtype=np.float32)[mask]
        y_tr_sw = (
            np.asarray(y_train_swap, dtype=np.int64)[mask]
            if y_train_swap is not None
            else (1 - y_tr)
        )
        x_tr = np.concatenate([x_tr, x_tr_sw], axis=0)
        y_tr = np.concatenate([y_tr, y_tr_sw], axis=0)

    if np.unique(y_tr).size < 2:
        return {"skipped_single_class": True, "label_fraction": label_fraction}

    if val_series is not None and label_fraction < 0.999:
        va_min = 2 if len(set(val_series)) >= 2 else 1
        va_mask = series_subsample_mask(val_series, label_fraction, seed + 1009, min_series=va_min)
        x_va = np.asarray(x_val, dtype=np.float32)[va_mask]
        y_va_eff = np.asarray(y_val, dtype=np.int64)[va_mask]
    else:
        x_va = np.asarray(x_val, dtype=np.float32)
        y_va_eff = np.asarray(y_val, dtype=np.int64)
    x_ev = np.asarray(x_eval, dtype=np.float32)

    single_class_tune = bool(np.unique(y_va_eff).size < 2)
    eff_n_estimators = min(int(n_estimators), 50) if single_class_tune else int(n_estimators)

    use_reg = bool(regularized or rich_features)
    eff_leaves: tuple[int, ...] = (
        tuple(int(lv) for lv in leaves_grid)
        if leaves_grid is not None
        else (LGBM_RICH_LEAVES_GRID if rich_features else LGBM_LEAVES_GRID)
    )
    if reg_lambda_grid is not None:
        reg_grid: tuple[float, ...] = tuple(float(r) for r in reg_lambda_grid)
    elif rich_features:
        reg_grid = LGBM_RICH_REG_LAMBDA_GRID
    elif use_reg:
        reg_grid = LGBM_REG_LAMBDA_GRID
    else:
        reg_grid = (0.0,)
    mcs_grid: tuple[int, ...] = LGBM_MIN_CHILD_GRID if use_reg else (20,)

    best_nll = float("inf")
    best_cfg: tuple[int, float, float, int] = (eff_leaves[0], LGBM_LR_GRID[0], reg_grid[0], 20)
    best_model: lgb.LGBMClassifier | None = None

    for leaves in eff_leaves:
        for lr in LGBM_LR_GRID:
            for reg_lam in reg_grid:
                for mcs_raw in mcs_grid:
                    mcs = max(5, min(mcs_raw, max(5, x_tr.shape[0] // 4)))
                    clf = lgb.LGBMClassifier(
                        n_estimators=eff_n_estimators,
                        num_leaves=leaves,
                        learning_rate=lr,
                        subsample=0.8,
                        subsample_freq=1 if use_reg else 0,
                        colsample_bytree=0.8,
                        reg_lambda=reg_lam,
                        min_child_samples=mcs,
                        random_state=seed,
                        n_jobs=n_jobs,
                        deterministic=True,
                        force_col_wise=n_jobs > 1,
                        verbosity=-1,
                    )
                    if use_reg and not single_class_tune:
                        _fit_lgbm_with_early_stopping(clf, x_tr, y_tr, x_va, y_va_eff)
                    else:
                        clf.fit(x_tr, y_tr)
                    va_prob = np.asarray(clf.predict_proba(x_va), dtype=np.float64)[:, 1]
                    va_nll = binary_prob_metrics(y_va_eff, va_prob)["log_loss"]
                    if va_nll < best_nll:
                        best_nll = va_nll
                        best_cfg = (leaves, lr, reg_lam, mcs)
                        best_model = clf

    assert best_model is not None
    ev_prob = np.asarray(best_model.predict_proba(x_ev), dtype=np.float64)[:, 1]
    if out_preds is not None:
        out_preds["eval_probs"] = ev_prob
    metrics = binary_prob_metrics(y_eval, ev_prob)
    brier_ci = cluster_bootstrap_ci(
        ((ev_prob - y_eval.astype(np.float64)) ** 2).tolist(),
        eval_series,
        num_resamples=bootstrap_resamples,
        seed=seed,
    )
    out: dict[str, object] = {
        "label_fraction": label_fraction,
        "best_num_leaves": best_cfg[0],
        "best_lr": best_cfg[1],
        "n_train": int(x_tr.shape[0]),
        "n_tune": int(x_va.shape[0]),
        "n_eval": int(y_eval.size),
        **metrics,
        "brier_ci95": [brier_ci.ci_low, brier_ci.ci_high],
    }
    if single_class_tune:
        out["single_class_tune"] = True
    if use_reg:
        out["regularized"] = True
        out["best_reg_lambda"] = best_cfg[2]
        out["best_min_child_samples"] = best_cfg[3]
    if rich_features:
        out["rich_features"] = True
    if augment_t_swap:
        out["augment_t_swap"] = True
    return out


def fit_eval_lgbm_b4b_vaep(
    x_train: NDArray[np.floating],
    y_obj_train: NDArray[np.int64],
    y_nw_train: NDArray[np.floating],
    train_series: Sequence[str],
    x_val: NDArray[np.floating],
    y_obj_val: NDArray[np.int64],
    y_nw_val: NDArray[np.floating],
    x_eval: NDArray[np.floating],
    y_obj_eval: NDArray[np.int64],
    y_nw_eval: NDArray[np.floating],
    eval_series: Sequence[str],
    *,
    label_fraction: float = 1.0,
    seed: int = 0,
    n_estimators: int = 150,
    n_jobs: int = 1,
    bootstrap_resamples: int = 2000,
    regularized: bool = False,
    rich_features: bool = False,
    augment_t_swap: bool = False,
    x_train_swap: NDArray[np.floating] | None = None,
    leaves_grid: Sequence[int] | None = None,
    reg_lambda_grid: Sequence[float] | None = None,
    val_series: Sequence[str] | None = None,
    out_preds: dict[str, NDArray[np.float64]] | None = None,
) -> dict[str, object]:
    """Evaluate LightGBM baseline on Benchmark 4b (8-label VAEP AUPRC + Delta-NW RMSE)."""
    if augment_t_swap and x_train_swap is None:
        raise ValueError("augment_t_swap=True requires x_train_swap")

    reg_mask = series_subsample_mask(train_series, label_fraction, seed)
    swap_perm = b4b_objective_t_swap_indices()
    per_obj: dict[str, dict[str, object]] = {}
    auprcs: list[float] = []
    ev_obj_probs = np.zeros((x_eval.shape[0], len(B4B_OBJECTIVE_NAMES)), dtype=np.float64)
    for i, name in enumerate(B4B_OBJECTIVE_NAMES):
        pred_sink: dict[str, NDArray[np.float64]] = {}
        y_swap_col = y_obj_train[:, swap_perm[i]] if augment_t_swap else None
        res = fit_eval_lgbm_binary(
            x_train,
            y_obj_train[:, i],
            train_series,
            x_val,
            y_obj_val[:, i],
            x_eval,
            y_obj_eval[:, i],
            eval_series,
            label_fraction=label_fraction,
            seed=seed,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            bootstrap_resamples=bootstrap_resamples,
            regularized=regularized,
            rich_features=rich_features,
            augment_t_swap=augment_t_swap,
            x_train_swap=x_train_swap,
            y_train_swap=y_swap_col,
            leaves_grid=leaves_grid,
            reg_lambda_grid=reg_lambda_grid,
            val_series=val_series,
            out_preds=pred_sink,
        )
        if "eval_probs" in pred_sink:
            ev_obj_probs[:, i] = pred_sink["eval_probs"]
        else:
            # Single-class train column: predict constant train mean and score consistently
            # across all 8 objectives (matching evaluate_b4b_multiscale_linear).
            y_tr_col = np.asarray(y_obj_train[:, i], dtype=np.int64)[reg_mask]
            if augment_t_swap:
                y_tr_sw_col = np.asarray(y_obj_train[:, swap_perm[i]], dtype=np.int64)[reg_mask]
                y_tr_col = np.concatenate([y_tr_col, y_tr_sw_col], axis=0)
            const_p = float(np.mean(y_tr_col)) if y_tr_col.size > 0 else 0.0
            ev_obj_probs[:, i] = const_p
            y_ev_col = np.asarray(y_obj_eval[:, i], dtype=np.int64)
            m_const = binary_prob_metrics(y_ev_col, ev_obj_probs[:, i])
            brier_ci_c = cluster_bootstrap_ci(
                ((ev_obj_probs[:, i] - y_ev_col.astype(np.float64)) ** 2).tolist(),
                eval_series,
                num_resamples=bootstrap_resamples,
                seed=seed,
            )
            res = {
                **res,
                "n_train": int(y_tr_col.size),
                "n_eval": int(y_ev_col.size),
                **m_const,
                "brier_ci95": [brier_ci_c.ci_low, brier_ci_c.ci_high],
            }
        per_obj[name] = res
        ap = res.get("auprc")
        if isinstance(ap, float) and np.isfinite(ap):
            auprcs.append(ap)

    x_tr = np.asarray(x_train, dtype=np.float32)[reg_mask]
    y_tr = np.asarray(y_nw_train, dtype=np.float32)[reg_mask]
    if augment_t_swap:
        assert x_train_swap is not None
        x_tr_sw = np.asarray(x_train_swap, dtype=np.float32)[reg_mask]
        x_tr = np.concatenate([x_tr, x_tr_sw], axis=0)
        y_tr = np.concatenate([y_tr, -y_tr], axis=0)

    if val_series is not None and label_fraction < 0.999:
        va_min = 2 if len(set(val_series)) >= 2 else 1
        va_mask = series_subsample_mask(val_series, label_fraction, seed + 1009, min_series=va_min)
        x_va = np.asarray(x_val, dtype=np.float32)[va_mask]
        y_va = np.asarray(y_nw_val, dtype=np.float32)[va_mask]
    else:
        x_va = np.asarray(x_val, dtype=np.float32)
        y_va = np.asarray(y_nw_val, dtype=np.float32)
    x_ev = np.asarray(x_eval, dtype=np.float32)

    use_reg = bool(regularized or rich_features)
    eff_leaves: tuple[int, ...] = (
        tuple(int(lv) for lv in leaves_grid)
        if leaves_grid is not None
        else (LGBM_RICH_LEAVES_GRID if rich_features else LGBM_LEAVES_GRID)
    )
    if reg_lambda_grid is not None:
        reg_grid: tuple[float, ...] = tuple(float(r) for r in reg_lambda_grid)
    elif rich_features:
        reg_grid = LGBM_RICH_REG_LAMBDA_GRID
    elif use_reg:
        reg_grid = LGBM_REG_LAMBDA_GRID
    else:
        reg_grid = (0.0,)
    mcs_grid: tuple[int, ...] = LGBM_MIN_CHILD_GRID if use_reg else (20,)

    best_mse = float("inf")
    best_reg: lgb.LGBMRegressor | None = None
    for leaves in eff_leaves:
        for lr in LGBM_LR_GRID:
            for reg_lam in reg_grid:
                for mcs_raw in mcs_grid:
                    mcs = max(5, min(mcs_raw, max(5, x_tr.shape[0] // 4)))
                    reg = lgb.LGBMRegressor(
                        n_estimators=n_estimators,
                        num_leaves=leaves,
                        learning_rate=lr,
                        subsample=0.8,
                        subsample_freq=1 if use_reg else 0,
                        colsample_bytree=0.8,
                        reg_lambda=reg_lam,
                        min_child_samples=mcs,
                        random_state=seed,
                        n_jobs=n_jobs,
                        deterministic=True,
                        force_col_wise=n_jobs > 1,
                        verbosity=-1,
                    )
                    if use_reg:
                        _fit_lgbm_with_early_stopping(reg, x_tr, y_tr, x_va, y_va)
                    else:
                        reg.fit(x_tr, y_tr)
                    va_pred = np.asarray(reg.predict(x_va), dtype=np.float64)
                    mse = float(np.mean((va_pred - np.asarray(y_va, dtype=np.float64)) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_reg = reg

    assert best_reg is not None
    ev_pred = np.asarray(best_reg.predict(x_ev), dtype=np.float64)
    if out_preds is not None:
        out_preds["eval_obj_probs"] = ev_obj_probs
        out_preds["eval_nw_pred"] = ev_pred
    y_ev = np.asarray(y_nw_eval, dtype=np.float64)
    sq_err = (ev_pred - y_ev) ** 2
    rmse = float(np.sqrt(np.mean(sq_err)))
    ss_tot = float(np.sum((y_ev - np.mean(y_ev)) ** 2))
    r2 = float(1.0 - np.sum(sq_err) / ss_tot) if ss_tot > 1e-12 else 0.0
    mse_ci = cluster_bootstrap_ci(
        sq_err.tolist(), eval_series, num_resamples=bootstrap_resamples, seed=seed
    )
    out_b4b: dict[str, object] = {
        "label_fraction": label_fraction,
        "regularized": use_reg,
        "n_train": int(x_tr.shape[0]),
        "n_tune": int(x_va.shape[0]),
        "macro_objective_auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
        "per_objective": per_obj,
        "delta_nw_rmse": rmse,
        "delta_nw_rmse_ci95": [
            float(np.sqrt(max(0.0, mse_ci.ci_low))),
            float(np.sqrt(max(0.0, mse_ci.ci_high))),
        ],
        "delta_nw_r2": r2,
    }
    if rich_features:
        out_b4b["rich_features"] = True
    if augment_t_swap:
        out_b4b["augment_t_swap"] = True
    return out_b4b


def tabular_feature_dim(schema_version: int = SCHEMA_VERSION_V1) -> int:
    """Return dimensionality of extract_window_tabular_features for schema v1 or v2."""
    hero_dim, _, global_dim, _ = get_schema_dims(schema_version)
    return 3 * global_dim + 3 * hero_dim + 3


def tabular_rich_feature_dim(schema_version: int = SCHEMA_VERSION_V1) -> int:
    """Return dimensionality of extract_window_tabular_features_rich for schema v1 or v2."""
    hero_dim, _, global_dim, _ = get_schema_dims(schema_version)
    n_key = (
        len(_RICH_HERO_KEY_IDX_V2)
        if schema_version == SCHEMA_VERSION_V2
        else len(_RICH_HERO_KEY_IDX_V1)
    )
    return 3 * global_dim + 8 * hero_dim + 8 * n_key + 28 + 32 + 4
