"""Stage 1A tabular baselines: Confounders, 1 Hz vs 1/60 Hz aggregators, PCA, and LightGBM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import lightgbm as lgb
import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from moba2vec.archetypes import B4B_OBJECTIVE_NAMES
from moba2vec.dataset import WindowArrays
from moba2vec.metrics import binary_prob_metrics, cluster_bootstrap_ci
from moba2vec.probes import series_subsample_mask
from moba2vec.schema import GLOBAL_INDEX, HERO_DIM, HERO_INDEX

ConfounderKind = Literal["draft_only", "economy_only", "duration_score"]
LGBM_LEAVES_GRID: tuple[int, ...] = (15, 31)
LGBM_LR_GRID: tuple[float, ...] = (0.05, 0.1)


def extract_window_tabular_features(win: WindowArrays) -> NDArray[np.float32]:
    """Aggregate a (W, ...) window into a fixed rich tabular vector (~268d)."""
    h = win.hero_x  # (W, 10, 64)
    g = win.global_x  # (W, 24)
    mk = win.map_mask  # (W, 48)

    # Global mean, final state, and delta (final - start): 3 * 24 = 72
    g_mean = g.mean(axis=0)
    g_end = g[-1]
    g_delta = g[-1] - g[0]

    # Per-team hero averages over time: Radiant (64), Dire (64), Diff R-D (64)
    h_time_mean = h.mean(axis=0)  # (10, 64)
    rad_mean = h_time_mean[:5].mean(axis=0)
    dir_mean = h_time_mean[5:].mean(axis=0)
    team_diff = rad_mean - dir_mean

    # Spatial dispersion (team spread in xy) + map token count
    rad_xy = h[:, :5, [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]]
    dir_xy = h[:, 5:, [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]]
    rad_spread = float(np.mean(np.std(rad_xy, axis=1)))
    dir_spread = float(np.mean(np.std(dir_xy, axis=1)))
    active_map_mean = float(np.mean(mk.sum(axis=1)))
    extra = np.array([rad_spread, dir_spread, active_map_mean / 48.0], dtype=np.float32)

    return np.concatenate([g_mean, g_end, g_delta, rad_mean, dir_mean, team_diff, extra]).astype(
        np.float32
    )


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
) -> NDArray[np.float32]:
    """Fit StandardScaler + PCA on train features and return L2-normalized eval embeddings."""
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(np.asarray(x_train, dtype=np.float64))
    x_ev = scaler.transform(np.asarray(x_eval, dtype=np.float64))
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
) -> dict[str, object]:
    """Tune LightGBM binary classifier on val and evaluate with series-level bootstrap CI."""
    mask = series_subsample_mask(train_series, label_fraction, seed)
    x_tr = np.asarray(x_train, dtype=np.float32)[mask]
    y_tr = np.asarray(y_train, dtype=np.int64)[mask]
    if np.unique(y_tr).size < 2:
        return {"skipped_single_class": True, "label_fraction": label_fraction}

    x_va = np.asarray(x_val, dtype=np.float32)
    x_ev = np.asarray(x_eval, dtype=np.float32)

    best_nll = float("inf")
    best_cfg: tuple[int, float] = (LGBM_LEAVES_GRID[0], LGBM_LR_GRID[0])
    best_model: lgb.LGBMClassifier | None = None

    for leaves in LGBM_LEAVES_GRID:
        for lr in LGBM_LR_GRID:
            clf = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                num_leaves=leaves,
                learning_rate=lr,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=max(5, min(20, x_tr.shape[0] // 4)),
                random_state=seed,
                n_jobs=n_jobs,
                verbosity=-1,
            )
            clf.fit(x_tr, y_tr)
            va_prob = np.asarray(clf.predict_proba(x_va), dtype=np.float64)[:, 1]
            va_nll = binary_prob_metrics(y_val, va_prob)["log_loss"]
            if va_nll < best_nll:
                best_nll = va_nll
                best_cfg = (leaves, lr)
                best_model = clf

    assert best_model is not None
    ev_prob = np.asarray(best_model.predict_proba(x_ev), dtype=np.float64)[:, 1]
    metrics = binary_prob_metrics(y_eval, ev_prob)
    brier_ci = cluster_bootstrap_ci(
        ((ev_prob - y_eval.astype(np.float64)) ** 2).tolist(),
        eval_series,
        num_resamples=bootstrap_resamples,
        seed=seed,
    )
    return {
        "label_fraction": label_fraction,
        "best_num_leaves": best_cfg[0],
        "best_lr": best_cfg[1],
        "n_train": int(x_tr.shape[0]),
        "n_eval": int(y_eval.size),
        **metrics,
        "brier_ci95": [brier_ci.ci_low, brier_ci.ci_high],
    }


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
) -> dict[str, object]:
    """Evaluate LightGBM baseline on Benchmark 4b (8-label VAEP AUPRC + Delta-NW RMSE)."""
    per_obj: dict[str, dict[str, object]] = {}
    auprcs: list[float] = []
    for i, name in enumerate(B4B_OBJECTIVE_NAMES):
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
        )
        per_obj[name] = res
        ap = res.get("auprc")
        if isinstance(ap, float) and np.isfinite(ap):
            auprcs.append(ap)

    reg_mask = series_subsample_mask(train_series, label_fraction, seed)
    x_tr = np.asarray(x_train, dtype=np.float32)[reg_mask]
    y_tr = np.asarray(y_nw_train, dtype=np.float32)[reg_mask]
    x_va = np.asarray(x_val, dtype=np.float32)
    x_ev = np.asarray(x_eval, dtype=np.float32)

    best_mse = float("inf")
    best_reg: lgb.LGBMRegressor | None = None
    for leaves in LGBM_LEAVES_GRID:
        for lr in LGBM_LR_GRID:
            reg = lgb.LGBMRegressor(
                n_estimators=n_estimators,
                num_leaves=leaves,
                learning_rate=lr,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=max(5, min(20, x_tr.shape[0] // 4)),
                random_state=seed,
                n_jobs=n_jobs,
                verbosity=-1,
            )
            reg.fit(x_tr, y_tr)
            va_pred = np.asarray(reg.predict(x_va), dtype=np.float64)
            mse = float(np.mean((va_pred - np.asarray(y_nw_val, dtype=np.float64)) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_reg = reg

    assert best_reg is not None
    ev_pred = np.asarray(best_reg.predict(x_ev), dtype=np.float64)
    y_ev = np.asarray(y_nw_eval, dtype=np.float64)
    sq_err = (ev_pred - y_ev) ** 2
    rmse = float(np.sqrt(np.mean(sq_err)))
    ss_tot = float(np.sum((y_ev - np.mean(y_ev)) ** 2))
    r2 = float(1.0 - np.sum(sq_err) / ss_tot) if ss_tot > 1e-12 else 0.0
    mse_ci = cluster_bootstrap_ci(
        sq_err.tolist(), eval_series, num_resamples=bootstrap_resamples, seed=seed
    )
    return {
        "label_fraction": label_fraction,
        "macro_objective_auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
        "per_objective": per_obj,
        "delta_nw_rmse": rmse,
        "delta_nw_rmse_ci95": [
            float(np.sqrt(max(0.0, mse_ci.ci_low))),
            float(np.sqrt(max(0.0, mse_ci.ci_high))),
        ],
        "delta_nw_r2": r2,
    }


def tabular_feature_dim() -> int:
    """Return dimensionality of extract_window_tabular_features."""
    return 3 * 24 + 3 * HERO_DIM + 3
