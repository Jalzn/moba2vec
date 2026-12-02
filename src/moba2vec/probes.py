"""Frozen L2-regularized linear probing for Benchmarks 4a/b/c and 5a (label efficiency)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from moba2vec.archetypes import B4B_OBJECTIVE_NAMES
from moba2vec.metrics import binary_prob_metrics, cluster_bootstrap_ci

L2_C_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
RIDGE_ALPHA_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)


def series_subsample_mask(
    series_ids: Sequence[str],
    fraction: float,
    seed: int,
    *,
    min_series: int = 2,
) -> NDArray[np.bool_]:
    """Return boolean mask subsampling at the series_group_id level."""
    n = len(series_ids)
    if fraction >= 0.999:
        return np.ones(n, dtype=np.bool_)
    unique_series = sorted(set(series_ids))
    n_keep = max(int(min_series), int(round(len(unique_series) * fraction)))
    n_keep = min(len(unique_series), n_keep)
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(unique_series, size=n_keep, replace=False).tolist())
    return np.array([s in chosen for s in series_ids], dtype=np.bool_)


def fit_eval_binary_linear_probe(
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
    bootstrap_resamples: int = 2000,
    tune_series: Sequence[str] | None = None,
) -> dict[str, object]:
    """Fit L2 logistic regression tuning C on val and evaluate with series-level CI."""
    mask = series_subsample_mask(train_series, label_fraction, seed)
    x_tr = np.asarray(x_train, dtype=np.float64)[mask]
    y_tr = np.asarray(y_train, dtype=np.int64)[mask]
    if np.unique(y_tr).size < 2:
        return {"skipped_single_class": True, "label_fraction": label_fraction}

    if tune_series is not None and label_fraction < 0.999:
        tu_min = 2 if len(set(tune_series)) >= 2 else 1
        va_mask = series_subsample_mask(tune_series, label_fraction, seed + 1009, min_series=tu_min)
        x_va = np.asarray(x_val, dtype=np.float64)[va_mask]
        y_va = np.asarray(y_val, dtype=np.int64)[va_mask]
    else:
        x_va = np.asarray(x_val, dtype=np.float64)
        y_va = np.asarray(y_val, dtype=np.int64)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)
    x_ev_s = scaler.transform(np.asarray(x_eval, dtype=np.float64))

    best_c = L2_C_GRID[0]
    best_val_nll = float("inf")
    best_model: LogisticRegression | None = None
    for c_val in L2_C_GRID:
        clf = LogisticRegression(C=c_val, max_iter=500, random_state=seed)
        clf.fit(x_tr_s, y_tr)
        va_prob = np.asarray(clf.predict_proba(x_va_s)[:, 1], dtype=np.float64)
        va_nll = binary_prob_metrics(y_va, va_prob)["log_loss"]
        if va_nll < best_val_nll:
            best_val_nll = va_nll
            best_c = c_val
            best_model = clf

    assert best_model is not None
    ev_prob = np.asarray(best_model.predict_proba(x_ev_s)[:, 1], dtype=np.float64)
    metrics = binary_prob_metrics(y_eval, ev_prob)
    per_sample_brier = ((ev_prob - y_eval.astype(np.float64)) ** 2).tolist()
    brier_ci = cluster_bootstrap_ci(
        per_sample_brier, eval_series, num_resamples=bootstrap_resamples, seed=seed
    )

    return {
        "label_fraction": label_fraction,
        "best_c": best_c,
        "n_train": int(x_tr.shape[0]),
        "n_tune": int(x_va.shape[0]),
        "n_eval": int(y_eval.size),
        **metrics,
        "brier_ci95": [brier_ci.ci_low, brier_ci.ci_high],
    }


def fit_eval_b4b_vaep_probe(
    x_train: NDArray[np.floating],
    y_obj_train: NDArray[np.int64],  # (N, 8)
    y_nw_train: NDArray[np.floating],  # (N,)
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
    bootstrap_resamples: int = 2000,
    tune_series: Sequence[str] | None = None,
) -> dict[str, object]:
    """Evaluate Benchmark 4b: 8-label short-horizon objective AUPRC + Delta-NW Ridge RMSE/R2."""
    reg_mask = series_subsample_mask(train_series, label_fraction, seed)
    per_obj: dict[str, dict[str, object]] = {}
    auprcs: list[float] = []
    for i, name in enumerate(B4B_OBJECTIVE_NAMES):
        res = fit_eval_binary_linear_probe(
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
            bootstrap_resamples=bootstrap_resamples,
            tune_series=tune_series,
        )
        if res.get("skipped_single_class"):
            y_ev_col = np.asarray(y_obj_eval[:, i], dtype=np.int64)
            base_rate = float(np.mean(np.asarray(y_obj_train[reg_mask, i], dtype=np.float64)))
            const_probs = np.full(y_ev_col.shape, base_rate, dtype=np.float64)
            const_metrics = binary_prob_metrics(y_ev_col, const_probs)
            brier_vec = ((const_probs - y_ev_col.astype(np.float64)) ** 2).tolist()
            ci = cluster_bootstrap_ci(
                brier_vec,
                eval_series,
                num_resamples=bootstrap_resamples,
                seed=seed + 17,
            )
            fallback_res: dict[str, object] = {
                "label_fraction": label_fraction,
                "best_c": 0.0,
                "constant_fallback": True,
                "n_train": int(np.sum(reg_mask)),
                "n_eval": int(y_ev_col.size),
                **const_metrics,
                "brier_ci95": [ci.ci_low, ci.ci_high],
            }
            res = fallback_res
        per_obj[name] = res
        ap = res.get("auprc")
        if isinstance(ap, float) and np.isfinite(ap):
            auprcs.append(ap)

    # Continuous Delta-NW_60s Ridge regression
    x_tr = np.asarray(x_train, dtype=np.float64)[reg_mask]
    y_tr = np.asarray(y_nw_train, dtype=np.float64)[reg_mask]
    if tune_series is not None and label_fraction < 0.999:
        tu_min = 2 if len(set(tune_series)) >= 2 else 1
        va_mask = series_subsample_mask(tune_series, label_fraction, seed + 1009, min_series=tu_min)
        x_va = np.asarray(x_val, dtype=np.float64)[va_mask]
        y_va = np.asarray(y_nw_val, dtype=np.float64)[va_mask]
    else:
        x_va = np.asarray(x_val, dtype=np.float64)
        y_va = np.asarray(y_nw_val, dtype=np.float64)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)
    x_ev_s = scaler.transform(np.asarray(x_eval, dtype=np.float64))

    best_alpha = RIDGE_ALPHA_GRID[0]
    best_mse = float("inf")
    best_reg: Ridge | None = None
    for alpha in RIDGE_ALPHA_GRID:
        reg = Ridge(alpha=alpha)
        reg.fit(x_tr_s, y_tr)
        va_pred = np.asarray(reg.predict(x_va_s), dtype=np.float64)
        mse = float(np.mean((va_pred - y_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha
            best_reg = reg

    assert best_reg is not None
    ev_pred = np.asarray(best_reg.predict(x_ev_s), dtype=np.float64)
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
        "n_tune": int(x_va.shape[0]),
        "macro_objective_auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
        "per_objective": per_obj,
        "delta_nw_best_alpha": best_alpha,
        "delta_nw_rmse": rmse,
        "delta_nw_rmse_ci95": [
            float(np.sqrt(max(0.0, mse_ci.ci_low))),
            float(np.sqrt(max(0.0, mse_ci.ci_high))),
        ],
        "delta_nw_r2": r2,
    }
