"""Evaluation metrics, latent diagnostics, series-level bootstrap, Soft-DTW & Sinkhorn OT."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and 95% confidence interval from series-level Cluster Bootstrap."""

    mean: float
    ci_low: float
    ci_high: float
    n_series: int


@dataclass(frozen=True)
class PairedSeriesTestResult:
    """Result of a paired series-level permutation test with cluster-bootstrap 95% CI."""

    mean_baseline: float
    mean_candidate: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n_series: int


# ---------------------------------------------------------------------------
# Ranking metrics (B1, B2, B3)
# ---------------------------------------------------------------------------
def recall_at_k(relevances: Sequence[float], k: int) -> float:
    """Binary hit@k (1.0 if any item in top-k has relevance > 0, else 0.0)."""
    top = relevances[:k]
    return 1.0 if any(r > 0.0 for r in top) else 0.0


def average_precision_from_relevances(relevances: Sequence[float]) -> float:
    """Average precision for one ranked list of non-negative relevance scores."""
    hits = 0
    acc = 0.0
    for rank, rel in enumerate(relevances, start=1):
        if rel > 0.0:
            hits += 1
            acc += hits / float(rank)
    return acc / float(hits) if hits > 0 else 0.0


def reciprocal_rank(relevances: Sequence[float]) -> float:
    """Reciprocal rank of the first relevant item (relevance > 0)."""
    for rank, rel in enumerate(relevances, start=1):
        if rel > 0.0:
            return 1.0 / float(rank)
    return 0.0


def ndcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k for graded relevances."""
    top = list(relevances[:k])
    if not top:
        return 0.0
    dcg = sum(((2.0**rel) - 1.0) / math.log2(i + 2.0) for i, rel in enumerate(top))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(((2.0**rel) - 1.0) / math.log2(i + 2.0) for i, rel in enumerate(ideal))
    return (dcg / idcg) if idcg > 0.0 else 0.0


# ---------------------------------------------------------------------------
# Classification & calibration metrics (B4, B5)
# ---------------------------------------------------------------------------
def expected_calibration_error(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
    *,
    n_bins: int = 15,
) -> float:
    """15-bin Expected Calibration Error (ECE)."""
    if y_true.size == 0:
        return 0.0
    probs = np.clip(y_prob, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y_true.size)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def binary_prob_metrics(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
) -> dict[str, float]:
    """Compute Log-Loss, Brier, AUROC, AUPRC, Macro-F1, and ECE for binary predictions."""
    raw_probs = y_prob.astype(np.float64)
    probs = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
    yt = y_true.astype(np.int64)
    brier = float(np.mean((probs - yt) ** 2))
    nll = float(log_loss(yt, probs, labels=[0, 1]))
    ece = expected_calibration_error(yt, probs)
    preds = (probs >= 0.5).astype(np.int64)
    f1s: list[float] = []
    for cls in (0, 1):
        tp = float(np.sum((yt == cls) & (preds == cls)))
        fp = float(np.sum((yt != cls) & (preds == cls)))
        fn = float(np.sum((yt == cls) & (preds != cls)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    macro_f1 = 0.5 * (f1s[0] + f1s[1])

    has_both = int(np.unique(yt).size) == 2
    auroc = float(roc_auc_score(yt, raw_probs)) if has_both else float("nan")
    auprc = float(average_precision_score(yt, raw_probs)) if has_both else float("nan")
    return {
        "log_loss": nll,
        "brier": brier,
        "auroc": auroc,
        "auprc": auprc,
        "macro_f1": macro_f1,
        "ece": ece,
    }


# ---------------------------------------------------------------------------
# Latent space diagnostics (RankMe, Alignment & Uniformity, Linear CKA)
# ---------------------------------------------------------------------------
def compute_rankme(embeddings: torch.Tensor | NDArray[np.floating], eps: float = 1e-7) -> float:
    """Effective rank of an embedding matrix (Garrido et al., ICML 2023)."""
    z = (
        embeddings.detach().float()
        if isinstance(embeddings, torch.Tensor)
        else torch.from_numpy(np.asarray(embeddings, dtype=np.float32))
    )
    if z.ndim != 2 or z.shape[0] < 2:
        return 0.0
    # Center to avoid a dominant constant mean direction inflating apparent collapse
    zc = z - z.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(zc)
    p = svals / (svals.sum() + eps)
    ent = -(p * torch.log(p + eps)).sum()
    return float(torch.exp(ent).item())


def compute_alignment_uniformity(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    alpha: float = 2.0,
    t: float = 2.0,
) -> tuple[float, float]:
    """Alignment and Uniformity on the unit hypersphere (Wang & Isola, ICML 2020)."""
    u1 = torch.nn.functional.normalize(z1.detach().float(), dim=-1)
    u2 = torch.nn.functional.normalize(z2.detach().float(), dim=-1)
    alignment = float((u1 - u2).norm(p=2, dim=1).pow(alpha).mean().item())

    if u1.shape[0] < 2:
        return alignment, 0.0
    pdist_sq = torch.pdist(u1, p=2).pow(2)
    uniformity = float(torch.log(torch.exp(-t * pdist_sq).mean() + 1e-12).item())
    return alignment, uniformity


def compute_linear_cka(
    x: NDArray[np.floating],
    y: NDArray[np.floating],
) -> float:
    """Centered Kernel Alignment (Linear CKA) between two representation matrices (N, D).

    Uses the exact cyclic-trace identity ||X^T X||_F^2 == ||X X^T||_F^2 whenever N < D so
    high-dimensional representations (e.g. VLAD with D >> N) run in O(N^2 D) time and O(N^2) RAM.
    """
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    if xf.shape[0] != yf.shape[0] or xf.shape[0] < 2:
        raise ValueError("Linear CKA requires matched sample counts >= 2")
    n, dx = xf.shape
    dy = yf.shape[1]
    xc = xf - xf.mean(axis=0, keepdims=True)
    yc = yf - yf.mean(axis=0, keepdims=True)

    kx: NDArray[np.float64] | None = None
    ky: NDArray[np.float64] | None = None
    if n < dx:
        kx = xc @ xc.T
        hsic_xx = float(np.sum(kx * kx))
    else:
        gx = xc.T @ xc
        hsic_xx = float(np.sum(gx * gx))

    if n < dy:
        ky = yc @ yc.T
        hsic_yy = float(np.sum(ky * ky))
    else:
        gy = yc.T @ yc
        hsic_yy = float(np.sum(gy * gy))

    if kx is not None and ky is not None:
        hsic_xy = float(np.sum(kx * ky))
    elif (kx is not None or ky is not None) and (dx * dy > n * n):
        kx_eff = kx if kx is not None else (xc @ xc.T)
        ky_eff = ky if ky is not None else (yc @ yc.T)
        hsic_xy = float(np.sum(kx_eff * ky_eff))
    else:
        gxy = xc.T @ yc
        hsic_xy = float(np.sum(gxy * gxy))

    denom = math.sqrt(max(hsic_xx * hsic_yy, 1e-24))
    return hsic_xy / denom if denom > 0.0 else 0.0


# ---------------------------------------------------------------------------
# Series-level Cluster Bootstrap & Holm-Bonferroni (Decision D7)
# ---------------------------------------------------------------------------
def cluster_bootstrap_ci(
    values: Sequence[float],
    series_group_ids: Sequence[str],
    *,
    num_resamples: int = 2000,
    seed: int = 0,
) -> BootstrapCI:
    """Compute 95% CI by resampling whole series_group_ids with replacement."""
    if len(values) != len(series_group_ids) or not values:
        raise ValueError("values and series_group_ids must be non-empty and aligned")
    by_series: dict[str, list[float]] = defaultdict(list)
    for v, sgid in zip(values, series_group_ids, strict=True):
        by_series[sgid].append(float(v))

    keys = sorted(by_series.keys())
    n_series = len(keys)
    # Pre-aggregate per-series sum & count for fast vectorized resampling
    sums = np.array([sum(by_series[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(by_series[k]) for k in keys], dtype=np.float64)
    point = float(sums.sum() / cnts.sum())

    if n_series < 2:
        return BootstrapCI(mean=point, ci_low=point, ci_high=point, n_series=n_series)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_series, size=(num_resamples, n_series))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5]).tolist()
    return BootstrapCI(mean=point, ci_low=float(lo), ci_high=float(hi), n_series=n_series)


def paired_series_permutation_pvalue(
    values_a: Sequence[float],
    values_b: Sequence[float],
    series_group_ids: Sequence[str],
    *,
    num_permutations: int = 2000,
    seed: int = 0,
) -> float:
    """Two-sided paired permutation test over series-level differences (A - B)."""
    if not (len(values_a) == len(values_b) == len(series_group_ids)) or not values_a:
        raise ValueError("Aligned non-empty sequences required")
    by_s: dict[str, list[float]] = defaultdict(list)
    for a, b, sgid in zip(values_a, values_b, series_group_ids, strict=True):
        by_s[sgid].append(float(a) - float(b))
    diffs = np.array([float(np.mean(by_s[k])) for k in sorted(by_s.keys())], dtype=np.float64)
    obs = abs(float(np.mean(diffs)))
    if diffs.size < 2 or obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(num_permutations, diffs.size))
    null_stats = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return float((np.sum(null_stats >= obs) + 1.0) / (num_permutations + 1.0))


def fast_binary_auroc(
    y_true: NDArray[np.int64],
    y_score: NDArray[np.float64],
) -> float:
    """Exact tie-aware binary AUROC via Mann-Whitney U statistic (matches sklearn)."""
    if not bool(np.all(np.isfinite(y_score))):
        return float("nan")
    yt = y_true.astype(np.bool_, copy=False)
    n_pos = int(np.sum(yt))
    n_neg = int(yt.size) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.asarray(rankdata(y_score, method="average"), dtype=np.float64)
    sum_pos_ranks = float(np.sum(ranks[yt]))
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def fast_binary_auprc(
    y_true: NDArray[np.int64],
    y_score: NDArray[np.float64],
) -> float:
    """Exact tie-aware binary AUPRC matching sklearn.metrics.average_precision_score."""
    if not bool(np.all(np.isfinite(y_score))):
        return float("nan")
    yt = (y_true > 0).astype(np.int64, copy=False)
    n_pos = int(np.sum(yt))
    if n_pos == 0 or n_pos == int(yt.size):
        return float("nan")
    order = np.argsort(-y_score, kind="quicksort")
    sorted_scores = y_score[order]
    sorted_y = yt[order]
    distinct = np.flatnonzero(np.diff(sorted_scores))
    thresh_idx = np.append(distinct, sorted_y.size - 1)
    tps = np.cumsum(sorted_y)[thresh_idx].astype(np.float64)
    prec = tps / (thresh_idx.astype(np.float64) + 1.0)
    rec_diff = np.empty_like(tps, dtype=np.float64)
    rec_diff[0] = tps[0] / float(n_pos)
    if tps.size > 1:
        rec_diff[1:] = np.diff(tps) / float(n_pos)
    return float(np.sum(rec_diff * prec))


def fast_macro_auprc(
    y_true: NDArray[np.int64],
    y_score: NDArray[np.float64],
) -> float:
    """Exact macro-averaged AUPRC across columns of a 2D multi-label target matrix."""
    if y_true.ndim == 1:
        return fast_binary_auprc(y_true, y_score)
    if y_true.ndim != 2 or y_true.shape != y_score.shape:
        raise ValueError(
            f"Expected matching 1D or 2D arrays, got y_true={y_true.shape}, y_score={y_score.shape}"
        )
    if not bool(np.all(np.isfinite(y_score))):
        return float("nan")
    vals: list[float] = []
    for col in range(y_true.shape[1]):
        ap = fast_binary_auprc(y_true[:, col], y_score[:, col])
        if np.isfinite(ap):
            vals.append(ap)
    return float(np.mean(vals)) if vals else float("nan")


def paired_series_permutation_weighted(
    baseline_means: Sequence[float] | NDArray[np.floating],
    candidate_means: Sequence[float] | NDArray[np.floating],
    series_weights: Sequence[float] | NDArray[np.floating],
    *,
    num_permutations: int = 10000,
    num_resamples: int = 2000,
    seed: int = 0,
) -> PairedSeriesTestResult:
    """Sample-weighted paired series-level permutation test and cluster-bootstrap 95% CI.

    Computes the exact sample-weighted estimand
    ``delta = sum_s w_s * (cand_s - base_s) / sum_s w_s`` (matching sample-level aggregate
    summaries 1:1), tests ``H_0`` by flipping per-series signs ``sign_s * w_s * diff_s``, and
    estimates the 95% CI via weighted series cluster bootstrap.
    """
    base = np.asarray(baseline_means, dtype=np.float64)
    cand = np.asarray(candidate_means, dtype=np.float64)
    w = np.asarray(series_weights, dtype=np.float64)
    if base.ndim != 1 or cand.ndim != 1 or w.ndim != 1:
        raise ValueError("baseline_means, candidate_means, and series_weights must be 1D")
    n_series = int(base.size)
    if n_series == 0 or cand.size != n_series or w.size != n_series:
        raise ValueError("Aligned non-empty series arrays required")
    if not (np.all(np.isfinite(base)) and np.all(np.isfinite(cand)) and np.all(np.isfinite(w))):
        raise ValueError("All inputs to paired_series_permutation_weighted must be finite")
    if np.any(w <= 0.0):
        raise ValueError("All series_weights must be strictly positive")

    total_w = float(np.sum(w))
    mean_base = float(np.sum(w * base) / total_w)
    mean_cand = float(np.sum(w * cand) / total_w)
    diffs = cand - base
    wd = w * diffs
    delta = float(np.sum(wd) / total_w)

    if n_series < 2:
        return PairedSeriesTestResult(
            mean_baseline=mean_base,
            mean_candidate=mean_cand,
            delta=delta,
            ci_low=delta,
            ci_high=delta,
            p_value=1.0,
            n_series=n_series,
        )

    obs = abs(delta)
    if obs == 0.0:
        p_val = 1.0
    else:
        rng_perm = np.random.default_rng(seed)
        exceed = 0
        tol = 1e-12 * max(1.0, obs)
        chunk = 2048
        done = 0
        while done < num_permutations:
            m = min(chunk, num_permutations - done)
            signs = rng_perm.choice(np.array([-1.0, 1.0]), size=(m, n_series))
            null_stats = np.abs((signs @ wd) / total_w)
            exceed += int(np.sum(null_stats >= obs - tol))
            done += m
        p_val = float((exceed + 1.0) / (num_permutations + 1.0))

    rng_boot = np.random.default_rng(seed)
    idx = rng_boot.integers(0, n_series, size=(num_resamples, n_series))
    boot_deltas = wd[idx].sum(axis=1) / w[idx].sum(axis=1)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5]).tolist()

    return PairedSeriesTestResult(
        mean_baseline=mean_base,
        mean_candidate=mean_cand,
        delta=delta,
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=p_val,
        n_series=n_series,
    )


def _marginal_rank_normalize(scores_nd: NDArray[np.float64]) -> NDArray[np.float64]:
    """Marginally rank-normalize each score column per draw via tie-preserving average ranks."""
    out = np.empty_like(scores_nd, dtype=np.float64)
    n_samples = float(scores_nd.shape[1])
    if scores_nd.ndim == 2:
        for d in range(scores_nd.shape[0]):
            out[d] = (
                np.asarray(rankdata(scores_nd[d], method="average"), dtype=np.float64) / n_samples
            )
    else:
        for d in range(scores_nd.shape[0]):
            for c in range(scores_nd.shape[2]):
                out[d, :, c] = (
                    np.asarray(rankdata(scores_nd[d, :, c], method="average"), dtype=np.float64)
                    / n_samples
                )
    return out


def paired_series_metric_permutation(
    y_true: NDArray[np.int64] | NDArray[np.integer],
    base_scores: NDArray[np.floating],
    cand_scores: NDArray[np.floating],
    series_ids: Sequence[str],
    metric_fn: Callable[[NDArray[np.int64], NDArray[np.float64]], float],
    *,
    num_permutations: int = 2000,
    num_resamples: int = 2000,
    seed: int = 0,
) -> PairedSeriesTestResult:
    """Exact paired series-swap permutation test & cluster-bootstrap CI for arbitrary metrics.

    Supports non-additive ranking metrics (AUROC, AUPRC, Macro AUPRC) on single-draw ``(N,)`` /
    ``(N, C)`` or multi-draw ``(D, N)`` / ``(D, N, C)`` predictions. Marginally rank-normalizes
    each score column per draw before the permutation loop to preserve observed AUROC/AUPRC
    identically while eliminating calibration/scale mismatch inflation of null variance.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    bs = np.asarray(base_scores, dtype=np.float64)
    cs = np.asarray(cand_scores, dtype=np.float64)
    n_samples = int(yt.shape[0]) if yt.ndim >= 1 else 0
    if (
        n_samples == 0
        or yt.ndim not in (1, 2)
        or bs.shape != cs.shape
        or len(series_ids) != n_samples
    ):
        raise ValueError(
            "y_true, base_scores, cand_scores, and series_ids must be non-empty and aligned"
        )

    if bs.shape == yt.shape:
        bs_nd = bs[None, ...]
        cs_nd = cs[None, ...]
    elif bs.ndim == yt.ndim + 1 and bs.shape[1:] == yt.shape and bs.shape[0] >= 1:
        bs_nd = bs
        cs_nd = cs
    else:
        raise ValueError(
            f"Incompatible score shape {bs.shape} for y_true shape {yt.shape} "
            "(expected y_true.shape or (D, *y_true.shape))"
        )

    n_draws = int(bs_nd.shape[0])

    def _eval_draws(yt_sub: NDArray[np.int64], sc_nd: NDArray[np.float64]) -> float:
        vals = [float(metric_fn(yt_sub, sc_nd[d])) for d in range(n_draws)]
        if any(not np.isfinite(v) for v in vals):
            return float("nan")
        return float(np.mean(vals))

    keys = sorted(set(series_ids))
    n_series = len(keys)
    key_to_idx = {k: i for i, k in enumerate(keys)}
    inv_idx = np.array([key_to_idx[s] for s in series_ids], dtype=np.int64)

    mean_base = _eval_draws(yt, bs_nd)
    mean_cand = _eval_draws(yt, cs_nd)
    delta = mean_cand - mean_base

    if n_series < 2 or not np.isfinite(delta):
        return PairedSeriesTestResult(
            mean_baseline=mean_base,
            mean_candidate=mean_cand,
            delta=delta,
            ci_low=delta,
            ci_high=delta,
            p_value=1.0,
            n_series=n_series,
        )

    obs = abs(delta)
    if obs == 0.0:
        p_val = 1.0
    else:
        bs_norm = _marginal_rank_normalize(bs_nd)
        cs_norm = _marginal_rank_normalize(cs_nd)
        rng_perm = np.random.default_rng(seed)
        exceed = 0
        tol = 1e-12 * max(1.0, obs)
        swap_shape = (1, n_samples) if bs_nd.ndim == 2 else (1, n_samples, 1)
        for _ in range(num_permutations):
            swap_series = rng_perm.random(n_series) < 0.5
            swap_mask = swap_series[inv_idx].reshape(swap_shape)
            b_perm = np.where(swap_mask, cs_norm, bs_norm)
            c_perm = np.where(swap_mask, bs_norm, cs_norm)
            d_null = _eval_draws(yt, c_perm) - _eval_draws(yt, b_perm)
            if np.isfinite(d_null) and abs(d_null) >= obs - tol:
                exceed += 1
        p_val = float((exceed + 1.0) / (num_permutations + 1.0))

    # Series-level Cluster Bootstrap 95% CI
    series_indices = [np.flatnonzero(inv_idx == s) for s in range(n_series)]
    rng_boot = np.random.default_rng(seed)
    boot_deltas: list[float] = []
    for _ in range(num_resamples):
        chosen = rng_boot.integers(0, n_series, size=n_series)
        boot_idx = np.concatenate([series_indices[int(s)] for s in chosen])
        db = _eval_draws(yt[boot_idx], cs_nd[:, boot_idx]) - _eval_draws(
            yt[boot_idx], bs_nd[:, boot_idx]
        )
        if np.isfinite(db):
            boot_deltas.append(db)

    if boot_deltas:
        lo, hi = np.percentile(np.asarray(boot_deltas, dtype=np.float64), [2.5, 97.5]).tolist()
    else:
        lo, hi = delta, delta

    return PairedSeriesTestResult(
        mean_baseline=mean_base,
        mean_candidate=mean_cand,
        delta=delta,
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=p_val,
        n_series=n_series,
    )


def holm_bonferroni(p_values: Sequence[float], *, alpha: float = 0.05) -> list[tuple[float, bool]]:
    """Apply Holm-Bonferroni step-down adjustment, returning (adj_p, reject) per hypothesis."""
    m = len(p_values)
    if m == 0:
        return []
    clean_p: list[float] = []
    for i, p in enumerate(p_values):
        pf = float(p)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(
                f"holm_bonferroni requires finite p-values in [0, 1], got p_values[{i}]={p!r}"
            )
        clean_p.append(pf)
    order = sorted(range(m), key=lambda i: clean_p[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, clean_p[orig_idx] * float(m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return [(p_adj, p_adj <= alpha) for p_adj in adj]


# ---------------------------------------------------------------------------
# Pure-PyTorch Sequence Distances (Soft-DTW & Log-Stabilized Sinkhorn OT)
# ---------------------------------------------------------------------------
def _soft_dtw_cost(cost_matrix: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute Soft-DTW on a single (M, N) pairwise cost matrix."""
    m_len, n_len = cost_matrix.shape
    inf = 1e9
    r = torch.full((m_len + 1, n_len + 1), inf, dtype=torch.float32, device=cost_matrix.device)
    r[0, 0] = 0.0
    c = cost_matrix.float()
    for i in range(1, m_len + 1):
        for j in range(1, n_len + 1):
            r0 = -r[i - 1, j - 1] / gamma
            r1 = -r[i - 1, j] / gamma
            r2 = -r[i, j - 1] / gamma
            rmax = torch.maximum(torch.maximum(r0, r1), r2)
            softmin = -gamma * (
                rmax + torch.log(torch.exp(r0 - rmax) + torch.exp(r1 - rmax) + torch.exp(r2 - rmax))
            )
            r[i, j] = c[i - 1, j - 1] + softmin
    return r[m_len, n_len]


def soft_dtw_divergence(
    seq_a: torch.Tensor,
    seq_b: torch.Tensor,
    *,
    gamma: float = 0.1,
) -> float:
    """Normalized symmetric Soft-DTW divergence over unit-normalized trajectories (M, D), (N, D)."""
    ua = torch.nn.functional.normalize(seq_a.detach().float(), dim=-1)
    ub = torch.nn.functional.normalize(seq_b.detach().float(), dim=-1)
    c_ab = 1.0 - torch.matmul(ua, ub.T)
    c_aa = 1.0 - torch.matmul(ua, ua.T)
    c_bb = 1.0 - torch.matmul(ub, ub.T)
    d_ab = _soft_dtw_cost(c_ab, gamma)
    d_aa = _soft_dtw_cost(c_aa, gamma)
    d_bb = _soft_dtw_cost(c_bb, gamma)
    norm = float(seq_a.shape[0] + seq_b.shape[0])
    val = float((d_ab - 0.5 * d_aa - 0.5 * d_bb).item()) / max(norm, 1.0)
    return max(0.0, val)


def sinkhorn_ot_distance(
    seq_a: torch.Tensor,
    seq_b: torch.Tensor,
    *,
    weights_a: torch.Tensor | None = None,
    weights_b: torch.Tensor | None = None,
    eps: float = 0.05,
    num_iters: int = 30,
) -> float:
    """Log-stabilized Sinkhorn Optimal Transport distance in pure PyTorch."""
    ua = torch.nn.functional.normalize(seq_a.detach().float(), dim=-1)
    ub = torch.nn.functional.normalize(seq_b.detach().float(), dim=-1)
    cost = (1.0 - torch.matmul(ua, ub.T)).clamp(min=0.0)  # (M, N)
    m_len, n_len = cost.shape

    a = (
        torch.full((m_len,), 1.0 / m_len, device=cost.device)
        if weights_a is None
        else weights_a.detach().float().clamp(min=1e-8)
    )
    b = (
        torch.full((n_len,), 1.0 / n_len, device=cost.device)
        if weights_b is None
        else weights_b.detach().float().clamp(min=1e-8)
    )
    a = a / a.sum()
    b = b / b.sum()

    log_a = torch.log(a)
    log_b = torch.log(b)
    f = torch.zeros_like(log_a)
    g = torch.zeros_like(log_b)
    k_log = -cost / eps

    for _ in range(num_iters):
        f = eps * (log_a - torch.logsumexp(k_log + (g[None, :] / eps), dim=1))
        g = eps * (log_b - torch.logsumexp(k_log + (f[:, None] / eps), dim=0))

    plan = torch.exp((f[:, None] + g[None, :] - cost) / eps)
    return float((plan * cost).sum().item())
