#!/usr/bin/env python3
"""Stage 3 Unified Runner: MOBA2Vec v4, LightGBM-Reg v2, Supervised E2E & D7 Holm-Bonferroni.

Governance (AGENTS.md Rule 5):
- Strictly locked to split_b_cross_patch, eval_split='val', and Patch 7.40 Schema v2 profiles
  ('full_740_v2' or 'pro_740_v2'). Hard-errors on 'test' or Patch 7.41.
- Filters any dev_train_excluded match sharing series_group_id with B_val or B_test.
- Always evaluates B1 in Dual-Mode (Full-Stream AND Event-Tag-Masked side-by-side).
- Fits all scalers, whitening transforms, codebooks, confounder projectors, and probe HPs
  strictly on train / chronological train_tune (zero val leakage).
- Saves immutable outputs (create_output_dir refuses overwrite) including series_scores.npz
  for exact Decision D7 paired series permutation tests with Holm-Bonferroni correction.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from moba2vec.archetypes import (
    B4C_EARLY_K_SECONDS,
    ArchetypeWindow,
    B4AWinProbSample,
    B4BVaepSample,
    B4CTeamfightSample,
    extract_b1_archetypes,
    extract_b4a_winprob_samples,
    extract_b4b_vaep_samples,
    extract_b4c_teamfight_samples,
    sample_b1_gallery,
)
from moba2vec.baselines_neural import FlatSTMAE, FlatSTMAEConfig
from moba2vec.baselines_tabular import (
    extract_confounder_features,
    extract_window_tabular_matrix,
    fit_eval_lgbm_b4b_vaep,
    fit_eval_lgbm_binary,
    fit_pca_retrieval_embeddings,
)
from moba2vec.config import create_output_dir, get_storage_paths, read_json, write_json
from moba2vec.dataset import ShardedMatchStore, SSLSegmentDataset, WindowArrays
from moba2vec.determinism import seed_everything
from moba2vec.metrics import (
    PairedSeriesTestResult,
    average_precision_from_relevances,
    binary_prob_metrics,
    cluster_bootstrap_ci,
    compute_alignment_uniformity,
    compute_rankme,
    fast_binary_auroc,
    fast_macro_auprc,
    holm_bonferroni,
    paired_series_metric_permutation,
    paired_series_permutation_weighted,
    recall_at_k,
)
from moba2vec.model import count_parameters
from moba2vec.model_v4 import MOBA2VecV4, MOBA2VecV4Config
from moba2vec.probes import series_subsample_mask
from moba2vec.readouts import (
    L2_C_GRID_EXPANDED,
    ConfounderProjector,
    VLADTransitionAggregator,
    WhiteningTransform,
    aggregate_phase_gem,
    build_t_sym_embedding,
    combine_b3_representations,
    evaluate_b1_retrieval_with_breakdown,
    evaluate_b3_suite_entry,
    evaluate_b4b_multiscale_linear,
    l2_normalize_rows,
    signed_gem_pool,
    train_eval_b4b_attentive_probe,
)
from moba2vec.retrieval import MatchStyleRecord
from moba2vec.schema import (
    DEFAULT_STRIDE_S,
    DEFAULT_WINDOW_S,
    GLOBAL_INDEX,
    PREHORN_SECONDS,
    apply_event_tag_mask_window,
    apply_t_swap_window,
)
from moba2vec.splits import SplitEntry, load_match_records, load_split_entries
from moba2vec.ssl_v4 import (
    V4TrainConfig,
    build_v4_b1_multiscale_sym,
    build_v4_b4_multiscale,
    evaluate_dino_prototypes,
    extract_v4_window_features,
    fit_transform_v4_b1_unwhitened_pca,
    train_eval_supervised_e2e_v4,
    train_moba2vec_v4,
)
from moba2vec.train import (
    Stage1TrainConfig,
    extract_window_embeddings,
    load_checkpoint_safetensors,
    train_flat_stmae,
)

Stage3Arm = Literal[
    "v4_pro",
    "v4_full740",
    "lgbm_reg_v2",
    "lgbm_rich_v2",
    "flat_stmae_v2",
    "supervised_e2e_v4",
    "v4_finetune",
    "v4_dino_audit",
    "compare_d7",
]
ALLOWED_STAGE3_PROFILES: frozenset[str] = frozenset({"full_740_v2", "pro_740_v2"})


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unversioned"


# ---------------------------------------------------------------------------
# Strict Stage 3 Governance Guards (7.40-Only, Locked Test Protection)
# ---------------------------------------------------------------------------
def enforce_stage3_governance(split_name: str, profile: str, eval_split: str) -> None:
    """Hard guard blocking any accidental access to test splits or Patch 7.41."""
    if split_name != "split_b_cross_patch":
        raise ValueError(
            f"Stage 3 is strictly locked to split_b_cross_patch, got split_name={split_name!r}"
        )
    if eval_split != "val":
        raise PermissionError(
            "Stage 3 must NEVER touch locked test / Patch 7.41; "
            f"eval_split must be 'val', got {eval_split!r}"
        )
    if profile not in ALLOWED_STAGE3_PROFILES:
        allowed = sorted(ALLOWED_STAGE3_PROFILES)
        raise ValueError(
            f"Stage 3 is locked to Patch 7.40 Schema v2 profiles {allowed}, got profile={profile!r}"
        )


def _assert_patch_740_only(entries: Sequence[SplitEntry], label: str) -> None:
    bad = [e["major_patch"] for e in entries if e["major_patch"] != "7.40"]
    if bad:
        raise PermissionError(
            f"Governance violation in {label}: non-7.40 patches found ({sorted(set(bad))})"
        )


def select_v4_ssl_train_match_ids(
    manifest_path: Path,
    store: ShardedMatchStore,
    arm: Literal["v4_pro", "v4_full740"],
) -> tuple[list[int], dict[str, int]]:
    """Build leak-free Patch 7.40 SSL train match list with B_val/B_test series collision guard."""
    manifest = read_json(manifest_path)
    splits = cast(Mapping[str, Mapping[str, list[dict[str, object]]]], manifest["splits"])

    b_val_entries = splits["split_b_cross_patch"]["val"]
    b_test_entries = splits["split_b_cross_patch"]["test"]
    b_val_ids = {int(cast(int, r["match_id"])) for r in b_val_entries}
    b_test_ids = {int(cast(int, r["match_id"])) for r in b_test_entries}
    b_val_series = {str(r["series_group_id"]) for r in b_val_entries}
    b_test_series = {str(r["series_group_id"]) for r in b_test_entries}

    if arm == "v4_pro":
        core_entries = load_split_entries(
            manifest_path, "split_b_cross_patch", "train", stage=3, core_pro_only=True
        )
        _assert_patch_740_only(core_entries, "v4_pro.train")
        mids = sorted(e["match_id"] for e in core_entries if store.has_match(e["match_id"]))
        return mids, {
            "core_pro_train": len(mids),
            "qualifiers_train": 0,
            "excluded_train": 0,
            "dropped_series_collisions": 0,
        }

    # arm == "v4_full740": B_train (all pro tiers incl. qualifiers) + filtered dev_train_excluded
    b_train_all = load_split_entries(
        manifest_path, "split_b_cross_patch", "train", stage=3, core_pro_only=False
    )
    _assert_patch_740_only(b_train_all, "v4_full740.b_train")

    ids: set[int] = set()
    n_core = 0
    n_qual = 0
    for e in b_train_all:
        mid = e["match_id"]
        if not store.has_match(mid):
            continue
        ids.add(mid)
        if e["league_tier"] in ("tier1_lan", "tier2_pro"):
            n_core += 1
        else:
            n_qual += 1

    excl_entries = splits["split_c1_excluded_ssl"]["dev_train_excluded"]
    split_b_raw = cast(Mapping[str, object], manifest["splits"])["split_b_cross_patch"]
    b_train_end_utc = str(cast(Mapping[str, object], split_b_raw).get("train_end_utc", ""))
    n_excl = 0
    n_dropped = 0
    for r in excl_entries:
        mid = int(cast(int, r["match_id"]))
        sgid = str(r["series_group_id"])
        if str(r.get("major_patch", "")) != "7.40":
            raise PermissionError(
                f"Non-7.40 match in split_c1_excluded_ssl.dev_train_excluded: {mid}"
            )
        start_utc = str(r.get("start_time_utc", ""))
        if b_train_end_utc and start_utc and start_utc > b_train_end_utc:
            raise PermissionError(
                f"dev_train_excluded match_id={mid} timestamp {start_utc} > "
                f"B_train cutoff {b_train_end_utc}"
            )
        if mid in b_val_ids or mid in b_test_ids:
            raise PermissionError(f"dev_train_excluded leaks match_id={mid} into B_val/B_test")
        if sgid in b_val_series or sgid in b_test_series:
            n_dropped += 1
            continue
        if store.has_match(mid):
            ids.add(mid)
            n_excl += 1

    if ids & (b_val_ids | b_test_ids):
        raise PermissionError("SSL training match IDs overlap with B_val or B_test")

    return sorted(ids), {
        "core_pro_train": n_core,
        "qualifiers_train": n_qual,
        "excluded_train": n_excl,
        "dropped_series_collisions": n_dropped,
    }


def _split_train_chronological_by_series(
    entries: Sequence[SplitEntry], tune_fraction: float = 0.15
) -> tuple[list[SplitEntry], list[SplitEntry]]:
    """Chronological series-level internal split into (train_fit, train_tune)."""
    ordered = sorted(entries, key=lambda e: (e["start_time_utc"], e["match_id"]))
    series_order: list[str] = []
    seen: set[str] = set()
    for e in ordered:
        sg = e["series_group_id"]
        if sg not in seen:
            seen.add(sg)
            series_order.append(sg)
    if len(series_order) < 2:
        return list(ordered), list(ordered)
    n_tune = max(1, min(len(series_order) - 1, int(round(len(series_order) * tune_fraction))))
    tune_set = set(series_order[-n_tune:])
    tr = [e for e in ordered if e["series_group_id"] not in tune_set]
    tu = [e for e in ordered if e["series_group_id"] in tune_set]
    return tr, tu


def subsample_train_tune_indices(
    train_series: Sequence[str],
    tune_series: Sequence[str],
    label_fraction: float,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Subsample BOTH train_fit and train_tune by label_fraction at the series level.

    Eliminates the 10% train_tune subsidy so a 10% labeled run sees only ~10% of labeled
    series in both train_fit and train_tune (requiring min_series=2 whenever >= 2 tune series).
    """
    if label_fraction >= 0.999:
        return (
            np.arange(len(train_series), dtype=np.int64),
            np.arange(len(tune_series), dtype=np.int64),
        )
    tr_mask = series_subsample_mask(train_series, label_fraction, seed, min_series=2)
    tu_min_series = 2 if len(set(tune_series)) >= 2 else 1
    tu_mask = series_subsample_mask(
        tune_series, label_fraction, seed + 1009, min_series=tu_min_series
    )
    return np.flatnonzero(tr_mask).astype(np.int64), np.flatnonzero(tu_mask).astype(np.int64)


def _parse_subsample_seeds(raw: str) -> list[int]:
    seeds = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not seeds:
        raise ValueError(f"--subsample-seeds must contain at least one integer, got {raw!r}")
    return seeds


def _parse_float_grid(raw: str) -> tuple[float, ...]:
    vals = tuple(float(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not vals:
        raise ValueError(f"Float grid must be non-empty, got {raw!r}")
    return vals


def _aggregate_multidraw_results(
    per_seed_results: Sequence[dict[str, object]],
    subsample_seeds: Sequence[int],
) -> dict[str, object]:
    """Return single-draw result unchanged or mean +/- std across multiple subsample draws."""
    if len(per_seed_results) == 1:
        out_single = dict(per_seed_results[0])
        out_single["subsample_seed"] = int(subsample_seeds[0])
        return out_single

    agg: dict[str, object] = {
        "num_subsample_draws": len(per_seed_results),
        "subsample_seeds": [int(s) for s in subsample_seeds],
    }
    first = per_seed_results[0]
    for k, v in first.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            vals: list[float] = []
            for r in per_seed_results:
                rv = r.get(k)
                if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                    fv = float(rv)
                    if np.isfinite(fv):
                        vals.append(fv)
            if vals:
                agg[k] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals, ddof=0))
    agg["per_seed"] = {str(s): r for s, r in zip(subsample_seeds, per_seed_results, strict=True)}
    return agg


# ---------------------------------------------------------------------------
# Per-Series Score Storage, Raw Predictions & Decision D7 Holm-Bonferroni
# ---------------------------------------------------------------------------
SeriesScoreTuple = (
    tuple[NDArray[np.str_], NDArray[np.float64]]
    | tuple[NDArray[np.str_], NDArray[np.float64], NDArray[np.float64]]
)
RawPredTuple = tuple[NDArray[np.int64], NDArray[np.float64], Sequence[str]]


def aggregate_per_series(
    values: Sequence[float], series_ids: Sequence[str]
) -> tuple[NDArray[np.str_], NDArray[np.float64], NDArray[np.float64]]:
    """Aggregate per-sample/query metric values into sorted (series_ids, means, sample_weights)."""
    if len(values) != len(series_ids) or not values:
        return (
            np.array([], dtype=np.str_),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
        )
    by_s: dict[str, list[float]] = defaultdict(list)
    for v, sgid in zip(values, series_ids, strict=True):
        fv = float(v)
        if not np.isfinite(fv):
            raise ValueError(
                f"Non-finite value ({fv!r}) encountered in aggregate_per_series for series {sgid!r}"
            )
        by_s[str(sgid)].append(fv)
    keys = sorted(by_s.keys())
    means = np.array([float(np.mean(by_s[k])) for k in keys], dtype=np.float64)
    weights = np.array([float(len(by_s[k])) for k in keys], dtype=np.float64)
    return np.array(keys, dtype=np.str_), means, weights


def save_series_scores(path: Path, scores: Mapping[str, SeriesScoreTuple]) -> Path:
    """Save per-series metric arrays (and optional sample weights) to an immutable .npz file."""
    resolved = path.expanduser().resolve()
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing series_scores file: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, NDArray[np.str_] | NDArray[np.float64]] = {}
    for metric_name, entry in scores.items():
        if len(entry) == 3:
            sids, vals, weights = entry
            payload[f"{metric_name}__weights"] = np.asarray(weights, dtype=np.float64)
        else:
            sids, vals = entry
        payload[f"{metric_name}__series_ids"] = np.asarray(sids, dtype=np.str_)
        payload[f"{metric_name}__values"] = np.asarray(vals, dtype=np.float64)
    savez_fn: Callable[..., None] = np.savez_compressed
    savez_fn(resolved, **payload)
    return resolved


def save_raw_predictions(path: Path, raw_preds: Mapping[str, RawPredTuple]) -> Path:
    """Save per-sample predictions (float64) & labels to an immutable raw_predictions.npz file."""
    resolved = path.expanduser().resolve()
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing raw_predictions file: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, NDArray[np.int64] | NDArray[np.float64] | NDArray[np.str_]] = {}
    for key, (y_true, y_pred, sids) in raw_preds.items():
        payload[f"{key}__y_true"] = np.asarray(y_true, dtype=np.int64)
        payload[f"{key}__y_pred"] = np.asarray(y_pred, dtype=np.float64)
        payload[f"{key}__series_ids"] = np.asarray([str(s) for s in sids], dtype=np.str_)
    savez_fn: Callable[..., None] = np.savez_compressed
    savez_fn(resolved, **payload)
    return resolved


def load_raw_predictions(
    path: Path,
) -> dict[str, tuple[NDArray[np.int64], NDArray[np.float64], list[str]]]:
    """Load raw_predictions.npz into {task_key: (y_true, y_pred, series_ids)}."""
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        return {}
    data = np.load(resolved, allow_pickle=False)
    keys = sorted(k.removesuffix("__y_pred") for k in data.files if k.endswith("__y_pred"))
    out: dict[str, tuple[NDArray[np.int64], NDArray[np.float64], list[str]]] = {}
    for k in keys:
        yt = np.asarray(data[f"{k}__y_true"], dtype=np.int64)
        yp = np.asarray(data[f"{k}__y_pred"], dtype=np.float64)
        sids = [str(s) for s in data[f"{k}__series_ids"].tolist()]
        out[k] = (yt, yp, sids)
    return out


METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "b1_full_r5": True,
    "b1_full_map": True,
    "b1_masked_r5": True,
    "b1_masked_map": True,
    "b1_full_pca64_r5": True,
    "b1_full_pca64_map": True,
    "b1_masked_pca64_r5": True,
    "b1_masked_pca64_map": True,
    "b3b_pgem_r5": True,
    "b3b_pgem_map": True,
    "b4a_100_brier": False,
    "b4a_100_nll": False,
    "b4a_100_auroc": True,
    "b4a_10_brier": False,
    "b4a_10_nll": False,
    "b4a_10_auroc": True,
    "b4b_100_obj_brier": False,
    "b4b_100_obj_nll": False,
    "b4b_100_dnw_mse": False,
    "b4b_100_att_obj_brier": False,
    "b4b_100_att_obj_nll": False,
    "b4b_100_att_dnw_mse": False,
    "b4b_10_obj_brier": False,
    "b4b_10_obj_nll": False,
    "b4b_10_dnw_mse": False,
    "b4b_10_att_obj_brier": False,
    "b4b_10_att_obj_nll": False,
    "b4b_10_att_dnw_mse": False,
    "b4c_k0_brier": False,
    "b4c_k0_nll": False,
    "b4c_k3_brier": False,
    "b4c_k3_nll": False,
    "b4c_k5_brier": False,
    "b4c_k5_nll": False,
    "b4b_100_macro_auprc": True,
    "b4b_10_macro_auprc": True,
    "b4b_100_att_macro_auprc": True,
    "b4b_10_att_macro_auprc": True,
    "b4c_k0_auroc": True,
    "b4c_k3_auroc": True,
    "b4c_k5_auroc": True,
}


def metric_higher_is_better(metric_name: str) -> bool:
    """Return True if higher values indicate better performance for a given metric key."""
    if metric_name in METRIC_HIGHER_IS_BETTER:
        return METRIC_HIGHER_IS_BETTER[metric_name]
    low = metric_name.lower()
    if any(tok in low for tok in ("_nll", "_brier", "_mse", "_rmse", "_ece", "loss")):
        return False
    if any(tok in low for tok in ("_r5", "_map", "_auroc", "_auprc", "_ndcg", "_mrr")):
        return True
    raise ValueError(f"Unknown directionality for metric {metric_name!r}")


def load_series_scores_with_weights(
    path: Path,
) -> dict[str, tuple[dict[str, float], dict[str, float], bool]]:
    """Load series_scores.npz into {metric: ({series_id: mean}, {series_id: weight}, has_w)}."""
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"series_scores.npz not found: {resolved}")
    data = np.load(resolved, allow_pickle=False)
    metric_names = sorted(k.removesuffix("__values") for k in data.files if k.endswith("__values"))
    out: dict[str, tuple[dict[str, float], dict[str, float], bool]] = {}
    for m in metric_names:
        sids = [str(s) for s in data[f"{m}__series_ids"].tolist()]
        vals = [float(v) for v in data[f"{m}__values"].tolist()]
        w_key = f"{m}__weights"
        has_w = w_key in data.files
        if has_w:
            ws = [float(w) for w in data[w_key].tolist()]
        else:
            ws = [1.0] * len(sids)
        out[m] = (dict(zip(sids, vals, strict=True)), dict(zip(sids, ws, strict=True)), has_w)
    return out


def load_series_scores(path: Path) -> dict[str, dict[str, float]]:
    """Load series_scores.npz into {metric_name: {series_group_id: mean_value}}."""
    return {m: vals for m, (vals, _, _) in load_series_scores_with_weights(path).items()}


def run_compare_d7(
    baseline_dir: Path,
    candidate_dirs: Sequence[Path],
    *,
    num_permutations: int = 10000,
    rank_num_permutations: int | None = None,
    bootstrap_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, object]:
    """Run sample-weighted + direct rank-metric paired series tests with Holm-Bonferroni (D7).

    When ``raw_predictions.npz`` is present in both baseline and candidate directories, also runs
    exact series-swap :func:`paired_series_metric_permutation` directly for B4a AUROC, B4b Macro
    AUPRC, and B4c AUROC and includes them in the unified Holm-Bonferroni family. Gracefully skips
    rank tests when ``raw_predictions.npz`` is absent (backward-compatible with existing runs).
    """
    base_loaded = load_series_scores_with_weights(baseline_dir / "series_scores.npz")
    base_raw = load_raw_predictions(baseline_dir / "raw_predictions.npz")
    cand_loaded: list[
        tuple[
            str,
            dict[str, tuple[dict[str, float], dict[str, float], bool]],
            dict[str, tuple[NDArray[np.int64], NDArray[np.float64], list[str]]],
        ]
    ] = [
        (
            cdir.name,
            load_series_scores_with_weights(cdir / "series_scores.npz"),
            load_raw_predictions(cdir / "raw_predictions.npz"),
        )
        for cdir in candidate_dirs
    ]

    eff_rank_perms = (
        int(rank_num_permutations) if rank_num_permutations is not None else int(num_permutations)
    )

    # Build (candidate, report_metric_name, higher_is_better, test_result) tuples
    hypotheses: list[tuple[str, str, bool, PairedSeriesTestResult]] = []
    raw_pvals: list[float] = []

    for c_name, c_loaded, c_raw in cand_loaded:
        metric_pairs: list[tuple[str, str, str]] = [
            (m, m, m) for m in sorted(set(base_loaded.keys()) & set(c_loaded.keys()))
        ]
        # Symmetric attentive pairing when one side has AttentiveVAEPProbe and the other does not.
        for pct in ("100", "10"):
            for sub in ("obj_brier", "obj_nll", "dnw_mse"):
                att_key = f"b4b_{pct}_att_{sub}"
                base_key = f"b4b_{pct}_{sub}"
                if att_key in c_loaded and base_key in base_loaded and att_key not in base_loaded:
                    metric_pairs.append((f"b4b_{pct}_att_vs_base_{sub}", base_key, att_key))
                elif att_key in base_loaded and base_key in c_loaded and att_key not in c_loaded:
                    metric_pairs.append((f"b4b_{pct}_base_att_vs_cand_{sub}", att_key, base_key))

        for report_name, b_key, c_key in metric_pairs:
            b_map, b_w, b_has_w = base_loaded[b_key]
            c_map, c_w, c_has_w = c_loaded[c_key]
            if b_has_w != c_has_w:
                raise ValueError(
                    f"Series weight presence mismatch for metric {report_name!r} between "
                    f"{baseline_dir.name} (has_weights={b_has_w}) and "
                    f"{c_name} (has_weights={c_has_w})"
                )
            common = sorted(set(b_map.keys()) & set(c_map.keys()))
            if len(common) < 2:
                continue
            b_vals = [b_map[s] for s in common]
            c_vals = [c_map[s] for s in common]
            b_w_vals = [b_w[s] for s in common]
            c_w_vals = [c_w[s] for s in common]
            if not np.allclose(b_w_vals, c_w_vals, rtol=1e-6, atol=1e-8):
                raise ValueError(
                    f"Per-series sample weights differ for metric {report_name!r} "
                    f"between {baseline_dir.name} and {c_name}"
                )
            higher = metric_higher_is_better(c_key)
            res = paired_series_permutation_weighted(
                b_vals,
                c_vals,
                b_w_vals,
                num_permutations=num_permutations,
                num_resamples=bootstrap_resamples,
                seed=seed,
            )
            hypotheses.append((c_name, report_name, higher, res))
            raw_pvals.append(res.p_value)

        # Direct non-additive rank-metric permutation tests (B4a/B4c AUROC & B4b Macro AUPRC)
        if base_raw and c_raw:
            rank_pairs: list[tuple[str, str, str, Literal["macro_auprc", "auroc"]]] = []
            for rk in sorted(set(base_raw.keys()) & set(c_raw.keys())):
                if rk.startswith("b4b_") and rk.endswith("_obj"):
                    rep = rk.removesuffix("_obj") + "_macro_auprc"
                    rank_pairs.append((rep, rk, rk, "macro_auprc"))
                elif rk.startswith("b4a_"):
                    rank_pairs.append((f"{rk}_auroc", rk, rk, "auroc"))
                elif rk.startswith("b4c_"):
                    rank_pairs.append((f"{rk}_auroc", rk, rk, "auroc"))
            for pct in ("100", "10"):
                att_rk = f"b4b_{pct}_att_obj"
                base_rk = f"b4b_{pct}_obj"
                if att_rk in c_raw and base_rk in base_raw and att_rk not in base_raw:
                    rank_pairs.append(
                        (f"b4b_{pct}_att_vs_base_macro_auprc", base_rk, att_rk, "macro_auprc")
                    )
                elif att_rk in base_raw and base_rk in c_raw and att_rk not in c_raw:
                    rank_pairs.append(
                        (f"b4b_{pct}_base_att_vs_cand_macro_auprc", att_rk, base_rk, "macro_auprc")
                    )

            for report_name, b_rk, c_rk, kind in rank_pairs:
                b_yt, b_yp, b_sids = base_raw[b_rk]
                c_yt, c_yp, c_sids = c_raw[c_rk]
                if (
                    b_yt.shape != c_yt.shape
                    or b_yp.shape != c_yp.shape
                    or b_sids != c_sids
                    or not np.array_equal(b_yt, c_yt)
                ):
                    raise ValueError(
                        f"Misaligned raw predictions for D7 rank test {report_name!r} "
                        f"between {baseline_dir.name} and {c_name}"
                    )
                if len(set(b_sids)) < 2:
                    continue
                metric_fn = fast_macro_auprc if kind == "macro_auprc" else fast_binary_auroc
                res_r = paired_series_metric_permutation(
                    b_yt,
                    b_yp,
                    c_yp,
                    b_sids,
                    metric_fn,
                    num_permutations=eff_rank_perms,
                    num_resamples=bootstrap_resamples,
                    seed=seed,
                )
                if np.isfinite(res_r.delta):
                    hypotheses.append((c_name, report_name, True, res_r))
                    raw_pvals.append(res_r.p_value)

    holm_results = holm_bonferroni(raw_pvals, alpha=alpha)
    comparisons: list[dict[str, object]] = []
    n_sig_imp = 0
    n_sig_reg = 0
    for (c_name, report_name, higher, res), (p_adj, reject) in zip(
        hypotheses, holm_results, strict=True
    ):
        improved = (res.delta > 0.0) if higher else (res.delta < 0.0)
        sig_imp = bool(reject and improved)
        sig_reg = bool(reject and (not improved))
        if sig_imp:
            n_sig_imp += 1
        if sig_reg:
            n_sig_reg += 1
        comparisons.append(
            {
                "candidate": c_name,
                "metric": report_name,
                "higher_is_better": higher,
                "n_common_series": res.n_series,
                "mean_baseline": res.mean_baseline,
                "mean_candidate": res.mean_candidate,
                "delta": res.delta,
                "delta_ci95": [res.ci_low, res.ci_high],
                "improvement": improved,
                "p_raw": res.p_value,
                "p_holm": p_adj,
                "reject_h0": reject,
                "significant_improvement": sig_imp,
                "significant_regression": sig_reg,
            }
        )

    return {
        "baseline": baseline_dir.name,
        "candidates": [c.name for c in candidate_dirs],
        "alpha": alpha,
        "num_permutations": num_permutations,
        "rank_num_permutations": eff_rank_perms,
        "bootstrap_resamples": bootstrap_resamples,
        "num_hypotheses": len(comparisons),
        "num_rejected": sum(1 for row in comparisons if bool(row["reject_h0"])),
        "num_significant_improvements": n_sig_imp,
        "num_significant_regressions": n_sig_reg,
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# Sample Collectors & Per-Query/Sample Scoring Helpers
# ---------------------------------------------------------------------------
def _collect_b1_dense(
    store: ShardedMatchStore,
    entries: Sequence[SplitEntry],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    stride_s: int = DEFAULT_STRIDE_S,
) -> list[ArchetypeWindow]:
    raw: list[ArchetypeWindow] = []
    for e in entries:
        mid = e["match_id"]
        nf = store.match_info(mid)["num_frames"]
        win = store.read_window(mid, 0, nf)
        raw.extend(
            extract_b1_archetypes(
                mid,
                e["series_group_id"],
                win.hero_x,
                win.map_x,
                win.map_mask.astype(np.uint8),
                win.global_x,
                window_s=window_s,
                stride_s=stride_s,
            )
        )
    return raw


def _collect_b1(
    store: ShardedMatchStore,
    entries: Sequence[SplitEntry],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    stride_s: int = DEFAULT_STRIDE_S,
    distractor_ratio: int = 5,
    seed: int = 0,
) -> list[ArchetypeWindow]:
    raw = _collect_b1_dense(store, entries, window_s=window_s, stride_s=stride_s)
    return sample_b1_gallery(raw, distractor_ratio=distractor_ratio, seed=seed)


def _collect_b4a(
    store: ShardedMatchStore, entries: Sequence[SplitEntry], *, window_s: int = DEFAULT_WINDOW_S
) -> list[B4AWinProbSample]:
    out: list[B4AWinProbSample] = []
    for e in entries:
        mid = e["match_id"]
        nf = store.match_info(mid)["num_frames"]
        out.extend(
            extract_b4a_winprob_samples(
                mid, e["series_group_id"], nf, bool(e["radiant_win"]), window_s=window_s
            )
        )
    return out


def _collect_b4b(
    store: ShardedMatchStore,
    entries: Sequence[SplitEntry],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    step_s: int = 30,
) -> list[B4BVaepSample]:
    out: list[B4BVaepSample] = []
    for e in entries:
        mid = e["match_id"]
        nf = store.match_info(mid)["num_frames"]
        win = store.read_window(mid, 0, nf)
        out.extend(
            extract_b4b_vaep_samples(
                mid,
                e["series_group_id"],
                win.hero_x,
                win.global_x,
                window_s=window_s,
                step_s=step_s,
            )
        )
    return out


def _collect_b4c(
    store: ShardedMatchStore, entries: Sequence[SplitEntry], *, window_s: int = DEFAULT_WINDOW_S
) -> list[B4CTeamfightSample]:
    out: list[B4CTeamfightSample] = []
    for e in entries:
        mid = e["match_id"]
        nf = store.match_info(mid)["num_frames"]
        win = store.read_window(mid, 0, nf)
        out.extend(
            extract_b4c_teamfight_samples(
                mid, e["series_group_id"], win.hero_x, win.global_x, window_s=window_s
            )
        )
    return out


def _causal_window_items(
    query_frames: Sequence[tuple[int, int]], window_s: int
) -> list[tuple[int, int]]:
    items: list[tuple[int, int]] = []
    for mid, q_f in query_frames:
        if q_f < window_s - 1:
            raise ValueError(
                f"Non-causal sample: query_frame={q_f} < window_s - 1 ({window_s - 1})"
            )
        items.append((mid, q_f - window_s + 1))
    return items


def _binary_sample_losses(
    y_true: NDArray[np.int64], y_prob: NDArray[np.float64]
) -> tuple[list[float], list[float]]:
    p = np.clip(y_prob.astype(np.float64), 1e-6, 1.0 - 1e-6)
    yt = y_true.astype(np.float64)
    brier = ((p - yt) ** 2).tolist()
    nll = (-(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))).tolist()
    return brier, nll


def _b4b_sample_losses(
    y_obj: NDArray[np.int64],
    p_obj: NDArray[np.float64],
    y_nw: NDArray[np.floating],
    p_nw: NDArray[np.float64],
) -> tuple[list[float], list[float], list[float]]:
    p = np.clip(p_obj.astype(np.float64), 1e-6, 1.0 - 1e-6)
    yt = y_obj.astype(np.float64)
    obj_brier = np.mean((p - yt) ** 2, axis=1).tolist()
    obj_nll = np.mean(-(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)), axis=1).tolist()
    dnw_sqerr = ((p_nw.astype(np.float64) - y_nw.astype(np.float64)) ** 2).tolist()
    return obj_brier, obj_nll, dnw_sqerr


def _record_binary_multidraw(
    series_scores: dict[str, SeriesScoreTuple],
    raw_preds: dict[str, RawPredTuple],
    key_prefix: str,
    y_true: NDArray[np.int64],
    prob_draws: Sequence[NDArray[np.float64]],
    series_ids: Sequence[str],
) -> None:
    """Average binary sample losses across draws and stack raw predictions as (N,) or (D, N)."""
    if not prob_draws:
        return
    brier_rows: list[NDArray[np.float64]] = []
    nll_rows: list[NDArray[np.float64]] = []
    for p in prob_draws:
        br, nl = _binary_sample_losses(y_true, p)
        brier_rows.append(np.asarray(br, dtype=np.float64))
        nll_rows.append(np.asarray(nl, dtype=np.float64))
    mean_br = np.mean(np.stack(brier_rows, axis=0), axis=0)
    mean_nl = np.mean(np.stack(nll_rows, axis=0), axis=0)
    series_scores[f"{key_prefix}_brier"] = aggregate_per_series(mean_br.tolist(), series_ids)
    series_scores[f"{key_prefix}_nll"] = aggregate_per_series(mean_nl.tolist(), series_ids)
    stacked = (
        np.asarray(prob_draws[0], dtype=np.float64)
        if len(prob_draws) == 1
        else np.stack([np.asarray(p, dtype=np.float64) for p in prob_draws], axis=0)
    )
    raw_preds[key_prefix] = (y_true, stacked, series_ids)


def _record_b4b_multidraw(
    series_scores: dict[str, SeriesScoreTuple],
    raw_preds: dict[str, RawPredTuple],
    key_prefix: str,
    y_obj: NDArray[np.int64],
    obj_prob_draws: Sequence[NDArray[np.float64]],
    y_nw: NDArray[np.floating],
    nw_pred_draws: Sequence[NDArray[np.float64]],
    series_ids: Sequence[str],
) -> None:
    """Average B4b sample losses across draws and stack obj probs as (N, 8) or (D, N, 8)."""
    if not obj_prob_draws or len(obj_prob_draws) != len(nw_pred_draws):
        return
    ob_rows: list[NDArray[np.float64]] = []
    onl_rows: list[NDArray[np.float64]] = []
    sq_rows: list[NDArray[np.float64]] = []
    for p_obj, p_nw in zip(obj_prob_draws, nw_pred_draws, strict=True):
        ob, onl, sq = _b4b_sample_losses(y_obj, p_obj, y_nw, p_nw)
        ob_rows.append(np.asarray(ob, dtype=np.float64))
        onl_rows.append(np.asarray(onl, dtype=np.float64))
        sq_rows.append(np.asarray(sq, dtype=np.float64))
    mean_ob = np.mean(np.stack(ob_rows, axis=0), axis=0)
    mean_onl = np.mean(np.stack(onl_rows, axis=0), axis=0)
    mean_sq = np.mean(np.stack(sq_rows, axis=0), axis=0)
    series_scores[f"{key_prefix}_obj_brier"] = aggregate_per_series(mean_ob.tolist(), series_ids)
    series_scores[f"{key_prefix}_obj_nll"] = aggregate_per_series(mean_onl.tolist(), series_ids)
    series_scores[f"{key_prefix}_dnw_mse"] = aggregate_per_series(mean_sq.tolist(), series_ids)
    stacked = (
        np.asarray(obj_prob_draws[0], dtype=np.float64)
        if len(obj_prob_draws) == 1
        else np.stack([np.asarray(p, dtype=np.float64) for p in obj_prob_draws], axis=0)
    )
    raw_preds[f"{key_prefix}_obj"] = (y_obj, stacked, series_ids)


def _b1_per_query_scores(
    embeddings: NDArray[np.floating],
    windows: Sequence[ArchetypeWindow],
    *,
    chunk_size: int = 128,
) -> tuple[list[float], list[float], list[str]]:
    """Compute per-query (R@5, AP, series_group_id) for D7 paired permutation tests."""
    n = len(windows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_t = F.normalize(torch.from_numpy(np.asarray(embeddings, dtype=np.float32)).to(device), dim=-1)

    series_vocab: dict[str, int] = {}
    s_ids: list[int] = []
    for w in windows:
        sid = series_vocab.get(w.series_group_id)
        if sid is None:
            sid = len(series_vocab)
            series_vocab[w.series_group_id] = sid
        s_ids.append(sid)

    match_t = torch.tensor([w.match_id for w in windows], dtype=torch.int64, device=device)
    series_t = torch.tensor(s_ids, dtype=torch.int64, device=device)
    arch_t = torch.tensor([w.archetype_id for w in windows], dtype=torch.int64, device=device)
    q_indices = [i for i, w in enumerate(windows) if w.archetype != "neutral"]
    ranks_t = torch.arange(1, n + 1, device=device, dtype=torch.float32).unsqueeze(0)

    r5_vals: list[float] = []
    ap_vals: list[float] = []
    q_series: list[str] = []

    with torch.inference_mode():
        for c0 in range(0, len(q_indices), chunk_size):
            chunk = q_indices[c0 : c0 + chunk_size]
            cq = torch.tensor(chunk, dtype=torch.long, device=device)
            sim = torch.matmul(q_t[cq], q_t.T)
            invalid = (match_t[cq, None] == match_t[None, :]) | (
                series_t[cq, None] == series_t[None, :]
            )
            sim.masked_fill_(invalid, -1e9)
            order = torch.argsort(sim, dim=1, descending=True, stable=True)
            ord_invalid = invalid.gather(1, order)
            sa = (arch_t[order] == arch_t[cq, None]) & (~ord_invalid)
            pos_cnt = sa.sum(dim=1)
            has_pos = pos_cnt > 0
            if not bool(has_pos.any().item()):
                continue
            first_rank = sa.to(torch.int8).argmax(dim=1) + 1
            r5_c = (first_rank <= 5).float().cpu().tolist()
            sa_f = sa.float()
            ap_c = (
                (
                    ((sa_f.cumsum(dim=1) / ranks_t) * sa_f).sum(dim=1)
                    / pos_cnt.float().clamp(min=1.0)
                )
                .cpu()
                .tolist()
            )
            hp_l = has_pos.cpu().tolist()
            for li, qi in enumerate(chunk):
                if hp_l[li]:
                    r5_vals.append(float(r5_c[li]))
                    ap_vals.append(float(ap_c[li]))
                    q_series.append(windows[qi].series_group_id)

    return r5_vals, ap_vals, q_series


def _b3b_per_query_scores(
    embs: NDArray[np.floating],
    records: Sequence[MatchStyleRecord],
    *,
    stationary_window_days: float = 45.0,
    max_draft_jaccard: float = 0.20,
    max_duration_diff_s: int = 300,
) -> tuple[list[float], list[float], list[str]]:
    emb_n = l2_normalize_rows(embs)
    sim = (emb_n @ emb_n.T).astype(np.float64)
    r5_vals: list[float] = []
    ap_vals: list[float] = []
    q_series: list[str] = []

    for qi, qr in enumerate(records):
        if qr.team_id <= 0:
            continue
        cands: list[int] = []
        for gj, gr in enumerate(records):
            if (
                gr.team_id <= 0
                or gr.match_id == qr.match_id
                or gr.series_group_id == qr.series_group_id
            ):
                continue
            if abs(gr.start_ts_days - qr.start_ts_days) > stationary_window_days:
                continue
            if gr.won != qr.won or abs(gr.duration_s - qr.duration_s) > max_duration_diff_s:
                continue
            union = len(qr.hero_ids | gr.hero_ids)
            jacc = float(len(qr.hero_ids & gr.hero_ids)) / float(union) if union > 0 else 0.0
            if jacc > max_draft_jaccard:
                continue
            cands.append(gj)
        if not cands:
            continue
        cand_idx = np.array(cands, dtype=np.int64)
        order = cand_idx[np.argsort(-sim[qi, cand_idx], kind="mergesort")]
        rels = [1.0 if records[gj].team_id == qr.team_id else 0.0 for gj in order.tolist()]
        if not any(r > 0.0 for r in rels):
            continue
        r5_vals.append(recall_at_k(rels, 5))
        ap_vals.append(average_precision_from_relevances(rels))
        q_series.append(qr.series_group_id)
    return r5_vals, ap_vals, q_series


def _fit_eval_binary_linear_with_preds(
    x_train: NDArray[np.floating],
    y_train: NDArray[np.int64],
    train_series: Sequence[str],
    x_tune: NDArray[np.floating],
    y_tune: NDArray[np.int64],
    x_eval: NDArray[np.floating],
    y_eval: NDArray[np.int64],
    eval_series: Sequence[str],
    *,
    label_fraction: float = 1.0,
    seed: int = 0,
    bootstrap_resamples: int = 2000,
    out_preds: dict[str, NDArray[np.float64]] | None = None,
) -> dict[str, object]:
    mask = series_subsample_mask(train_series, label_fraction, seed)
    x_tr = np.asarray(x_train, dtype=np.float64)[mask]
    y_tr = np.asarray(y_train, dtype=np.int64)[mask]
    if np.unique(y_tr).size < 2:
        return {"skipped_single_class": True, "label_fraction": label_fraction}

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_tu_s = scaler.transform(np.asarray(x_tune, dtype=np.float64))
    x_ev_s = scaler.transform(np.asarray(x_eval, dtype=np.float64))

    c_grid = sorted(float(c) for c in L2_C_GRID_EXPANDED)
    best_c = c_grid[0]
    best_nll = float("inf")
    best_clf: LogisticRegression | None = None
    clf = LogisticRegression(C=c_grid[0], max_iter=500, random_state=seed, warm_start=True)
    for c_val in c_grid:
        clf.set_params(C=c_val)
        clf.fit(x_tr_s, y_tr)
        tu_p = np.asarray(clf.predict_proba(x_tu_s)[:, 1], dtype=np.float64)
        tu_nll = binary_prob_metrics(y_tune, tu_p)["log_loss"]
        if tu_nll < best_nll:
            best_nll = tu_nll
            best_c = c_val
            best_clf = copy.deepcopy(clf)

    assert best_clf is not None
    ev_p = np.asarray(best_clf.predict_proba(x_ev_s)[:, 1], dtype=np.float64)
    if out_preds is not None:
        out_preds["eval_probs"] = ev_p
    metrics = binary_prob_metrics(y_eval, ev_p)
    brier_ci = cluster_bootstrap_ci(
        ((ev_p - y_eval.astype(np.float64)) ** 2).tolist(),
        eval_series,
        num_resamples=bootstrap_resamples,
        seed=seed,
    )
    return {
        "label_fraction": label_fraction,
        "best_c": best_c,
        "n_train": int(x_tr.shape[0]),
        "n_eval": int(y_eval.size),
        **metrics,
        "brier_ci95": [brier_ci.ci_low, brier_ci.ci_high],
    }


# ---------------------------------------------------------------------------
# Arm Runners: MOBA2Vec v4, LightGBM-Reg v2, Supervised E2E v4
# ---------------------------------------------------------------------------
def _eval_v4_model(
    model: MOBA2VecV4,
    store: ShardedMatchStore,
    train_avail: Sequence[SplitEntry],
    tr_fit_entries: Sequence[SplitEntry],
    tr_tune_entries: Sequence[SplitEntry],
    val_avail: Sequence[SplitEntry],
    matches_csv: Path,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_b1_train_windows: int,
    bootstrap_resamples: int,
    seed: int,
    subsample_seeds: Sequence[int] = (0,),
    run_attentive_probe: bool = True,
    attentive_epochs: int = 20,
) -> tuple[dict[str, object], dict[str, SeriesScoreTuple], dict[str, RawPredTuple]]:
    """Run B1 Dual-Mode, B4a, B4b (linear + attentive), B4c, and B3 (pure r_own) on MOBA2VecV4."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    series_scores: dict[str, SeriesScoreTuple] = {}
    raw_preds: dict[str, RawPredTuple] = {}

    # ---------------- B1 Dual-Mode (Full-Stream + Event-Tag-Masked) ----------------
    b1_tr = _collect_b1(store, train_avail, seed=seed)
    b1_va = _collect_b1(store, val_avail, seed=seed + 2)
    if len(b1_tr) > max_b1_train_windows:
        rng = np.random.default_rng(seed)
        sel = sorted(rng.choice(len(b1_tr), size=max_b1_train_windows, replace=False).tolist())
        b1_tr_fit = [b1_tr[i] for i in sel]
    else:
        b1_tr_fit = b1_tr

    tr_b1_items = [(w.match_id, w.start_frame) for w in b1_tr_fit]
    va_b1_items = [(w.match_id, w.start_frame) for w in b1_va]

    b1_results: dict[str, object] = {}
    eval_val_rankme: float = 0.0
    for mask_tags, mode_key in ((False, "full_stream"), (True, "event_tag_masked")):
        tr_f = extract_v4_window_features(
            model,
            store,
            tr_b1_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            mask_event_tags=mask_tags,
            num_workers=num_workers,
        )
        va_f = extract_v4_window_features(
            model,
            store,
            va_b1_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            mask_event_tags=mask_tags,
            num_workers=num_workers,
        )
        if not mask_tags and va_f.z_full.shape[0] >= 2:
            eval_val_rankme = compute_rankme(va_f.z_full)
        # Native T_180-invariant z_sym + soft-whitened + multi-scale + unwhitened PCA64
        sw_z = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(tr_f.z_sym)
        va_z_sw = sw_z.transform(va_f.z_sym)

        tr_ms = build_v4_b1_multiscale_sym(tr_f)
        va_ms = build_v4_b1_multiscale_sym(va_f)
        sw_ms = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(tr_ms)
        va_ms_sw = sw_ms.transform(va_ms)

        unw_pca = fit_transform_v4_b1_unwhitened_pca(tr_f, va_f, n_components=64)

        b1_results[mode_key] = {
            "native_z_sym": evaluate_b1_retrieval_with_breakdown(
                va_f.z_sym,
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "native_z_sym_soft_whiten": evaluate_b1_retrieval_with_breakdown(
                va_z_sw,
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "multiscale_z_sym_soft_whiten": evaluate_b1_retrieval_with_breakdown(
                va_ms_sw,
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "z_sym_pca64": evaluate_b1_retrieval_with_breakdown(
                unw_pca["z_sym_pca64"],
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "z_sym_absdiff_pca64": evaluate_b1_retrieval_with_breakdown(
                unw_pca["z_sym_absdiff_pca64"],
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
        }
        r5_q, ap_q, qs = _b1_per_query_scores(va_ms_sw, b1_va)
        tag = "b1_masked" if mask_tags else "b1_full"
        series_scores[f"{tag}_r5"] = aggregate_per_series(r5_q, qs)
        series_scores[f"{tag}_map"] = aggregate_per_series(ap_q, qs)
        r5_pca, ap_pca, qs_pca = _b1_per_query_scores(unw_pca["z_sym_absdiff_pca64"], b1_va)
        series_scores[f"{tag}_pca64_r5"] = aggregate_per_series(r5_pca, qs_pca)
        series_scores[f"{tag}_pca64_map"] = aggregate_per_series(ap_pca, qs_pca)

    # ---------------- B4a In-Match Win Probability (100% & 10%, causal) ----------------
    b4a_tr = _collect_b4a(store, tr_fit_entries)
    b4a_tu = _collect_b4a(store, tr_tune_entries)
    b4a_va = _collect_b4a(store, val_avail)

    f4a_tr = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4a_tr], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    f4a_tu = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4a_tu], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    f4a_va = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4a_va], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    x4a_tr = build_v4_b4_multiscale(f4a_tr)
    x4a_tu = build_v4_b4_multiscale(f4a_tu)
    x4a_va = build_v4_b4_multiscale(f4a_va)
    y4a_tr = np.array([s.radiant_win for s in b4a_tr], dtype=np.int64)
    y4a_tu = np.array([s.radiant_win for s in b4a_tu], dtype=np.int64)
    y4a_va = np.array([s.radiant_win for s in b4a_va], dtype=np.int64)
    s4a_tr = [s.series_group_id for s in b4a_tr]
    s4a_tu = [s.series_group_id for s in b4a_tu]
    s4a_va = [s.series_group_id for s in b4a_va]

    b4a_res: dict[str, object] = {}
    for frac, key in ((1.0, "frac_100"), (0.10, "frac_10")):
        pct = "100" if frac >= 0.99 else "10"
        draw_seeds = [seed] if frac >= 0.99 else list(subsample_seeds)
        draw_rows: list[dict[str, object]] = []
        prob_draws_4a: list[NDArray[np.float64]] = []
        for sub_seed in draw_seeds:
            tr_idx, tu_idx = subsample_train_tune_indices(s4a_tr, s4a_tu, frac, sub_seed)
            preds: dict[str, NDArray[np.float64]] = {}
            row = _fit_eval_binary_linear_with_preds(
                x4a_tr[tr_idx],
                y4a_tr[tr_idx],
                [s4a_tr[i] for i in tr_idx.tolist()],
                x4a_tu[tu_idx],
                y4a_tu[tu_idx],
                x4a_va,
                y4a_va,
                s4a_va,
                label_fraction=1.0,
                seed=sub_seed,
                bootstrap_resamples=bootstrap_resamples,
                out_preds=preds,
            )
            row["label_fraction"] = frac
            row["n_tune"] = int(tu_idx.size)
            draw_rows.append(row)
            if "eval_probs" in preds:
                prob_draws_4a.append(preds["eval_probs"])
        _record_binary_multidraw(
            series_scores, raw_preds, f"b4a_{pct}", y4a_va, prob_draws_4a, s4a_va
        )
        b4a_res[key] = _aggregate_multidraw_results(draw_rows, draw_seeds)

    # ---------------- B4b Short-Horizon VAEP (100% & 10%, linear + attentive) ----------------
    b4b_tr = _collect_b4b(store, tr_fit_entries)
    b4b_tu = _collect_b4b(store, tr_tune_entries)
    b4b_va = _collect_b4b(store, val_avail)

    f4b_tr = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4b_tr], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        return_sequences=run_attentive_probe,
        num_workers=num_workers,
    )
    f4b_tu = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4b_tu], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        return_sequences=run_attentive_probe,
        num_workers=num_workers,
    )
    f4b_va = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4b_va], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        return_sequences=run_attentive_probe,
        num_workers=num_workers,
    )
    x4b_tr = build_v4_b4_multiscale(f4b_tr)
    x4b_tu = build_v4_b4_multiscale(f4b_tu)
    x4b_va = build_v4_b4_multiscale(f4b_va)
    y4b_obj_tr = np.array([s.objective_labels for s in b4b_tr], dtype=np.int64)
    y4b_obj_tu = np.array([s.objective_labels for s in b4b_tu], dtype=np.int64)
    y4b_obj_va = np.array([s.objective_labels for s in b4b_va], dtype=np.int64)
    y4b_nw_tr = np.array([s.delta_nw_60s for s in b4b_tr], dtype=np.float32)
    y4b_nw_tu = np.array([s.delta_nw_60s for s in b4b_tu], dtype=np.float32)
    y4b_nw_va = np.array([s.delta_nw_60s for s in b4b_va], dtype=np.float32)
    s4b_tr = [s.series_group_id for s in b4b_tr]
    s4b_tu = [s.series_group_id for s in b4b_tu]
    s4b_va = [s.series_group_id for s in b4b_va]

    b4b_res: dict[str, object] = {}
    for frac, key in ((1.0, "frac_100"), (0.10, "frac_10")):
        pct = "100" if frac >= 0.99 else "10"
        draw_seeds = [seed] if frac >= 0.99 else list(subsample_seeds)
        lin_draws: list[dict[str, object]] = []
        att_draws: list[dict[str, object]] = []
        lin_obj_draws: list[NDArray[np.float64]] = []
        lin_nw_draws: list[NDArray[np.float64]] = []
        att_obj_draws: list[NDArray[np.float64]] = []
        att_nw_draws: list[NDArray[np.float64]] = []
        for sub_seed in draw_seeds:
            tr_idx, tu_idx = subsample_train_tune_indices(s4b_tr, s4b_tu, frac, sub_seed)
            s_tr_sub = [s4b_tr[i] for i in tr_idx.tolist()]
            lin_preds: dict[str, NDArray[np.float64]] = {}
            lin_m = evaluate_b4b_multiscale_linear(
                x4b_tr[tr_idx],
                y4b_obj_tr[tr_idx],
                y4b_nw_tr[tr_idx],
                s_tr_sub,
                x4b_tu[tu_idx],
                y4b_obj_tu[tu_idx],
                y4b_nw_tu[tu_idx],
                x4b_va,
                y4b_obj_va,
                y4b_nw_va,
                s4b_va,
                label_fraction=1.0,
                seed=sub_seed,
                bootstrap_resamples=bootstrap_resamples,
                out_preds=lin_preds,
            )
            lin_m["label_fraction"] = frac
            lin_m["n_tune"] = int(tu_idx.size)
            lin_draws.append(lin_m)
            if "eval_obj_probs" in lin_preds and "eval_nw_pred" in lin_preds:
                lin_obj_draws.append(lin_preds["eval_obj_probs"])
                lin_nw_draws.append(lin_preds["eval_nw_pred"])

            if (
                run_attentive_probe
                and f4b_tr.seq_u is not None
                and f4b_tr.frame_f is not None
                and f4b_tu.seq_u is not None
                and f4b_tu.frame_f is not None
                and f4b_va.seq_u is not None
                and f4b_va.frame_f is not None
            ):
                att_preds: dict[str, NDArray[np.float64]] = {}
                att_m = train_eval_b4b_attentive_probe(
                    f4b_tr.seq_u[tr_idx],
                    f4b_tr.frame_f[tr_idx],
                    y4b_obj_tr[tr_idx],
                    y4b_nw_tr[tr_idx],
                    s_tr_sub,
                    f4b_tu.seq_u[tu_idx],
                    f4b_tu.frame_f[tu_idx],
                    y4b_obj_tu[tu_idx],
                    y4b_nw_tu[tu_idx],
                    f4b_va.seq_u,
                    f4b_va.frame_f,
                    y4b_obj_va,
                    y4b_nw_va,
                    s4b_va,
                    label_fraction=1.0,
                    device=device,
                    epochs=attentive_epochs,
                    seed=sub_seed,
                    bootstrap_resamples=bootstrap_resamples,
                    out_preds=att_preds,
                )
                att_m["label_fraction"] = frac
                att_m["n_tune"] = int(tu_idx.size)
                att_draws.append(att_m)
                if "eval_obj_probs" in att_preds and "eval_nw_pred" in att_preds:
                    att_obj_draws.append(att_preds["eval_obj_probs"])
                    att_nw_draws.append(att_preds["eval_nw_pred"])

        _record_b4b_multidraw(
            series_scores,
            raw_preds,
            f"b4b_{pct}",
            y4b_obj_va,
            lin_obj_draws,
            y4b_nw_va,
            lin_nw_draws,
            s4b_va,
        )
        _record_b4b_multidraw(
            series_scores,
            raw_preds,
            f"b4b_{pct}_att",
            y4b_obj_va,
            att_obj_draws,
            y4b_nw_va,
            att_nw_draws,
            s4b_va,
        )
        entry_b4b: dict[str, object] = {
            "multiscale_linear": _aggregate_multidraw_results(lin_draws, draw_seeds)
        }
        if att_draws:
            entry_b4b["attentive_vaep_probe"] = _aggregate_multidraw_results(att_draws, draw_seeds)
        b4b_res[key] = entry_b4b

    del f4b_tr, f4b_tu, f4b_va
    gc.collect()

    # ---------------- B4c Early Teamfight Outcome (k=0, 3, 5s) ----------------
    b4c_tr = _collect_b4c(store, tr_fit_entries)
    b4c_tu = _collect_b4c(store, tr_tune_entries)
    b4c_va = _collect_b4c(store, val_avail)
    f4c_tr = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4c_tr], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    f4c_tu = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4c_tu], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    f4c_va = extract_v4_window_features(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4c_va], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    x4c_tr_all = build_v4_b4_multiscale(f4c_tr)
    x4c_tu_all = build_v4_b4_multiscale(f4c_tu)
    x4c_va_all = build_v4_b4_multiscale(f4c_va)

    b4c_res: dict[str, object] = {}
    for k_s in B4C_EARLY_K_SECONDS:
        tr_i = [i for i, s in enumerate(b4c_tr) if s.k_seconds == k_s]
        tu_i = [i for i, s in enumerate(b4c_tu) if s.k_seconds == k_s]
        va_i = [i for i, s in enumerate(b4c_va) if s.k_seconds == k_s]
        if not tr_i or not tu_i or not va_i:
            continue
        y_tr_k = np.array([b4c_tr[i].radiant_won_fight for i in tr_i], dtype=np.int64)
        y_tu_k = np.array([b4c_tu[i].radiant_won_fight for i in tu_i], dtype=np.int64)
        y_va_k = np.array([b4c_va[i].radiant_won_fight for i in va_i], dtype=np.int64)
        s_tr_k = [b4c_tr[i].series_group_id for i in tr_i]
        s_va_k = [b4c_va[i].series_group_id for i in va_i]
        preds_k: dict[str, NDArray[np.float64]] = {}
        b4c_res[f"k_{k_s}s"] = _fit_eval_binary_linear_with_preds(
            x4c_tr_all[tr_i],
            y_tr_k,
            s_tr_k,
            x4c_tu_all[tu_i],
            y_tu_k,
            x4c_va_all[va_i],
            y_va_k,
            s_va_k,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            out_preds=preds_k,
        )
        if "eval_probs" in preds_k:
            br, nl = _binary_sample_losses(y_va_k, preds_k["eval_probs"])
            series_scores[f"b4c_k{k_s}_brier"] = aggregate_per_series(br, s_va_k)
            series_scores[f"b4c_k{k_s}_nll"] = aggregate_per_series(nl, s_va_k)
            raw_preds[f"b4c_k{k_s}"] = (y_va_k, preds_k["eval_probs"], s_va_k)

    # ---------------- B3 Team Fingerprinting (Single-Pass Pure Own-Team r_own) ----------------
    b3_res = _eval_v4_b3(
        model,
        store,
        train_avail,
        val_avail,
        matches_csv,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        series_scores=series_scores,
    )

    return (
        {
            "eval_val_rankme": eval_val_rankme,
            "b1_dual_mode": b1_results,
            "b4a_win_probability": b4a_res,
            "b4b_short_horizon_vaep": b4b_res,
            "b4c_early_teamfight": b4c_res,
            "b3_team_fingerprinting": b3_res,
        },
        series_scores,
        raw_preds,
    )


def _eval_v4_b3(
    model: MOBA2VecV4,
    store: ShardedMatchStore,
    train_entries: Sequence[SplitEntry],
    val_entries: Sequence[SplitEntry],
    matches_csv: Path,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    bootstrap_resamples: int,
    seed: int,
    series_scores: dict[str, SeriesScoreTuple],
) -> dict[str, object]:
    """Extract pure own-team r_own(t) (Radiant & Dire in 1 pass) and run B3 + confounders + CKA."""
    rec_by_mid = {r.match_id: r for r in load_match_records(matches_csv)}

    def _extract_part(
        entries: Sequence[SplitEntry],
    ) -> tuple[
        list[NDArray[np.float32]],
        list[NDArray[np.float32]],
        list[MatchStyleRecord],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        all_items: list[tuple[int, int]] = []
        slices: list[tuple[SplitEntry, int, int, list[int]]] = []
        for e in entries:
            mid = e["match_id"]
            nf = store.match_info(mid)["num_frames"]
            starts = list(
                range(
                    PREHORN_SECONDS,
                    max(PREHORN_SECONDS + 1, nf - DEFAULT_WINDOW_S + 1),
                    DEFAULT_STRIDE_S,
                )
            )
            if not starts:
                starts = [max(0, nf - DEFAULT_WINDOW_S)]
            s0 = len(all_items)
            all_items.extend((mid, sf) for sf in starts)
            slices.append((e, s0, len(all_items), starts))

        # Single forward pass extracts BOTH r_own_mean (Radiant) AND r_dir_mean (Dire)!
        feats = extract_v4_window_features(
            model,
            store,
            all_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            team_only=True,
            num_workers=num_workers,
        )

        clouds: list[NDArray[np.float32]] = []
        times_l: list[NDArray[np.float32]] = []
        recs: list[MatchStyleRecord] = []
        drafts: list[NDArray[np.float32]] = []
        econs: list[NDArray[np.float32]] = []
        durs: list[NDArray[np.float32]] = []
        end_econs: list[NDArray[np.float32]] = []

        for e, s0, s1, starts in slices:
            mid = e["match_id"]
            meta = store.match_info(mid)
            nf = meta["num_frames"]
            hids = meta["hero_ids"]
            mr = rec_by_mid[mid]
            start_days = float(mr.start_time_utc.timestamp()) / 86400.0
            times_s = np.array([float(sf - PREHORN_SECONDS) for sf in starts], dtype=np.float32)

            mid_start = max(0, (nf // 2) - (DEFAULT_WINDOW_S // 2))
            w_mid = store.read_window(mid, mid_start, DEFAULT_WINDOW_S)
            hx_sw, mx_sw, ex_sw, gx_sw = apply_t_swap_window(
                w_mid.hero_x, w_mid.map_x, w_mid.edges_cl, w_mid.global_x
            )
            w_mid_swap = WindowArrays(
                hero_x=hx_sw.astype(np.float32),
                map_x=mx_sw.astype(np.float32),
                map_mask=w_mid.map_mask,
                edges_cl=ex_sw.astype(np.float32),
                global_x=gx_sw.astype(np.float32),
            )
            w_end = store.read_window(mid, max(0, nf - DEFAULT_WINDOW_S), DEFAULT_WINDOW_S)
            end_dnw = float(w_end.global_x[-1, GLOBAL_INDEX["diff_net_worth"]])

            for persp, r_src, w_p in (
                (0, feats.r_own_mean, w_mid),
                (1, feats.r_dir_mean, w_mid_swap),
            ):
                clouds.append(r_src[s0:s1].copy())
                times_l.append(times_s)
                h_ord = hids if persp == 0 else (hids[5:10] + hids[:5])
                drafts.append(extract_confounder_features(w_p, h_ord, "draft_only"))
                econs.append(extract_confounder_features(w_p, h_ord, "economy_only"))
                durs.append(extract_confounder_features(w_p, h_ord, "duration_score"))
                end_econs.append(
                    np.array(
                        [end_dnw * (1.0 if persp == 0 else -1.0), float(mr.duration_s) / 3600.0],
                        dtype=np.float32,
                    )
                )
                recs.append(
                    MatchStyleRecord(
                        match_id=mid,
                        series_group_id=e["series_group_id"],
                        team_id=mr.radiant_team_id if persp == 0 else mr.dire_team_id,
                        start_ts_days=start_days,
                        duration_s=mr.duration_s,
                        won=bool(e["radiant_win"]) if persp == 0 else not bool(e["radiant_win"]),
                        hero_ids=frozenset(int(x) for x in h_ord[:5]),
                    )
                )

        return (
            clouds,
            times_l,
            recs,
            np.stack(drafts, axis=0),
            np.stack(econs, axis=0),
            np.stack(durs, axis=0),
            np.stack(end_econs, axis=0),
        )

    tr_c, tr_t, _, tr_d, tr_e, tr_dur, tr_ee = _extract_part(train_entries)
    va_c, va_t, va_recs, va_d, va_e, va_dur, va_ee = _extract_part(val_entries)
    tr_conf = np.concatenate([tr_e, tr_ee, tr_dur, tr_d], axis=1)

    va_mean = np.stack([c.mean(axis=0) for c in va_c], axis=0)
    va_gem = np.stack([signed_gem_pool(c, p=3.0) for c in va_c], axis=0)
    tr_pgem = np.stack(
        [aggregate_phase_gem(c, t, p=3.0) for c, t in zip(tr_c, tr_t, strict=True)], axis=0
    )
    va_pgem = np.stack(
        [aggregate_phase_gem(c, t, p=3.0) for c, t in zip(va_c, va_t, strict=True)], axis=0
    )

    proj_pg = ConfounderProjector(ridge_alpha=None, max_proj_dims=32, scale_binary=False).fit(
        tr_pgem, tr_conf
    )
    va_pgem_cp = proj_pg.transform(va_pgem)

    def _eval_row(embs: NDArray[np.float32]) -> dict[str, object]:
        return evaluate_b3_suite_entry(
            embs,
            va_recs,
            draft_embeddings=va_d,
            economy_embeddings=va_e,
            extra_cka_matrices={
                "linear_cka_vs_duration_score": va_dur,
                "linear_cka_vs_end_econ_2d": va_ee,
            },
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )

    aggs: dict[str, object] = {
        "confounder_draft_only": _eval_row(va_d),
        "confounder_economy_only": _eval_row(va_e),
        "confounder_duration_score": _eval_row(va_dur),
        "r_own_mean_pool": _eval_row(va_mean),
        "r_own_signed_gem_p3": _eval_row(va_gem),
        "r_own_phase_gem_p3": _eval_row(va_pgem),
        "r_own_conf_projected_phase_gem_p3": _eval_row(va_pgem_cp),
    }

    r5_b3, ap_b3, s_b3 = _b3b_per_query_scores(va_pgem, va_recs)
    if s_b3:
        series_scores["b3b_pgem_r5"] = aggregate_per_series(r5_b3, s_b3)
        series_scores["b3b_pgem_map"] = aggregate_per_series(ap_b3, s_b3)

    for k_c in (32, 64):
        agg = VLADTransitionAggregator(n_clusters=k_c, seed=seed).fit(tr_c)
        tr_vl, tr_tr = agg.transform_all(tr_c)
        va_vl, va_tr = agg.transform_all(va_c)
        tr_comb = combine_b3_representations([proj_pg.transform(tr_pgem), tr_vl, tr_tr])
        va_comb = combine_b3_representations([va_pgem_cp, va_vl, va_tr])
        proj_c = ConfounderProjector(ridge_alpha=None, max_proj_dims=32, scale_binary=False).fit(
            tr_comb, tr_conf
        )
        aggs[f"r_own_vlad_k{k_c}"] = _eval_row(va_vl)
        aggs[f"r_own_combined_k{k_c}"] = _eval_row(va_comb)
        aggs[f"r_own_conf_projected_combined_k{k_c}"] = _eval_row(proj_c.transform(va_comb))

    return {
        "representation": "pure_own_team_r_own",
        "n_train_team_matches": len(tr_c),
        "n_val_team_matches": len(va_c),
        "aggregators": aggs,
    }


def _resolve_v4_checkpoint_path(ckpt: Path, *, eval_ema: bool) -> tuple[Path, str]:
    """Resolve a .safetensors file or checkpoint directory honoring --eval-ema."""
    resolved = ckpt.expanduser().resolve()
    if resolved.is_dir():
        fname = "stage1_ema_target.safetensors" if eval_ema else "stage1_online.safetensors"
        target = resolved / fname
        if not target.exists():
            raise FileNotFoundError(f"Expected checkpoint file not found: {target}")
        return target, ("ema" if eval_ema else "online")
    if eval_ema and resolved.name == "stage1_online.safetensors":
        ema_sibling = resolved.parent / "stage1_ema_target.safetensors"
        if ema_sibling.exists():
            return ema_sibling, "ema"
    if not resolved.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resolved}")
    is_ema_file = "ema" in resolved.name.lower()
    return resolved, ("ema" if is_ema_file else "online")


def _run_arm_lgbm_v2(
    store: ShardedMatchStore,
    train_avail: Sequence[SplitEntry],
    tr_fit_entries: Sequence[SplitEntry],
    tr_tune_entries: Sequence[SplitEntry],
    val_avail: Sequence[SplitEntry],
    *,
    rich_features: bool,
    augment_t_swap: bool,
    symmetrize_pca_t_swap: bool,
    max_b1_train_windows: int,
    lgbm_estimators: int,
    lgbm_jobs: int,
    bootstrap_resamples: int,
    seed: int,
    subsample_seeds: Sequence[int] = (0,),
) -> tuple[dict[str, object], dict[str, SeriesScoreTuple], dict[str, RawPredTuple]]:
    """Run Schema v2 PCA 1 Hz (B1 Dual-Mode) + LightGBM v2 (legacy or rich + T_swap)."""
    series_scores: dict[str, SeriesScoreTuple] = {}
    raw_preds: dict[str, RawPredTuple] = {}

    # B1 Dual-Mode via PCA 1 Hz (optionally Rich + T_swap symmetrized)
    b1_tr = _collect_b1(store, train_avail, seed=seed)
    b1_va = _collect_b1(store, val_avail, seed=seed + 2)
    if len(b1_tr) > max_b1_train_windows:
        rng = np.random.default_rng(seed)
        sel = sorted(rng.choice(len(b1_tr), size=max_b1_train_windows, replace=False).tolist())
        b1_tr = [b1_tr[i] for i in sel]

    tr_b1_items = [(w.match_id, w.start_frame) for w in b1_tr]
    va_b1_items = [(w.match_id, w.start_frame) for w in b1_va]

    b1_res: dict[str, object] = {}
    for mask_tags, mode_key in ((False, "full_stream"), (True, "event_tag_masked")):
        x_tr = extract_window_tabular_matrix(
            store, tr_b1_items, event_tag_masked=mask_tags, rich_features=rich_features
        )
        x_va = extract_window_tabular_matrix(
            store, va_b1_items, event_tag_masked=mask_tags, rich_features=rich_features
        )
        x_tr_sw: NDArray[np.float32] | None = None
        x_va_sw: NDArray[np.float32] | None = None
        if symmetrize_pca_t_swap:
            x_tr_sw = extract_window_tabular_matrix(
                store,
                tr_b1_items,
                event_tag_masked=mask_tags,
                rich_features=rich_features,
                apply_t_swap=True,
            )
            x_va_sw = extract_window_tabular_matrix(
                store,
                va_b1_items,
                event_tag_masked=mask_tags,
                rich_features=rich_features,
                apply_t_swap=True,
            )
        z_va = fit_pca_retrieval_embeddings(
            x_tr,
            x_va,
            n_components=64,
            seed=seed,
            x_train_swap=x_tr_sw,
            x_eval_swap=x_va_sw,
            symmetrize_t_swap=symmetrize_pca_t_swap,
        )
        b1_res[mode_key] = evaluate_b1_retrieval_with_breakdown(
            z_va, b1_va, mode_name=mode_key, bootstrap_resamples=bootstrap_resamples, seed=seed
        )
        r5_q, ap_q, qs = _b1_per_query_scores(z_va, b1_va)
        tag = "b1_masked" if mask_tags else "b1_full"
        series_scores[f"{tag}_r5"] = aggregate_per_series(r5_q, qs)
        series_scores[f"{tag}_map"] = aggregate_per_series(ap_q, qs)

    # B4a (100% & 10%)
    b4a_tr = _collect_b4a(store, tr_fit_entries)
    b4a_tu = _collect_b4a(store, tr_tune_entries)
    b4a_va = _collect_b4a(store, val_avail)
    it4a_tr = _causal_window_items([(s.match_id, s.query_frame) for s in b4a_tr], DEFAULT_WINDOW_S)
    it4a_tu = _causal_window_items([(s.match_id, s.query_frame) for s in b4a_tu], DEFAULT_WINDOW_S)
    it4a_va = _causal_window_items([(s.match_id, s.query_frame) for s in b4a_va], DEFAULT_WINDOW_S)
    x4a_tr = extract_window_tabular_matrix(store, it4a_tr, rich_features=rich_features)
    x4a_tr_sw = (
        extract_window_tabular_matrix(
            store, it4a_tr, rich_features=rich_features, apply_t_swap=True
        )
        if augment_t_swap
        else None
    )
    x4a_tu = extract_window_tabular_matrix(store, it4a_tu, rich_features=rich_features)
    x4a_va = extract_window_tabular_matrix(store, it4a_va, rich_features=rich_features)
    y4a_tr = np.array([s.radiant_win for s in b4a_tr], dtype=np.int64)
    y4a_tu = np.array([s.radiant_win for s in b4a_tu], dtype=np.int64)
    y4a_va = np.array([s.radiant_win for s in b4a_va], dtype=np.int64)
    s4a_tr = [s.series_group_id for s in b4a_tr]
    s4a_tu = [s.series_group_id for s in b4a_tu]
    s4a_va = [s.series_group_id for s in b4a_va]

    b4a_res: dict[str, object] = {}
    for frac, key in ((1.0, "frac_100"), (0.10, "frac_10")):
        pct = "100" if frac >= 0.99 else "10"
        draw_seeds = [seed] if frac >= 0.99 else list(subsample_seeds)
        draw_rows: list[dict[str, object]] = []
        prob_draws_4a: list[NDArray[np.float64]] = []
        for sub_seed in draw_seeds:
            tr_idx, tu_idx = subsample_train_tune_indices(s4a_tr, s4a_tu, frac, sub_seed)
            preds: dict[str, NDArray[np.float64]] = {}
            row = fit_eval_lgbm_binary(
                x4a_tr[tr_idx],
                y4a_tr[tr_idx],
                [s4a_tr[i] for i in tr_idx.tolist()],
                x4a_tu[tu_idx],
                y4a_tu[tu_idx],
                x4a_va,
                y4a_va,
                s4a_va,
                label_fraction=1.0,
                seed=sub_seed,
                n_estimators=lgbm_estimators,
                n_jobs=lgbm_jobs,
                bootstrap_resamples=bootstrap_resamples,
                regularized=True,
                rich_features=rich_features,
                augment_t_swap=augment_t_swap,
                x_train_swap=(x4a_tr_sw[tr_idx] if x4a_tr_sw is not None else None),
                out_preds=preds,
            )
            row["label_fraction"] = frac
            row["n_tune"] = int(tu_idx.size)
            draw_rows.append(row)
            if "eval_probs" in preds:
                prob_draws_4a.append(preds["eval_probs"])
        _record_binary_multidraw(
            series_scores, raw_preds, f"b4a_{pct}", y4a_va, prob_draws_4a, s4a_va
        )
        b4a_res[key] = _aggregate_multidraw_results(draw_rows, draw_seeds)

    # B4b (100% & 10%)
    b4b_tr = _collect_b4b(store, tr_fit_entries)
    b4b_tu = _collect_b4b(store, tr_tune_entries)
    b4b_va = _collect_b4b(store, val_avail)
    it4b_tr = _causal_window_items([(s.match_id, s.query_frame) for s in b4b_tr], DEFAULT_WINDOW_S)
    it4b_tu = _causal_window_items([(s.match_id, s.query_frame) for s in b4b_tu], DEFAULT_WINDOW_S)
    it4b_va = _causal_window_items([(s.match_id, s.query_frame) for s in b4b_va], DEFAULT_WINDOW_S)
    x4b_tr = extract_window_tabular_matrix(store, it4b_tr, rich_features=rich_features)
    x4b_tr_sw = (
        extract_window_tabular_matrix(
            store, it4b_tr, rich_features=rich_features, apply_t_swap=True
        )
        if augment_t_swap
        else None
    )
    x4b_tu = extract_window_tabular_matrix(store, it4b_tu, rich_features=rich_features)
    x4b_va = extract_window_tabular_matrix(store, it4b_va, rich_features=rich_features)
    y4b_obj_tr = np.array([s.objective_labels for s in b4b_tr], dtype=np.int64)
    y4b_obj_tu = np.array([s.objective_labels for s in b4b_tu], dtype=np.int64)
    y4b_obj_va = np.array([s.objective_labels for s in b4b_va], dtype=np.int64)
    y4b_nw_tr = np.array([s.delta_nw_60s for s in b4b_tr], dtype=np.float32)
    y4b_nw_tu = np.array([s.delta_nw_60s for s in b4b_tu], dtype=np.float32)
    y4b_nw_va = np.array([s.delta_nw_60s for s in b4b_va], dtype=np.float32)
    s4b_tr = [s.series_group_id for s in b4b_tr]
    s4b_tu = [s.series_group_id for s in b4b_tu]
    s4b_va = [s.series_group_id for s in b4b_va]

    b4b_res: dict[str, object] = {}
    for frac, key in ((1.0, "frac_100"), (0.10, "frac_10")):
        pct = "100" if frac >= 0.99 else "10"
        draw_seeds = [seed] if frac >= 0.99 else list(subsample_seeds)
        draw_rows = []
        obj_draws_4b: list[NDArray[np.float64]] = []
        nw_draws_4b: list[NDArray[np.float64]] = []
        for sub_seed in draw_seeds:
            tr_idx, tu_idx = subsample_train_tune_indices(s4b_tr, s4b_tu, frac, sub_seed)
            preds = {}
            row = fit_eval_lgbm_b4b_vaep(
                x4b_tr[tr_idx],
                y4b_obj_tr[tr_idx],
                y4b_nw_tr[tr_idx],
                [s4b_tr[i] for i in tr_idx.tolist()],
                x4b_tu[tu_idx],
                y4b_obj_tu[tu_idx],
                y4b_nw_tu[tu_idx],
                x4b_va,
                y4b_obj_va,
                y4b_nw_va,
                s4b_va,
                label_fraction=1.0,
                seed=sub_seed,
                n_estimators=lgbm_estimators,
                n_jobs=lgbm_jobs,
                bootstrap_resamples=bootstrap_resamples,
                regularized=True,
                rich_features=rich_features,
                augment_t_swap=augment_t_swap,
                x_train_swap=(x4b_tr_sw[tr_idx] if x4b_tr_sw is not None else None),
                out_preds=preds,
            )
            row["label_fraction"] = frac
            row["n_tune"] = int(tu_idx.size)
            draw_rows.append(row)
            if "eval_obj_probs" in preds and "eval_nw_pred" in preds:
                obj_draws_4b.append(preds["eval_obj_probs"])
                nw_draws_4b.append(preds["eval_nw_pred"])
        _record_b4b_multidraw(
            series_scores,
            raw_preds,
            f"b4b_{pct}",
            y4b_obj_va,
            obj_draws_4b,
            y4b_nw_va,
            nw_draws_4b,
            s4b_va,
        )
        b4b_res[key] = _aggregate_multidraw_results(draw_rows, draw_seeds)

    # B4c (k=0, 3, 5s)
    b4c_tr = _collect_b4c(store, tr_fit_entries)
    b4c_tu = _collect_b4c(store, tr_tune_entries)
    b4c_va = _collect_b4c(store, val_avail)
    it4c_tr = _causal_window_items([(s.match_id, s.query_frame) for s in b4c_tr], DEFAULT_WINDOW_S)
    it4c_tu = _causal_window_items([(s.match_id, s.query_frame) for s in b4c_tu], DEFAULT_WINDOW_S)
    it4c_va = _causal_window_items([(s.match_id, s.query_frame) for s in b4c_va], DEFAULT_WINDOW_S)
    x4c_tr = extract_window_tabular_matrix(store, it4c_tr, rich_features=rich_features)
    x4c_tr_sw = (
        extract_window_tabular_matrix(
            store, it4c_tr, rich_features=rich_features, apply_t_swap=True
        )
        if augment_t_swap
        else None
    )
    x4c_tu = extract_window_tabular_matrix(store, it4c_tu, rich_features=rich_features)
    x4c_va = extract_window_tabular_matrix(store, it4c_va, rich_features=rich_features)

    b4c_res: dict[str, object] = {}
    for k_s in B4C_EARLY_K_SECONDS:
        tr_i = [i for i, s in enumerate(b4c_tr) if s.k_seconds == k_s]
        tu_i = [i for i, s in enumerate(b4c_tu) if s.k_seconds == k_s]
        va_i = [i for i, s in enumerate(b4c_va) if s.k_seconds == k_s]
        if not tr_i or not tu_i or not va_i:
            continue
        y_tr_k = np.array([b4c_tr[i].radiant_won_fight for i in tr_i], dtype=np.int64)
        y_tu_k = np.array([b4c_tu[i].radiant_won_fight for i in tu_i], dtype=np.int64)
        y_va_k = np.array([b4c_va[i].radiant_won_fight for i in va_i], dtype=np.int64)
        s_tr_k = [b4c_tr[i].series_group_id for i in tr_i]
        s_va_k = [b4c_va[i].series_group_id for i in va_i]
        preds_k: dict[str, NDArray[np.float64]] = {}
        b4c_res[f"k_{k_s}s"] = fit_eval_lgbm_binary(
            x4c_tr[tr_i],
            y_tr_k,
            s_tr_k,
            x4c_tu[tu_i],
            y_tu_k,
            x4c_va[va_i],
            y_va_k,
            s_va_k,
            seed=seed,
            n_estimators=lgbm_estimators,
            n_jobs=lgbm_jobs,
            bootstrap_resamples=bootstrap_resamples,
            regularized=True,
            rich_features=rich_features,
            augment_t_swap=augment_t_swap,
            x_train_swap=(x4c_tr_sw[tr_i] if x4c_tr_sw is not None else None),
            out_preds=preds_k,
        )
        if "eval_probs" in preds_k:
            br, nl = _binary_sample_losses(y_va_k, preds_k["eval_probs"])
            series_scores[f"b4c_k{k_s}_brier"] = aggregate_per_series(br, s_va_k)
            series_scores[f"b4c_k{k_s}_nll"] = aggregate_per_series(nl, s_va_k)
            raw_preds[f"b4c_k{k_s}"] = (y_va_k, preds_k["eval_probs"], s_va_k)

    return (
        {
            "rich_features": rich_features,
            "augment_t_swap": augment_t_swap,
            "symmetrize_pca_t_swap": symmetrize_pca_t_swap,
            "b1_dual_mode_pca_1hz": b1_res,
            "b4a_win_probability": b4a_res,
            "b4b_short_horizon_vaep": b4b_res,
            "b4c_early_teamfight": b4c_res,
        },
        series_scores,
        raw_preds,
    )


def _extract_flat_stmae_swapped_embeddings(
    model: FlatSTMAE,
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    batch_size: int,
    device: torch.device,
    event_tag_masked: bool = False,
    causal: bool = False,
    use_amp_bf16: bool = True,
) -> NDArray[np.float32]:
    """Extract FlatSTMAE embeddings on T_swap-transformed windows with BF16/FP32 parity."""
    if not items:
        return np.zeros((0, model.cfg.d_model), dtype=np.float32)
    model.eval()
    model.to(device)
    amp_ctx: contextlib.AbstractContextManager[object] = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (device.type == "cuda" and use_amp_bf16)
        else contextlib.nullcontext()
    )
    chunks: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for i0 in range(0, len(items), batch_size):
            batch_items = items[i0 : i0 + batch_size]
            hs: list[NDArray[np.float32]] = []
            ms: list[NDArray[np.float32]] = []
            mks: list[NDArray[np.bool_]] = []
            es: list[NDArray[np.float32]] = []
            gs: list[NDArray[np.float32]] = []
            for mid, sf in batch_items:
                win = store.read_window(mid, sf, DEFAULT_WINDOW_S)
                h_s, m_s, e_s, g_s = apply_t_swap_window(
                    win.hero_x, win.map_x, win.edges_cl, win.global_x
                )
                mk_s = win.map_mask.copy()
                if event_tag_masked:
                    h_s, m_s, mk_s, e_s, g_s = apply_event_tag_mask_window(h_s, m_s, mk_s, e_s, g_s)
                hs.append(np.asarray(h_s, dtype=np.float32))
                ms.append(np.asarray(m_s, dtype=np.float32))
                mks.append(np.asarray(mk_s, dtype=np.bool_))
                es.append(np.asarray(e_s, dtype=np.float32))
                gs.append(np.asarray(g_s, dtype=np.float32))
            with amp_ctx:
                z = model.encode_window(
                    torch.from_numpy(np.stack(hs, axis=0)).to(device),
                    torch.from_numpy(np.stack(ms, axis=0)).to(device),
                    torch.from_numpy(np.stack(mks, axis=0)).to(device),
                    torch.from_numpy(np.stack(es, axis=0)).to(device),
                    torch.from_numpy(np.stack(gs, axis=0)).to(device),
                    causal=causal,
                )
            chunks.append(z.float().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def _extract_flat_stmae_sym_diff(
    model: FlatSTMAE,
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    batch_size: int,
    device: torch.device,
    causal: bool = True,
    num_workers: int = 0,
    use_amp_bf16: bool = True,
) -> NDArray[np.float32]:
    """Extract Z_2-decomposed [z_sym, z_diff] features from FlatSTMAE for fair B4 readouts."""
    z_orig = extract_window_embeddings(
        model,
        store,
        items,
        batch_size=batch_size,
        device=device,
        causal=causal,
        num_workers=num_workers,
        use_amp_bf16=use_amp_bf16,
    )
    z_sw = _extract_flat_stmae_swapped_embeddings(
        model,
        store,
        items,
        batch_size=batch_size,
        device=device,
        event_tag_masked=False,
        causal=causal,
        use_amp_bf16=use_amp_bf16,
    )
    z_sym = 0.5 * (z_orig + z_sw)
    z_diff = 0.5 * (z_orig - z_sw)
    return np.concatenate([z_sym, z_diff], axis=1).astype(np.float32, copy=False)


def _eval_flat_stmae_ssl_diagnostics(
    model: FlatSTMAE,
    store: ShardedMatchStore,
    val_match_ids: Sequence[int],
    *,
    device: torch.device,
    seed: int,
    use_amp_bf16: bool = True,
) -> tuple[float, float, float]:
    """Compute mandatory Rule 5 SSL diagnostics (val_rankme, val_alignment, val_uniformity)."""
    val_ds = SSLSegmentDataset(
        store,
        val_match_ids,
        window_s=DEFAULT_WINDOW_S,
        segments_per_match=4,
        enable_t_swap=False,
        seed=seed + 999,
    )
    if len(val_ds) == 0:
        return 0.0, 0.0, 0.0
    model.eval()
    model.to(device)
    amp_ctx: contextlib.AbstractContextManager[object] = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (device.type == "cuda" and use_amp_bf16)
        else contextlib.nullcontext()
    )
    z1_chunks: list[torch.Tensor] = []
    z2_chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for idx in range(len(val_ds)):
            item = val_ds[idx]
            v1 = cast(Mapping[str, torch.Tensor], item["view1"])
            v2 = cast(Mapping[str, torch.Tensor], item["view2"])
            with amp_ctx:
                z1 = model.encode_window(
                    v1["hero_x"].to(device),
                    v1["map_x"].to(device),
                    v1["map_mask"].to(device),
                    v1["edges_cl"].to(device),
                    v1["global_x"].to(device),
                    causal=False,
                )
                z2 = model.encode_window(
                    v2["hero_x"].to(device),
                    v2["map_x"].to(device),
                    v2["map_mask"].to(device),
                    v2["edges_cl"].to(device),
                    v2["global_x"].to(device),
                    causal=False,
                )
            z1_chunks.append(z1.float().cpu())
            z2_chunks.append(z2.float().cpu())
    z1_all = torch.cat(z1_chunks, dim=0)
    z2_all = torch.cat(z2_chunks, dim=0)
    rankme = compute_rankme(z1_all)
    align, unif = compute_alignment_uniformity(z1_all, z2_all)
    return rankme, align, unif


def _eval_flat_stmae_b3(
    model: FlatSTMAE,
    store: ShardedMatchStore,
    train_entries: Sequence[SplitEntry],
    val_entries: Sequence[SplitEntry],
    matches_csv: Path,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    bootstrap_resamples: int,
    seed: int,
    series_scores: dict[str, SeriesScoreTuple],
) -> dict[str, object]:
    """Evaluate B3 match/team retrieval for FlatSTMAE with confounders, B3b, and Linear CKA."""
    rec_by_mid = {r.match_id: r for r in load_match_records(matches_csv)}

    def _extract_part(
        entries: Sequence[SplitEntry],
    ) -> tuple[
        list[NDArray[np.float32]],
        list[NDArray[np.float32]],
        list[MatchStyleRecord],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        all_items: list[tuple[int, int]] = []
        slices: list[tuple[SplitEntry, int, int, list[int]]] = []
        for e in entries:
            mid = e["match_id"]
            nf = store.match_info(mid)["num_frames"]
            starts = list(
                range(
                    PREHORN_SECONDS,
                    max(PREHORN_SECONDS + 1, nf - DEFAULT_WINDOW_S + 1),
                    DEFAULT_STRIDE_S,
                )
            )
            if not starts:
                starts = [max(0, nf - DEFAULT_WINDOW_S)]
            s0 = len(all_items)
            all_items.extend((mid, sf) for sf in starts)
            slices.append((e, s0, len(all_items), starts))

        z_rad = extract_window_embeddings(
            model,
            store,
            all_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            num_workers=num_workers,
        )
        z_dir = _extract_flat_stmae_swapped_embeddings(
            model,
            store,
            all_items,
            batch_size=batch_size,
            device=device,
            event_tag_masked=False,
            causal=False,
        )

        clouds: list[NDArray[np.float32]] = []
        times_l: list[NDArray[np.float32]] = []
        recs: list[MatchStyleRecord] = []
        drafts: list[NDArray[np.float32]] = []
        econs: list[NDArray[np.float32]] = []
        durs: list[NDArray[np.float32]] = []
        end_econs: list[NDArray[np.float32]] = []

        for e, s0, s1, starts in slices:
            mid = e["match_id"]
            meta = store.match_info(mid)
            nf = meta["num_frames"]
            hids = meta["hero_ids"]
            mr = rec_by_mid[mid]
            start_days = float(mr.start_time_utc.timestamp()) / 86400.0
            times_s = np.array([float(sf - PREHORN_SECONDS) for sf in starts], dtype=np.float32)

            mid_start = max(0, (nf // 2) - (DEFAULT_WINDOW_S // 2))
            w_mid = store.read_window(mid, mid_start, DEFAULT_WINDOW_S)
            hx_sw, mx_sw, ex_sw, gx_sw = apply_t_swap_window(
                w_mid.hero_x, w_mid.map_x, w_mid.edges_cl, w_mid.global_x
            )
            w_mid_swap = WindowArrays(
                hero_x=hx_sw.astype(np.float32),
                map_x=mx_sw.astype(np.float32),
                map_mask=w_mid.map_mask,
                edges_cl=ex_sw.astype(np.float32),
                global_x=gx_sw.astype(np.float32),
            )
            w_end = store.read_window(mid, max(0, nf - DEFAULT_WINDOW_S), DEFAULT_WINDOW_S)
            end_dnw = float(w_end.global_x[-1, GLOBAL_INDEX["diff_net_worth"]])

            for persp, z_src, w_p in ((0, z_rad, w_mid), (1, z_dir, w_mid_swap)):
                clouds.append(z_src[s0:s1].copy())
                times_l.append(times_s)
                h_ord = hids if persp == 0 else (hids[5:10] + hids[:5])
                drafts.append(extract_confounder_features(w_p, h_ord, "draft_only"))
                econs.append(extract_confounder_features(w_p, h_ord, "economy_only"))
                durs.append(extract_confounder_features(w_p, h_ord, "duration_score"))
                end_econs.append(
                    np.array(
                        [end_dnw * (1.0 if persp == 0 else -1.0), float(mr.duration_s) / 3600.0],
                        dtype=np.float32,
                    )
                )
                recs.append(
                    MatchStyleRecord(
                        match_id=mid,
                        series_group_id=e["series_group_id"],
                        team_id=mr.radiant_team_id if persp == 0 else mr.dire_team_id,
                        start_ts_days=start_days,
                        duration_s=mr.duration_s,
                        won=bool(e["radiant_win"]) if persp == 0 else not bool(e["radiant_win"]),
                        hero_ids=frozenset(int(x) for x in h_ord[:5]),
                    )
                )

        return (
            clouds,
            times_l,
            recs,
            np.stack(drafts, axis=0),
            np.stack(econs, axis=0),
            np.stack(durs, axis=0),
            np.stack(end_econs, axis=0),
        )

    tr_c, tr_t, _, tr_d, tr_e, tr_dur, tr_ee = _extract_part(train_entries)
    va_c, va_t, va_recs, va_d, va_e, va_dur, va_ee = _extract_part(val_entries)
    tr_conf = np.concatenate([tr_e, tr_ee, tr_dur, tr_d], axis=1)

    va_mean = np.stack([c.mean(axis=0) for c in va_c], axis=0)
    va_gem = np.stack([signed_gem_pool(c, p=3.0) for c in va_c], axis=0)
    tr_pgem = np.stack(
        [aggregate_phase_gem(c, t, p=3.0) for c, t in zip(tr_c, tr_t, strict=True)], axis=0
    )
    va_pgem = np.stack(
        [aggregate_phase_gem(c, t, p=3.0) for c, t in zip(va_c, va_t, strict=True)], axis=0
    )

    proj_pg = ConfounderProjector(ridge_alpha=None, max_proj_dims=32, scale_binary=False).fit(
        tr_pgem, tr_conf
    )
    va_pgem_cp = proj_pg.transform(va_pgem)

    def _eval_row(embs: NDArray[np.float32]) -> dict[str, object]:
        return evaluate_b3_suite_entry(
            embs,
            va_recs,
            draft_embeddings=va_d,
            economy_embeddings=va_e,
            extra_cka_matrices={
                "linear_cka_vs_duration_score": va_dur,
                "linear_cka_vs_end_econ_2d": va_ee,
            },
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )

    aggs: dict[str, object] = {
        "confounder_draft_only": _eval_row(va_d),
        "confounder_economy_only": _eval_row(va_e),
        "confounder_duration_score": _eval_row(va_dur),
        "mean_pool": _eval_row(va_mean),
        "signed_gem_p3": _eval_row(va_gem),
        "phase_gem_p3": _eval_row(va_pgem),
        "conf_projected_phase_gem_p3": _eval_row(va_pgem_cp),
    }

    r5_b3, ap_b3, s_b3 = _b3b_per_query_scores(va_pgem, va_recs)
    if s_b3:
        series_scores["b3b_pgem_r5"] = aggregate_per_series(r5_b3, s_b3)
        series_scores["b3b_pgem_map"] = aggregate_per_series(ap_b3, s_b3)

    return {
        "representation": "flat_stmae_perspective_z",
        "n_train_team_matches": len(tr_c),
        "n_val_team_matches": len(va_c),
        "aggregators": aggs,
    }


def _eval_flat_stmae_v2(
    model: FlatSTMAE,
    store: ShardedMatchStore,
    train_avail: Sequence[SplitEntry],
    tr_fit_entries: Sequence[SplitEntry],
    tr_tune_entries: Sequence[SplitEntry],
    val_avail: Sequence[SplitEntry],
    matches_csv: Path | None = None,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_b1_train_windows: int,
    bootstrap_resamples: int,
    seed: int,
    subsample_seeds: Sequence[int] = (0,),
) -> tuple[dict[str, object], dict[str, SeriesScoreTuple], dict[str, RawPredTuple]]:
    """Evaluate Schema-v2 FlatSTMAE on B1 Dual-Mode, B3, B4a, B4b, and B4c."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    series_scores: dict[str, SeriesScoreTuple] = {}
    raw_preds: dict[str, RawPredTuple] = {}

    # B1 Dual-Mode (native + soft_whiten + T_swap symmetrized soft_whiten on [z_tr, z_tr_sw])
    b1_tr = _collect_b1(store, train_avail, seed=seed)
    b1_va = _collect_b1(store, val_avail, seed=seed + 2)
    if len(b1_tr) > max_b1_train_windows:
        rng = np.random.default_rng(seed)
        sel = sorted(rng.choice(len(b1_tr), size=max_b1_train_windows, replace=False).tolist())
        b1_tr = [b1_tr[i] for i in sel]
    tr_b1_items = [(w.match_id, w.start_frame) for w in b1_tr]
    va_b1_items = [(w.match_id, w.start_frame) for w in b1_va]

    b1_res: dict[str, object] = {}
    eval_val_rankme = 0.0
    for mask_tags, mode_key in ((False, "full_stream"), (True, "event_tag_masked")):
        z_tr = extract_window_embeddings(
            model,
            store,
            tr_b1_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            event_tag_masked=mask_tags,
            num_workers=num_workers,
        )
        z_tr_sw = _extract_flat_stmae_swapped_embeddings(
            model,
            store,
            tr_b1_items,
            batch_size=batch_size,
            device=device,
            event_tag_masked=mask_tags,
            causal=False,
        )
        z_va = extract_window_embeddings(
            model,
            store,
            va_b1_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            event_tag_masked=mask_tags,
            num_workers=num_workers,
        )
        if not mask_tags and z_va.shape[0] >= 2:
            eval_val_rankme = compute_rankme(z_va)
        z_va_sw_raw = _extract_flat_stmae_swapped_embeddings(
            model,
            store,
            va_b1_items,
            batch_size=batch_size,
            device=device,
            event_tag_masked=mask_tags,
            causal=False,
        )
        # Fit whitening on [z_tr, z_tr_sw] for exact Z_2 symmetry.
        sw = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(
            np.concatenate([z_tr, z_tr_sw], axis=0)
        )
        z_va_sw = sw.transform(z_va)
        z_va_tsym = build_t_sym_embedding(z_va_sw, sw.transform(z_va_sw_raw))

        b1_res[mode_key] = {
            "native": evaluate_b1_retrieval_with_breakdown(
                z_va, b1_va, mode_name=mode_key, bootstrap_resamples=bootstrap_resamples, seed=seed
            ),
            "soft_whiten": evaluate_b1_retrieval_with_breakdown(
                z_va_sw,
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "t_sym_soft_whiten": evaluate_b1_retrieval_with_breakdown(
                z_va_tsym,
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
        }
        r5_q, ap_q, qs = _b1_per_query_scores(z_va_tsym, b1_va)
        tag = "b1_masked" if mask_tags else "b1_full"
        series_scores[f"{tag}_r5"] = aggregate_per_series(r5_q, qs)
        series_scores[f"{tag}_map"] = aggregate_per_series(ap_q, qs)

    # B4a (100% & 10%, causal [z_sym, z_diff])
    b4a_tr = _collect_b4a(store, tr_fit_entries)
    b4a_tu = _collect_b4a(store, tr_tune_entries)
    b4a_va = _collect_b4a(store, val_avail)
    x4a_tr = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4a_tr], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    x4a_tu = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4a_tu], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    x4a_va = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4a_va], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    y4a_tr = np.array([s.radiant_win for s in b4a_tr], dtype=np.int64)
    y4a_tu = np.array([s.radiant_win for s in b4a_tu], dtype=np.int64)
    y4a_va = np.array([s.radiant_win for s in b4a_va], dtype=np.int64)
    s4a_tr = [s.series_group_id for s in b4a_tr]
    s4a_tu = [s.series_group_id for s in b4a_tu]
    s4a_va = [s.series_group_id for s in b4a_va]

    b4a_res: dict[str, object] = {}
    for frac, key in ((1.0, "frac_100"), (0.10, "frac_10")):
        pct = "100" if frac >= 0.99 else "10"
        draw_seeds = [seed] if frac >= 0.99 else list(subsample_seeds)
        draw_rows: list[dict[str, object]] = []
        prob_draws_4a: list[NDArray[np.float64]] = []
        for sub_seed in draw_seeds:
            tr_idx, tu_idx = subsample_train_tune_indices(s4a_tr, s4a_tu, frac, sub_seed)
            preds: dict[str, NDArray[np.float64]] = {}
            row = _fit_eval_binary_linear_with_preds(
                x4a_tr[tr_idx],
                y4a_tr[tr_idx],
                [s4a_tr[i] for i in tr_idx.tolist()],
                x4a_tu[tu_idx],
                y4a_tu[tu_idx],
                x4a_va,
                y4a_va,
                s4a_va,
                label_fraction=1.0,
                seed=sub_seed,
                bootstrap_resamples=bootstrap_resamples,
                out_preds=preds,
            )
            row["label_fraction"] = frac
            row["n_tune"] = int(tu_idx.size)
            draw_rows.append(row)
            if "eval_probs" in preds:
                prob_draws_4a.append(preds["eval_probs"])
        _record_binary_multidraw(
            series_scores, raw_preds, f"b4a_{pct}", y4a_va, prob_draws_4a, s4a_va
        )
        b4a_res[key] = _aggregate_multidraw_results(draw_rows, draw_seeds)

    # B4b (100% & 10%, causal [z_sym, z_diff])
    b4b_tr = _collect_b4b(store, tr_fit_entries)
    b4b_tu = _collect_b4b(store, tr_tune_entries)
    b4b_va = _collect_b4b(store, val_avail)
    x4b_tr = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4b_tr], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    x4b_tu = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4b_tu], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    x4b_va = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4b_va], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    y4b_obj_tr = np.array([s.objective_labels for s in b4b_tr], dtype=np.int64)
    y4b_obj_tu = np.array([s.objective_labels for s in b4b_tu], dtype=np.int64)
    y4b_obj_va = np.array([s.objective_labels for s in b4b_va], dtype=np.int64)
    y4b_nw_tr = np.array([s.delta_nw_60s for s in b4b_tr], dtype=np.float32)
    y4b_nw_tu = np.array([s.delta_nw_60s for s in b4b_tu], dtype=np.float32)
    y4b_nw_va = np.array([s.delta_nw_60s for s in b4b_va], dtype=np.float32)
    s4b_tr = [s.series_group_id for s in b4b_tr]
    s4b_tu = [s.series_group_id for s in b4b_tu]
    s4b_va = [s.series_group_id for s in b4b_va]

    b4b_res: dict[str, object] = {}
    for frac, key in ((1.0, "frac_100"), (0.10, "frac_10")):
        pct = "100" if frac >= 0.99 else "10"
        draw_seeds = [seed] if frac >= 0.99 else list(subsample_seeds)
        draw_rows = []
        obj_draws_4b: list[NDArray[np.float64]] = []
        nw_draws_4b: list[NDArray[np.float64]] = []
        for sub_seed in draw_seeds:
            tr_idx, tu_idx = subsample_train_tune_indices(s4b_tr, s4b_tu, frac, sub_seed)
            preds = {}
            row = evaluate_b4b_multiscale_linear(
                x4b_tr[tr_idx],
                y4b_obj_tr[tr_idx],
                y4b_nw_tr[tr_idx],
                [s4b_tr[i] for i in tr_idx.tolist()],
                x4b_tu[tu_idx],
                y4b_obj_tu[tu_idx],
                y4b_nw_tu[tu_idx],
                x4b_va,
                y4b_obj_va,
                y4b_nw_va,
                s4b_va,
                label_fraction=1.0,
                seed=sub_seed,
                bootstrap_resamples=bootstrap_resamples,
                out_preds=preds,
            )
            row["label_fraction"] = frac
            row["n_tune"] = int(tu_idx.size)
            draw_rows.append(row)
            if "eval_obj_probs" in preds and "eval_nw_pred" in preds:
                obj_draws_4b.append(preds["eval_obj_probs"])
                nw_draws_4b.append(preds["eval_nw_pred"])
        _record_b4b_multidraw(
            series_scores,
            raw_preds,
            f"b4b_{pct}",
            y4b_obj_va,
            obj_draws_4b,
            y4b_nw_va,
            nw_draws_4b,
            s4b_va,
        )
        b4b_res[key] = _aggregate_multidraw_results(draw_rows, draw_seeds)

    # B4c (k=0, 3, 5s, causal [z_sym, z_diff])
    b4c_tr = _collect_b4c(store, tr_fit_entries)
    b4c_tu = _collect_b4c(store, tr_tune_entries)
    b4c_va = _collect_b4c(store, val_avail)
    x4c_tr_all = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4c_tr], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    x4c_tu_all = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4c_tu], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    x4c_va_all = _extract_flat_stmae_sym_diff(
        model,
        store,
        _causal_window_items([(s.match_id, s.query_frame) for s in b4c_va], DEFAULT_WINDOW_S),
        batch_size=batch_size,
        device=device,
        causal=True,
        num_workers=num_workers,
    )
    b4c_res: dict[str, object] = {}
    for k_s in B4C_EARLY_K_SECONDS:
        tr_i = [i for i, s in enumerate(b4c_tr) if s.k_seconds == k_s]
        tu_i = [i for i, s in enumerate(b4c_tu) if s.k_seconds == k_s]
        va_i = [i for i, s in enumerate(b4c_va) if s.k_seconds == k_s]
        if not tr_i or not tu_i or not va_i:
            continue
        y_tr_k = np.array([b4c_tr[i].radiant_won_fight for i in tr_i], dtype=np.int64)
        y_tu_k = np.array([b4c_tu[i].radiant_won_fight for i in tu_i], dtype=np.int64)
        y_va_k = np.array([b4c_va[i].radiant_won_fight for i in va_i], dtype=np.int64)
        s_tr_k = [b4c_tr[i].series_group_id for i in tr_i]
        s_va_k = [b4c_va[i].series_group_id for i in va_i]
        preds_k: dict[str, NDArray[np.float64]] = {}
        b4c_res[f"k_{k_s}s"] = _fit_eval_binary_linear_with_preds(
            x4c_tr_all[tr_i],
            y_tr_k,
            s_tr_k,
            x4c_tu_all[tu_i],
            y_tu_k,
            x4c_va_all[va_i],
            y_va_k,
            s_va_k,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            out_preds=preds_k,
        )
        if "eval_probs" in preds_k:
            br, nl = _binary_sample_losses(y_va_k, preds_k["eval_probs"])
            series_scores[f"b4c_k{k_s}_brier"] = aggregate_per_series(br, s_va_k)
            series_scores[f"b4c_k{k_s}_nll"] = aggregate_per_series(nl, s_va_k)
            raw_preds[f"b4c_k{k_s}"] = (y_va_k, preds_k["eval_probs"], s_va_k)

    diag_rankme, val_align, val_unif = _eval_flat_stmae_ssl_diagnostics(
        model,
        store,
        [e["match_id"] for e in val_avail],
        device=device,
        seed=seed,
    )
    out_eval: dict[str, object] = {
        "eval_val_rankme": eval_val_rankme if eval_val_rankme > 0.0 else diag_rankme,
        "eval_val_alignment": val_align,
        "eval_val_uniformity": val_unif,
        "b1_dual_mode": b1_res,
        "b4a_win_probability": b4a_res,
        "b4b_short_horizon_vaep": b4b_res,
        "b4c_early_teamfight": b4c_res,
    }
    if matches_csv is not None and matches_csv.exists():
        out_eval["b3_match_retrieval"] = _eval_flat_stmae_b3(
            model,
            store,
            train_avail,
            val_avail,
            matches_csv,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
            series_scores=series_scores,
        )
    return out_eval, series_scores, raw_preds


def _run_arm_supervised_e2e(
    model_cfg: MOBA2VecV4Config,
    store: ShardedMatchStore,
    tr_fit_entries: Sequence[SplitEntry],
    tr_tune_entries: Sequence[SplitEntry],
    val_avail: Sequence[SplitEntry],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr_grid: Sequence[float],
    augment_t_swap: bool,
    backbone_dropout: float,
    warmup_epochs: int,
    init_checkpoint_path: Path | None,
    l0_lr_mult: float,
    l1_lr_mult: float,
    head_lr_mult: float,
    freeze_l0_except_entity_pma: bool,
    num_workers: int,
    bootstrap_resamples: int,
    seed: int,
    subsample_seeds: Sequence[int] = (0,),
) -> tuple[dict[str, object], dict[str, SeriesScoreTuple], dict[str, RawPredTuple]]:
    """Run Supervised E2E v4 (from scratch) or v4 SSL -> Fine-Tuning on causal B4a/b/c."""
    series_scores: dict[str, SeriesScoreTuple] = {}
    raw_preds: dict[str, RawPredTuple] = {}

    # B4a (100% & 10%)
    b4a_tr = _collect_b4a(store, tr_fit_entries)
    b4a_tu = _collect_b4a(store, tr_tune_entries)
    b4a_va = _collect_b4a(store, val_avail)
    it4a_tr = _causal_window_items([(s.match_id, s.query_frame) for s in b4a_tr], DEFAULT_WINDOW_S)
    it4a_tu = _causal_window_items([(s.match_id, s.query_frame) for s in b4a_tu], DEFAULT_WINDOW_S)
    it4a_va = _causal_window_items([(s.match_id, s.query_frame) for s in b4a_va], DEFAULT_WINDOW_S)
    y4a_tr = np.array([s.radiant_win for s in b4a_tr], dtype=np.int64)
    y4a_tu = np.array([s.radiant_win for s in b4a_tu], dtype=np.int64)
    y4a_va = np.array([s.radiant_win for s in b4a_va], dtype=np.int64)
    s4a_tr = [s.series_group_id for s in b4a_tr]
    s4a_tu = [s.series_group_id for s in b4a_tu]
    s4a_va = [s.series_group_id for s in b4a_va]

    b4a_res: dict[str, object] = {}
    for frac, key in ((1.0, "frac_100"), (0.10, "frac_10")):
        pct = "100" if frac >= 0.99 else "10"
        draw_seeds = [seed] if frac >= 0.99 else list(subsample_seeds)
        draw_rows: list[dict[str, object]] = []
        prob_draws_4a: list[NDArray[np.float64]] = []
        for sub_seed in draw_seeds:
            tr_idx, tu_idx = subsample_train_tune_indices(s4a_tr, s4a_tu, frac, sub_seed)
            preds: dict[str, NDArray[np.float64]] = {}
            row = train_eval_supervised_e2e_v4(
                model_cfg,
                store,
                [it4a_tr[i] for i in tr_idx.tolist()],
                y4a_tr[tr_idx],
                [s4a_tr[i] for i in tr_idx.tolist()],
                [it4a_tu[i] for i in tu_idx.tolist()],
                y4a_tu[tu_idx],
                it4a_va,
                y4a_va,
                s4a_va,
                label_fraction=1.0,
                epochs=epochs,
                batch_size=batch_size,
                lr_grid=lr_grid,
                augment_t_swap=augment_t_swap,
                backbone_dropout=backbone_dropout,
                warmup_epochs=warmup_epochs,
                init_checkpoint_path=init_checkpoint_path,
                l0_lr_mult=l0_lr_mult,
                l1_lr_mult=l1_lr_mult,
                head_lr_mult=head_lr_mult,
                freeze_l0_except_entity_pma=freeze_l0_except_entity_pma,
                num_workers=num_workers,
                device=device,
                seed=sub_seed,
                bootstrap_resamples=bootstrap_resamples,
                out_preds=preds,
            )
            row["label_fraction"] = frac
            row["n_tune"] = int(tu_idx.size)
            draw_rows.append(row)
            if "eval_probs" in preds:
                prob_draws_4a.append(preds["eval_probs"])
        _record_binary_multidraw(
            series_scores, raw_preds, f"b4a_{pct}", y4a_va, prob_draws_4a, s4a_va
        )
        b4a_res[key] = _aggregate_multidraw_results(draw_rows, draw_seeds)

    # B4b (100% & 10%)
    b4b_tr = _collect_b4b(store, tr_fit_entries)
    b4b_tu = _collect_b4b(store, tr_tune_entries)
    b4b_va = _collect_b4b(store, val_avail)
    it4b_tr = _causal_window_items([(s.match_id, s.query_frame) for s in b4b_tr], DEFAULT_WINDOW_S)
    it4b_tu = _causal_window_items([(s.match_id, s.query_frame) for s in b4b_tu], DEFAULT_WINDOW_S)
    it4b_va = _causal_window_items([(s.match_id, s.query_frame) for s in b4b_va], DEFAULT_WINDOW_S)
    y4b_obj_tr = np.array([s.objective_labels for s in b4b_tr], dtype=np.int64)
    y4b_obj_tu = np.array([s.objective_labels for s in b4b_tu], dtype=np.int64)
    y4b_obj_va = np.array([s.objective_labels for s in b4b_va], dtype=np.int64)
    y4b_nw_tr = np.array([s.delta_nw_60s for s in b4b_tr], dtype=np.float32)
    y4b_nw_tu = np.array([s.delta_nw_60s for s in b4b_tu], dtype=np.float32)
    y4b_nw_va = np.array([s.delta_nw_60s for s in b4b_va], dtype=np.float32)
    s4b_tr = [s.series_group_id for s in b4b_tr]
    s4b_tu = [s.series_group_id for s in b4b_tu]
    s4b_va = [s.series_group_id for s in b4b_va]

    b4b_res: dict[str, object] = {}
    for frac, key in ((1.0, "frac_100"), (0.10, "frac_10")):
        pct = "100" if frac >= 0.99 else "10"
        draw_seeds = [seed] if frac >= 0.99 else list(subsample_seeds)
        draw_rows = []
        obj_draws_4b: list[NDArray[np.float64]] = []
        nw_draws_4b: list[NDArray[np.float64]] = []
        for sub_seed in draw_seeds:
            tr_idx, tu_idx = subsample_train_tune_indices(s4b_tr, s4b_tu, frac, sub_seed)
            preds = {}
            row = train_eval_supervised_e2e_v4(
                model_cfg,
                store,
                [it4b_tr[i] for i in tr_idx.tolist()],
                y4b_obj_tr[tr_idx],
                [s4b_tr[i] for i in tr_idx.tolist()],
                [it4b_tu[i] for i in tu_idx.tolist()],
                y4b_obj_tu[tu_idx],
                it4b_va,
                y4b_obj_va,
                s4b_va,
                y_cont_train=y4b_nw_tr[tr_idx],
                y_cont_tune=y4b_nw_tu[tu_idx],
                y_cont_eval=y4b_nw_va,
                label_fraction=1.0,
                epochs=epochs,
                batch_size=batch_size,
                lr_grid=lr_grid,
                augment_t_swap=augment_t_swap,
                backbone_dropout=backbone_dropout,
                warmup_epochs=warmup_epochs,
                init_checkpoint_path=init_checkpoint_path,
                l0_lr_mult=l0_lr_mult,
                l1_lr_mult=l1_lr_mult,
                head_lr_mult=head_lr_mult,
                freeze_l0_except_entity_pma=freeze_l0_except_entity_pma,
                num_workers=num_workers,
                device=device,
                seed=sub_seed,
                bootstrap_resamples=bootstrap_resamples,
                out_preds=preds,
            )
            row["label_fraction"] = frac
            row["n_tune"] = int(tu_idx.size)
            draw_rows.append(row)
            if "eval_obj_probs" in preds and "eval_nw_pred" in preds:
                obj_draws_4b.append(preds["eval_obj_probs"])
                nw_draws_4b.append(preds["eval_nw_pred"])
        _record_b4b_multidraw(
            series_scores,
            raw_preds,
            f"b4b_{pct}",
            y4b_obj_va,
            obj_draws_4b,
            y4b_nw_va,
            nw_draws_4b,
            s4b_va,
        )
        b4b_res[key] = _aggregate_multidraw_results(draw_rows, draw_seeds)

    # B4c (k=0, 3, 5s)
    b4c_tr = _collect_b4c(store, tr_fit_entries)
    b4c_tu = _collect_b4c(store, tr_tune_entries)
    b4c_va = _collect_b4c(store, val_avail)
    b4c_res: dict[str, object] = {}
    for k_s in B4C_EARLY_K_SECONDS:
        tr_k = [s for s in b4c_tr if s.k_seconds == k_s]
        tu_k = [s for s in b4c_tu if s.k_seconds == k_s]
        va_k = [s for s in b4c_va if s.k_seconds == k_s]
        if not tr_k or not tu_k or not va_k:
            continue
        y_va_k = np.array([s.radiant_won_fight for s in va_k], dtype=np.int64)
        s_va_k = [s.series_group_id for s in va_k]
        preds_k: dict[str, NDArray[np.float64]] = {}
        b4c_res[f"k_{k_s}s"] = train_eval_supervised_e2e_v4(
            model_cfg,
            store,
            _causal_window_items([(s.match_id, s.query_frame) for s in tr_k], DEFAULT_WINDOW_S),
            np.array([s.radiant_won_fight for s in tr_k], dtype=np.int64),
            [s.series_group_id for s in tr_k],
            _causal_window_items([(s.match_id, s.query_frame) for s in tu_k], DEFAULT_WINDOW_S),
            np.array([s.radiant_won_fight for s in tu_k], dtype=np.int64),
            _causal_window_items([(s.match_id, s.query_frame) for s in va_k], DEFAULT_WINDOW_S),
            y_va_k,
            s_va_k,
            epochs=epochs,
            batch_size=batch_size,
            lr_grid=lr_grid,
            augment_t_swap=augment_t_swap,
            backbone_dropout=backbone_dropout,
            warmup_epochs=warmup_epochs,
            init_checkpoint_path=init_checkpoint_path,
            l0_lr_mult=l0_lr_mult,
            l1_lr_mult=l1_lr_mult,
            head_lr_mult=head_lr_mult,
            freeze_l0_except_entity_pma=freeze_l0_except_entity_pma,
            num_workers=num_workers,
            device=device,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            out_preds=preds_k,
        )
        if "eval_probs" in preds_k:
            br, nl = _binary_sample_losses(y_va_k, preds_k["eval_probs"])
            series_scores[f"b4c_k{k_s}_brier"] = aggregate_per_series(br, s_va_k)
            series_scores[f"b4c_k{k_s}_nll"] = aggregate_per_series(nl, s_va_k)
            raw_preds[f"b4c_k{k_s}"] = (y_va_k, preds_k["eval_probs"], s_va_k)

    return (
        {
            "b4a_win_probability": b4a_res,
            "b4b_short_horizon_vaep": b4b_res,
            "b4c_early_teamfight": b4c_res,
        },
        series_scores,
        raw_preds,
    )


def _run_arm_v4_dino_audit(
    model: MOBA2VecV4,
    store: ShardedMatchStore,
    train_avail: Sequence[SplitEntry],
    val_avail: Sequence[SplitEntry],
    matches_csv: Path,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_b1_train_windows: int,
    dino_tau_t: float,
    bootstrap_resamples: int,
    seed: int,
    allow_uncentered: bool = False,
) -> tuple[dict[str, object], dict[str, SeriesScoreTuple]]:
    """Zero-retrain DINO prototype audit + unwhitened B1 PCA64 readouts on an existing v4 ckpt."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    center_buf = model.dino_head.get_buffer("center").detach().float()
    center_l2_norm = float(torch.linalg.norm(center_buf).item())
    center_max_abs = float(center_buf.abs().max().item()) if center_buf.numel() > 0 else 0.0
    if center_max_abs == 0.0 and float(dino_tau_t) < 0.08 and not allow_uncentered:
        raise ValueError(
            "v4_dino_audit detected an all-zero dino_head.center with sharp teacher temperature "
            f"tau_t={dino_tau_t}. Load stage1_ema_target.safetensors (not "
            "stage1_online.safetensors) or pass --allow-uncentered explicitly."
        )

    series_scores: dict[str, SeriesScoreTuple] = {}
    match_team_ids: dict[int, tuple[int, int]] = {
        r.match_id: (r.radiant_team_id, r.dire_team_id) for r in load_match_records(matches_csv)
    }

    b1_tr = _collect_b1(store, train_avail, seed=seed)
    # Dense strided val windows for contiguous Markov transitions; subsampled gallery for B1.
    b1_va_dense = _collect_b1_dense(store, val_avail)
    b1_va = sample_b1_gallery(b1_va_dense, distractor_ratio=5, seed=seed + 2)
    if len(b1_tr) > max_b1_train_windows:
        rng = np.random.default_rng(seed)
        sel = sorted(rng.choice(len(b1_tr), size=max_b1_train_windows, replace=False).tolist())
        b1_tr_fit = [b1_tr[i] for i in sel]
    else:
        b1_tr_fit = b1_tr
    tr_b1_items = [(w.match_id, w.start_frame) for w in b1_tr_fit]
    va_b1_items = [(w.match_id, w.start_frame) for w in b1_va]

    b1_results: dict[str, object] = {}
    dino_audit: dict[str, object] = {}
    eval_val_rankme = 0.0
    for mask_tags, mode_key in ((False, "full_stream"), (True, "event_tag_masked")):
        tr_f = extract_v4_window_features(
            model,
            store,
            tr_b1_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            mask_event_tags=mask_tags,
            num_workers=num_workers,
        )
        va_f = extract_v4_window_features(
            model,
            store,
            va_b1_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            mask_event_tags=mask_tags,
            num_workers=num_workers,
        )
        if not mask_tags and va_f.z_full.shape[0] >= 2:
            eval_val_rankme = compute_rankme(va_f.z_full)

        sw_z = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(tr_f.z_sym)
        va_z_sw = sw_z.transform(va_f.z_sym)
        tr_ms = build_v4_b1_multiscale_sym(tr_f)
        va_ms = build_v4_b1_multiscale_sym(va_f)
        sw_ms = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(tr_ms)
        va_ms_sw = sw_ms.transform(va_ms)
        unw_pca = fit_transform_v4_b1_unwhitened_pca(tr_f, va_f, n_components=64)

        b1_results[mode_key] = {
            "native_z_sym": evaluate_b1_retrieval_with_breakdown(
                va_f.z_sym,
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "native_z_sym_soft_whiten": evaluate_b1_retrieval_with_breakdown(
                va_z_sw,
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "multiscale_z_sym_soft_whiten": evaluate_b1_retrieval_with_breakdown(
                va_ms_sw,
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "z_sym_pca64": evaluate_b1_retrieval_with_breakdown(
                unw_pca["z_sym_pca64"],
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "z_sym_absdiff_pca64": evaluate_b1_retrieval_with_breakdown(
                unw_pca["z_sym_absdiff_pca64"],
                b1_va,
                mode_name=mode_key,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
        }
        tag = "b1_masked" if mask_tags else "b1_full"
        r5_ms, ap_ms, qs_ms = _b1_per_query_scores(va_ms_sw, b1_va)
        series_scores[f"{tag}_r5"] = aggregate_per_series(r5_ms, qs_ms)
        series_scores[f"{tag}_map"] = aggregate_per_series(ap_ms, qs_ms)
        r5_pca, ap_pca, qs_pca = _b1_per_query_scores(unw_pca["z_sym_absdiff_pca64"], b1_va)
        series_scores[f"{tag}_pca64_r5"] = aggregate_per_series(r5_pca, qs_pca)
        series_scores[f"{tag}_pca64_map"] = aggregate_per_series(ap_pca, qs_pca)

        dino_audit[mode_key] = evaluate_dino_prototypes(
            model,
            store,
            b1_va_dense,
            tau_t=dino_tau_t,
            batch_size=batch_size,
            device=device,
            mask_event_tags=mask_tags,
            num_workers=num_workers,
            match_team_ids=match_team_ids,
            expected_step_s=DEFAULT_STRIDE_S,
            allow_uncentered=allow_uncentered,
        )

    return (
        {
            "eval_val_rankme": eval_val_rankme,
            "dino_center_l2_norm": center_l2_norm,
            "dino_center_max_abs": center_max_abs,
            "b1_dual_mode": b1_results,
            "dino_prototype_audit": dino_audit,
        },
        series_scores,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm",
        type=str,
        required=True,
        choices=(
            "v4_pro",
            "v4_full740",
            "lgbm_reg_v2",
            "lgbm_rich_v2",
            "flat_stmae_v2",
            "supervised_e2e_v4",
            "v4_finetune",
            "v4_dino_audit",
            "compare_d7",
        ),
    )
    parser.add_argument("--split-name", type=str, default="split_b_cross_patch")
    parser.add_argument("--profile", type=str, default="full_740_v2")
    parser.add_argument("--eval-split", type=str, default="val")
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--eval-ema", action="store_true")
    parser.add_argument(
        "--ssl-pool",
        type=str,
        choices=("v4_pro", "v4_full740"),
        default="v4_pro",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-matches", type=int, default=16)
    parser.add_argument("--segments-per-match", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--e2e-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda-fut-delta", type=float, default=0.5)
    parser.add_argument("--lambda-koleo", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-b1-train-windows", type=int, default=30000)
    parser.add_argument("--lgbm-estimators", type=int, default=400)
    parser.add_argument("--lgbm-jobs", type=int, default=4)
    parser.add_argument("--e2e-epochs", type=int, default=12)
    parser.add_argument("--e2e-lr-grid", type=str, default="3e-5,1e-4,3e-4")
    parser.add_argument("--backbone-dropout", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--no-augment-t-swap", action="store_true")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--l0-lr-mult", type=float, default=0.1)
    parser.add_argument("--l1-lr-mult", type=float, default=0.33)
    parser.add_argument("--head-lr-mult", type=float, default=1.0)
    parser.add_argument("--freeze-l0-except-entity-pma", action="store_true")
    parser.add_argument("--permute-slots-train", action="store_true")
    parser.add_argument("--causal-prob", type=float, default=0.35)
    parser.add_argument("--dino-tau-t", type=float, default=0.04)
    parser.add_argument("--allow-uncentered", action="store_true")
    parser.add_argument("--attentive-epochs", type=int, default=20)
    parser.add_argument("--subsample-seeds", type=str, default="0")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--num-permutations", type=int, default=10000)
    parser.add_argument("--rank-num-permutations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    # compare_d7 arguments
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--candidate-dirs", type=Path, nargs="+", default=None)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arm = cast(Stage3Arm, args.arm)

    if arm == "compare_d7":
        if args.baseline_dir is None or not args.candidate_dirs:
            raise ValueError("compare_d7 requires --baseline-dir and --candidate-dirs")
        out_dir = create_output_dir(args.results_root / "stage3_v4" / args.run_name)
        d7_summary = run_compare_d7(
            args.baseline_dir,
            args.candidate_dirs,
            num_permutations=args.num_permutations,
            rank_num_permutations=args.rank_num_permutations,
            bootstrap_resamples=args.bootstrap_resamples,
            alpha=args.alpha,
            seed=args.seed,
        )
        write_json(out_dir / "summary.json", d7_summary)
        write_json(
            out_dir / "manifest.json",
            {
                "arm": arm,
                "git_sha": _git_sha(),
                "timestamp_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "baseline_dir": str(args.baseline_dir.expanduser().resolve()),
                "candidate_dirs": [str(p.expanduser().resolve()) for p in args.candidate_dirs],
            },
        )
        n_rej = d7_summary["num_rejected"]
        n_hyp = d7_summary["num_hypotheses"]
        n_imp = d7_summary["num_significant_improvements"]
        n_reg = d7_summary["num_significant_regressions"]
        print(
            f"[D7] Compared {len(args.candidate_dirs)} candidate(s) vs {args.baseline_dir.name}: "
            f"{n_rej}/{n_hyp} rejected ({n_imp} imp, {n_reg} reg) at alpha={args.alpha}",
            flush=True,
        )
        return

    enforce_stage3_governance(args.split_name, args.profile, args.eval_split)
    subsample_seeds = _parse_subsample_seeds(args.subsample_seeds)
    e2e_lr_grid = _parse_float_grid(args.e2e_lr_grid)
    augment_t_swap = not bool(args.no_augment_t_swap)

    if arm == "v4_finetune" and args.init_checkpoint is None:
        raise ValueError("v4_finetune requires --init-checkpoint")
    if arm == "v4_dino_audit" and args.ckpt is None:
        raise ValueError("v4_dino_audit requires --ckpt")

    t0 = time.perf_counter()
    seed_everything(args.seed, deterministic_algorithms=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    storage = get_storage_paths(args.storage_root)

    # Validate checkpoint directory non-existence BEFORE creating out_dir so a collision
    # never leaves an empty results folder on disk.
    planned_ckpt_dir: Path | None = None
    if arm in ("v4_pro", "v4_full740", "flat_stmae_v2") and args.ckpt is None:
        ckpt_candidate = (
            (storage.checkpoints_dir / "stage3_v4" / args.run_name).expanduser().resolve()
        )
        if ckpt_candidate.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing checkpoint directory: {ckpt_candidate}"
            )
        planned_ckpt_dir = ckpt_candidate

    out_dir = create_output_dir(args.results_root / "stage3_v4" / args.run_name)
    store = ShardedMatchStore(storage.shards_dir / args.profile)

    train_core = load_split_entries(
        storage.splits_manifest, args.split_name, "train", stage=3, core_pro_only=True
    )
    val_core = load_split_entries(
        storage.splits_manifest, args.split_name, "val", stage=3, core_pro_only=True
    )
    _assert_patch_740_only(train_core, "train_core")
    _assert_patch_740_only(val_core, "val_core")

    train_avail = [e for e in train_core if store.has_match(e["match_id"])]
    val_avail = [e for e in val_core if store.has_match(e["match_id"])]
    tr_fit_entries, tr_tune_entries = _split_train_chronological_by_series(
        train_avail, tune_fraction=0.15
    )

    model_cfg = MOBA2VecV4Config(
        hero_dim=store.hero_dim,
        map_dim=store.map_dim,
        global_dim=store.global_dim,
        max_map_tokens=store.max_map_tokens,
    )

    summary: dict[str, object] = {
        "arm": arm,
        "split_name": args.split_name,
        "profile": args.profile,
        "eval_split": args.eval_split,
        "schema_version": store.schema_version,
        "n_core_train_matches": len(train_avail),
        "n_train_fit_matches": len(tr_fit_entries),
        "n_train_tune_matches": len(tr_tune_entries),
        "n_val_matches": len(val_avail),
        "seed": args.seed,
        "subsample_seeds": subsample_seeds,
    }
    raw_preds: dict[str, RawPredTuple] = {}

    if arm in ("v4_pro", "v4_full740"):
        ssl_mids, ssl_counts = select_v4_ssl_train_match_ids(storage.splits_manifest, store, arm)
        val_mids = [e["match_id"] for e in val_avail]
        model = MOBA2VecV4(model_cfg)
        summary["num_params"] = count_parameters(model)
        summary["ssl_pool"] = ssl_counts
        summary["lambda_fut_delta"] = float(args.lambda_fut_delta)
        summary["lambda_koleo"] = float(args.lambda_koleo)
        trained_val_rankme: float | None = None

        if args.ckpt is not None:
            ckpt_path, weights_kind = _resolve_v4_checkpoint_path(
                args.ckpt, eval_ema=bool(args.eval_ema)
            )
            load_checkpoint_safetensors(model, ckpt_path, device)
            summary["loaded_checkpoint"] = str(ckpt_path)
            summary["evaluated_weights"] = weights_kind
        else:
            assert planned_ckpt_dir is not None
            ckpt_dir = create_output_dir(planned_ckpt_dir)
            t_cfg = V4TrainConfig(
                epochs=args.epochs,
                batch_matches=args.batch_matches,
                segments_per_match=args.segments_per_match,
                lr=args.lr,
                lambda_fut_delta=args.lambda_fut_delta,
                lambda_koleo=args.lambda_koleo,
                num_workers=args.num_workers,
                seed=args.seed,
            )
            history = train_moba2vec_v4(
                model,
                store,
                ssl_mids,
                val_mids,
                t_cfg,
                device=device,
                checkpoint_dir=ckpt_dir,
            )
            write_json(out_dir / "history.json", {"epochs": history})
            summary["final_epoch"] = history[-1] if history else {}
            summary["checkpoint_dir"] = str(ckpt_dir)
            if history:
                trained_val_rankme = float(history[-1].get("val_rankme", 0.0))
            if args.eval_ema:
                load_checkpoint_safetensors(
                    model, ckpt_dir / "stage1_ema_target.safetensors", device
                )
                summary["evaluated_weights"] = "ema"
            else:
                summary["evaluated_weights"] = "online"

        eval_res, series_scores, raw_preds = _eval_v4_model(
            model,
            store,
            train_avail,
            tr_fit_entries,
            tr_tune_entries,
            val_avail,
            storage.matches_csv,
            device=device,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            max_b1_train_windows=args.max_b1_train_windows,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
            subsample_seeds=subsample_seeds,
            attentive_epochs=args.attentive_epochs,
        )
        summary.update(eval_res)
        val_rankme = (
            trained_val_rankme
            if trained_val_rankme is not None
            else float(cast(float, eval_res.get("eval_val_rankme", 0.0)))
        )
        rankme_thresh = 0.25 * float(model_cfg.d_seg)
        summary["val_rankme"] = val_rankme
        summary["rankme_gate_threshold"] = rankme_thresh
        summary["rankme_gate_passed"] = bool(val_rankme >= rankme_thresh)
    elif arm in ("lgbm_reg_v2", "lgbm_rich_v2"):
        is_rich = arm == "lgbm_rich_v2"
        eval_res, series_scores, raw_preds = _run_arm_lgbm_v2(
            store,
            train_avail,
            tr_fit_entries,
            tr_tune_entries,
            val_avail,
            rich_features=is_rich,
            augment_t_swap=(is_rich and augment_t_swap),
            symmetrize_pca_t_swap=(is_rich and augment_t_swap),
            max_b1_train_windows=args.max_b1_train_windows,
            lgbm_estimators=args.lgbm_estimators,
            lgbm_jobs=args.lgbm_jobs,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
            subsample_seeds=subsample_seeds,
        )
        summary.update(eval_res)
    elif arm == "flat_stmae_v2":
        flat_cfg = FlatSTMAEConfig.for_schema(
            store.schema_version,
            include_edges_cl=True,
            permute_slots_train=bool(args.permute_slots_train),
        )
        flat_model = FlatSTMAE(flat_cfg)
        summary["num_params"] = count_parameters(flat_model)
        summary["permute_slots_train"] = bool(args.permute_slots_train)
        summary["causal_prob"] = float(args.causal_prob)
        ssl_pool_arm = cast(Literal["v4_pro", "v4_full740"], args.ssl_pool)
        summary["ssl_pool_arm"] = ssl_pool_arm
        trained_flat_rankme: float | None = None
        trained_flat_align: float | None = None
        trained_flat_unif: float | None = None
        if args.ckpt is not None:
            ckpt_path = args.ckpt.expanduser().resolve()
            if ckpt_path.is_dir():
                ckpt_path = ckpt_path / "flat_stmae_final.safetensors"
            load_checkpoint_safetensors(flat_model, ckpt_path, device)
            summary["loaded_checkpoint"] = str(ckpt_path)
        else:
            assert planned_ckpt_dir is not None
            ckpt_dir = create_output_dir(planned_ckpt_dir)
            ssl_mids, ssl_counts = select_v4_ssl_train_match_ids(
                storage.splits_manifest, store, ssl_pool_arm
            )
            summary["ssl_pool"] = ssl_counts
            val_mids = [e["match_id"] for e in val_avail]
            st_cfg = Stage1TrainConfig(
                epochs=args.epochs,
                batch_matches=args.batch_matches,
                segments_per_match=args.segments_per_match,
                lr=args.lr,
                suffix_prob=0.50,
                causal_prob=args.causal_prob,
                enable_t_swap=True,
                permute_slots_train=bool(args.permute_slots_train),
                num_workers=args.num_workers,
                seed=args.seed,
            )
            history = train_flat_stmae(
                flat_model,
                store,
                ssl_mids,
                val_mids,
                st_cfg,
                device=device,
                checkpoint_dir=ckpt_dir,
            )
            write_json(out_dir / "history.json", {"epochs": history})
            summary["final_epoch"] = history[-1] if history else {}
            summary["checkpoint_dir"] = str(ckpt_dir)
            if history:
                trained_flat_rankme = float(history[-1].get("val_rankme", 0.0))
                trained_flat_align = float(history[-1].get("val_alignment", 0.0))
                trained_flat_unif = float(history[-1].get("val_uniformity", 0.0))

        eval_res, series_scores, raw_preds = _eval_flat_stmae_v2(
            flat_model,
            store,
            train_avail,
            tr_fit_entries,
            tr_tune_entries,
            val_avail,
            storage.matches_csv,
            device=device,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            max_b1_train_windows=args.max_b1_train_windows,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
            subsample_seeds=subsample_seeds,
        )
        summary.update(eval_res)
        val_rankme = (
            trained_flat_rankme
            if trained_flat_rankme is not None
            else float(cast(float, eval_res.get("eval_val_rankme", 0.0)))
        )
        val_align = (
            trained_flat_align
            if trained_flat_align is not None
            else float(cast(float, eval_res.get("eval_val_alignment", 0.0)))
        )
        val_unif = (
            trained_flat_unif
            if trained_flat_unif is not None
            else float(cast(float, eval_res.get("eval_val_uniformity", 0.0)))
        )
        rankme_thresh = 0.25 * float(flat_cfg.d_model)
        summary["val_rankme"] = val_rankme
        summary["rankme_gate_threshold"] = rankme_thresh
        summary["rankme_gate_passed"] = bool(val_rankme >= rankme_thresh)
        summary["val_alignment"] = val_align
        summary["val_uniformity"] = val_unif
    elif arm in ("supervised_e2e_v4", "v4_finetune"):
        init_ckpt: Path | None = None
        if arm == "v4_finetune":
            assert args.init_checkpoint is not None
            init_ckpt, weights_kind = _resolve_v4_checkpoint_path(
                args.init_checkpoint, eval_ema=bool(args.eval_ema)
            )
            summary["init_checkpoint"] = str(init_ckpt)
            summary["init_weights"] = weights_kind
        eval_res, series_scores, raw_preds = _run_arm_supervised_e2e(
            model_cfg,
            store,
            tr_fit_entries,
            tr_tune_entries,
            val_avail,
            device=device,
            epochs=args.e2e_epochs,
            batch_size=args.e2e_batch_size,
            lr_grid=e2e_lr_grid,
            augment_t_swap=augment_t_swap,
            backbone_dropout=args.backbone_dropout,
            warmup_epochs=args.warmup_epochs,
            init_checkpoint_path=init_ckpt,
            l0_lr_mult=args.l0_lr_mult,
            l1_lr_mult=args.l1_lr_mult,
            head_lr_mult=args.head_lr_mult,
            freeze_l0_except_entity_pma=bool(args.freeze_l0_except_entity_pma),
            num_workers=args.num_workers,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
            subsample_seeds=subsample_seeds,
        )
        summary.update(eval_res)
    elif arm == "v4_dino_audit":
        assert args.ckpt is not None
        # Default to stage1_ema_target.safetensors where DINO EMA center updates are stored.
        ckpt_path, weights_kind = _resolve_v4_checkpoint_path(args.ckpt, eval_ema=True)
        model = MOBA2VecV4(model_cfg)
        load_checkpoint_safetensors(model, ckpt_path, device)
        summary["num_params"] = count_parameters(model)
        summary["loaded_checkpoint"] = str(ckpt_path)
        summary["checkpoint_source"] = ckpt_path.name
        summary["evaluated_weights"] = weights_kind
        eval_res, series_scores = _run_arm_v4_dino_audit(
            model,
            store,
            train_avail,
            val_avail,
            storage.matches_csv,
            device=device,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            max_b1_train_windows=args.max_b1_train_windows,
            dino_tau_t=args.dino_tau_t,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
            allow_uncentered=bool(args.allow_uncentered),
        )
        summary.update(eval_res)
    else:
        raise ValueError(f"Unsupported arm: {arm!r}")

    save_series_scores(out_dir / "series_scores.npz", series_scores)
    if raw_preds:
        save_raw_predictions(out_dir / "raw_predictions.npz", raw_preds)
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    write_json(out_dir / "summary.json", summary)
    write_json(
        out_dir / "manifest.json",
        {
            "arm": arm,
            "git_sha": _git_sha(),
            "timestamp_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "device": str(device),
            "split_name": args.split_name,
            "profile": args.profile,
            "eval_split": args.eval_split,
            "seed": args.seed,
        },
    )
    print(f"[Stage3:{arm}] Complete in {summary['elapsed_s']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
