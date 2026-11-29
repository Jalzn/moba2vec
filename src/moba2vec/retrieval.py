"""Benchmarks 1 (Dual-Mode), 2 (Noise Robustness), and 3 (Team Fingerprinting)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from moba2vec.archetypes import ArchetypeWindow
from moba2vec.metrics import (
    average_precision_from_relevances,
    cluster_bootstrap_ci,
    compute_linear_cka,
    recall_at_k,
    reciprocal_rank,
)


@dataclass(frozen=True)
class MatchStyleRecord:
    """Metadata for one match in Benchmark 3 (Team Style Fingerprinting)."""

    match_id: int
    series_group_id: str
    team_id: int
    start_ts_days: float
    duration_s: int
    won: bool
    hero_ids: frozenset[int]


def _cosine_sim_matrix(
    queries: NDArray[np.floating],
    gallery: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Exact cosine similarity via PyTorch matmul (runs in <0.2ms on GPU/CPU for 15k items)."""
    q = torch.nn.functional.normalize(
        torch.from_numpy(np.asarray(queries, dtype=np.float32)), dim=-1
    )
    g = torch.nn.functional.normalize(
        torch.from_numpy(np.asarray(gallery, dtype=np.float32)), dim=-1
    )
    return torch.matmul(q, g.T).numpy()


def evaluate_b1_retrieval(
    embeddings: NDArray[np.floating],
    windows: Sequence[ArchetypeWindow],
    *,
    mode_name: str,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Evaluate Benchmark 1 (Tactical Moment Retrieval) excluding same match_id & series_group_id.

    Graded relevance for NDCG@10:
      - 2.0: same non-neutral archetype AND same outcome_bucket
      - 1.0: same non-neutral archetype
      - 0.0: different archetype or neutral
    """
    n = len(windows)
    if embeddings.shape[0] != n or n == 0:
        raise ValueError("embeddings and windows must be non-empty and aligned")

    sim = _cosine_sim_matrix(embeddings, embeddings)
    match_arr = np.array([w.match_id for w in windows], dtype=np.int64)
    series_arr = np.array([w.series_group_id for w in windows], dtype=object)
    arch_arr = np.array([w.archetype_id for w in windows], dtype=np.int64)
    bucket_arr = np.array([w.outcome_bucket for w in windows], dtype=np.int64)
    query_indices = [i for i, w in enumerate(windows) if w.archetype != "neutral"]

    r1_vals: list[float] = []
    r5_vals: list[float] = []
    r10_vals: list[float] = []
    r20_vals: list[float] = []
    ap_vals: list[float] = []
    mrr_vals: list[float] = []
    ndcg10_vals: list[float] = []
    q_series: list[str] = []

    for qi in query_indices:
        qw = windows[qi]
        valid = (match_arr != qw.match_id) & (series_arr != qw.series_group_id)
        valid_idx = np.flatnonzero(valid)
        if valid_idx.size == 0:
            continue

        same_arch = arch_arr[valid_idx] == qw.archetype_id
        if not bool(np.any(same_arch)):
            continue

        scores = sim[qi, valid_idx]
        order = np.argsort(-scores, kind="stable")
        sa_ord = same_arch[order]
        sb_ord = bucket_arr[valid_idx[order]] == qw.outcome_bucket
        rels_arr = np.where(sa_ord, np.where(sb_ord, 2.0, 1.0), 0.0)

        # Fast exact ranking metrics
        pos_ranks = np.flatnonzero(rels_arr > 0.0) + 1
        first_rank = int(pos_ranks[0])
        r1_vals.append(1.0 if first_rank <= 1 else 0.0)
        r5_vals.append(1.0 if first_rank <= 5 else 0.0)
        r10_vals.append(1.0 if first_rank <= 10 else 0.0)
        r20_vals.append(1.0 if first_rank <= 20 else 0.0)
        mrr_vals.append(1.0 / float(first_rank))
        hits = np.arange(1, pos_ranks.size + 1, dtype=np.float64)
        ap_vals.append(float(np.mean(hits / pos_ranks.astype(np.float64))))
        # Exact NDCG@10 on top-10 + ideal top-10 (since grades are only {0, 1, 2})
        top10 = rels_arr[:10].tolist()
        n_two = int(np.sum(rels_arr == 2.0))
        n_one = int(np.sum(rels_arr == 1.0))
        ideal_len = min(10, int(rels_arr.size))
        ideal = ([2.0] * min(ideal_len, n_two)) + ([1.0] * max(0, min(ideal_len - n_two, n_one)))
        ideal.extend([0.0] * max(0, ideal_len - len(ideal)))
        dcg = sum(((2.0**rel) - 1.0) / float(np.log2(i + 2.0)) for i, rel in enumerate(top10))
        idcg = sum(((2.0**rel) - 1.0) / float(np.log2(i + 2.0)) for i, rel in enumerate(ideal))
        ndcg10_vals.append((dcg / idcg) if idcg > 0.0 else 0.0)
        q_series.append(qw.series_group_id)

    if not q_series:
        return {"mode": mode_name, "num_queries": 0}

    map_ci = cluster_bootstrap_ci(ap_vals, q_series, num_resamples=bootstrap_resamples, seed=seed)
    r5_ci = cluster_bootstrap_ci(r5_vals, q_series, num_resamples=bootstrap_resamples, seed=seed)
    ndcg_ci = cluster_bootstrap_ci(
        ndcg10_vals, q_series, num_resamples=bootstrap_resamples, seed=seed
    )

    return {
        "mode": mode_name,
        "num_queries": len(q_series),
        "num_series": map_ci.n_series,
        "recall_at_1": float(np.mean(r1_vals)),
        "recall_at_5": r5_ci.mean,
        "recall_at_5_ci95": [r5_ci.ci_low, r5_ci.ci_high],
        "recall_at_10": float(np.mean(r10_vals)),
        "recall_at_20": float(np.mean(r20_vals)),
        "mAP": map_ci.mean,
        "mAP_ci95": [map_ci.ci_low, map_ci.ci_high],
        "mrr": float(np.mean(mrr_vals)),
        "ndcg_at_10": ndcg_ci.mean,
        "ndcg_at_10_ci95": [ndcg_ci.ci_low, ndcg_ci.ci_high],
    }


def evaluate_b1_dual_mode(
    full_embeddings: NDArray[np.floating],
    masked_embeddings: NDArray[np.floating],
    windows: Sequence[ArchetypeWindow],
    *,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Enforce AGENTS.md Rule 5: B1 always reports Full-Stream AND Event-Tag-Masked side by side."""
    return {
        "full_stream": evaluate_b1_retrieval(
            full_embeddings,
            windows,
            mode_name="full_stream",
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        ),
        "event_tag_masked": evaluate_b1_retrieval(
            masked_embeddings,
            windows,
            mode_name="event_tag_masked",
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        ),
    }


def evaluate_b2_perturbation_retrieval(
    gallery_embeddings: NDArray[np.floating],
    perturbed_query_embeddings: NDArray[np.floating],
    target_gallery_indices: Sequence[int],
    query_series_ids: Sequence[str],
    *,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Evaluate Benchmark 2 (Play2vec-style self-retrieval under noise/perturbations)."""
    n_gal = gallery_embeddings.shape[0]
    sim = _cosine_sim_matrix(perturbed_query_embeddings, gallery_embeddings)

    r1: list[float] = []
    r5: list[float] = []
    r10: list[float] = []
    mrr_list: list[float] = []
    nmr_list: list[float] = []

    for qi, tgt in enumerate(target_gallery_indices):
        scores = sim[qi]
        tgt_score = float(scores[tgt])
        rank = int(np.sum(scores > tgt_score)) + 1
        r1.append(1.0 if rank <= 1 else 0.0)
        r5.append(1.0 if rank <= 5 else 0.0)
        r10.append(1.0 if rank <= 10 else 0.0)
        mrr_list.append(1.0 / float(rank))
        nmr_list.append(float(rank) / float(max(1, n_gal)))

    r5_ci = cluster_bootstrap_ci(r5, query_series_ids, num_resamples=bootstrap_resamples, seed=seed)
    return {
        "num_queries": len(target_gallery_indices),
        "gallery_size": n_gal,
        "recall_at_1": float(np.mean(r1)),
        "recall_at_5": r5_ci.mean,
        "recall_at_5_ci95": [r5_ci.ci_low, r5_ci.ci_high],
        "recall_at_10": float(np.mean(r10)),
        "mrr": float(np.mean(mrr_list)),
        "nmr": float(np.mean(nmr_list)),
    }


def _hero_jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return float(len(a & b)) / float(union) if union > 0 else 0.0


def evaluate_b3_team_fingerprinting(
    match_embeddings: NDArray[np.floating],
    records: Sequence[MatchStyleRecord],
    *,
    draft_embeddings: NDArray[np.floating] | None = None,
    economy_embeddings: NDArray[np.floating] | None = None,
    stationary_window_days: float = 45.0,
    max_draft_jaccard: float = 0.20,
    max_duration_diff_s: int = 300,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Evaluate Benchmark 3a (Cross-Series) and 3b (Confounder-Controlled) + Linear CKA."""
    sim = _cosine_sim_matrix(match_embeddings, match_embeddings)

    def _run_subset(confounder_controlled: bool) -> dict[str, object]:
        r5_vals: list[float] = []
        ap_vals: list[float] = []
        mrr_vals: list[float] = []
        q_series: list[str] = []

        for qi, qr in enumerate(records):
            scores = sim[qi].copy()
            valid_mask = np.zeros(len(records), dtype=np.bool_)
            for gj, gr in enumerate(records):
                if gr.match_id == qr.match_id or gr.series_group_id == qr.series_group_id:
                    continue
                if abs(gr.start_ts_days - qr.start_ts_days) > stationary_window_days:
                    continue
                if confounder_controlled:
                    if gr.won != qr.won:
                        continue
                    if abs(gr.duration_s - qr.duration_s) > max_duration_diff_s:
                        continue
                    if _hero_jaccard(qr.hero_ids, gr.hero_ids) > max_draft_jaccard:
                        continue
                valid_mask[gj] = True

            cand_idx = np.flatnonzero(valid_mask)
            if cand_idx.size == 0:
                continue
            cand_scores = scores[cand_idx]
            order = cand_idx[np.argsort(-cand_scores)]
            rels = [1.0 if records[gj].team_id == qr.team_id else 0.0 for gj in order.tolist()]
            if not any(r > 0.0 for r in rels):
                continue

            r5_vals.append(recall_at_k(rels, 5))
            ap_vals.append(average_precision_from_relevances(rels))
            mrr_vals.append(reciprocal_rank(rels))
            q_series.append(qr.series_group_id)

        if not q_series:
            return {"num_queries": 0}

        map_ci = cluster_bootstrap_ci(
            ap_vals, q_series, num_resamples=bootstrap_resamples, seed=seed
        )
        return {
            "num_queries": len(q_series),
            "recall_at_5": float(np.mean(r5_vals)),
            "mAP": map_ci.mean,
            "mAP_ci95": [map_ci.ci_low, map_ci.ci_high],
            "mrr": float(np.mean(mrr_vals)),
        }

    out: dict[str, object] = {
        "b3a_cross_series": _run_subset(confounder_controlled=False),
        "b3b_confounder_controlled": _run_subset(confounder_controlled=True),
    }
    if draft_embeddings is not None:
        out["linear_cka_vs_draft"] = compute_linear_cka(match_embeddings, draft_embeddings)
    if economy_embeddings is not None:
        out["linear_cka_vs_economy"] = compute_linear_cka(match_embeddings, economy_embeddings)
    return out
