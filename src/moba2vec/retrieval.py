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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_t = torch.nn.functional.normalize(
        torch.from_numpy(np.asarray(embeddings, dtype=np.float32)).to(device), dim=-1
    )
    series_vocab: dict[str, int] = {}
    series_ids_int: list[int] = []
    for w in windows:
        sid = series_vocab.get(w.series_group_id)
        if sid is None:
            sid = len(series_vocab)
            series_vocab[w.series_group_id] = sid
        series_ids_int.append(sid)

    match_t = torch.tensor([w.match_id for w in windows], dtype=torch.int64, device=device)
    series_t = torch.tensor(series_ids_int, dtype=torch.int64, device=device)
    arch_t = torch.tensor([w.archetype_id for w in windows], dtype=torch.int64, device=device)
    bucket_t = torch.tensor([w.outcome_bucket for w in windows], dtype=torch.int64, device=device)
    query_indices = [i for i, w in enumerate(windows) if w.archetype != "neutral"]

    r1_vals: list[float] = []
    r5_vals: list[float] = []
    r10_vals: list[float] = []
    r20_vals: list[float] = []
    ap_vals: list[float] = []
    mrr_vals: list[float] = []
    ndcg10_vals: list[float] = []
    q_series: list[str] = []

    ranks_t = torch.arange(1, n + 1, device=device, dtype=torch.float32).unsqueeze(0)
    k_top = min(10, n)
    discounts_t = 1.0 / torch.log2(torch.arange(2, k_top + 2, device=device, dtype=torch.float32))
    chunk_size = 128

    with torch.no_grad():
        for c0 in range(0, len(query_indices), chunk_size):
            chunk_q = query_indices[c0 : c0 + chunk_size]
            cq = torch.tensor(chunk_q, dtype=torch.long, device=device)
            sim_c = torch.matmul(q_t[cq], q_t.T)  # (C, N)
            invalid = (match_t[cq, None] == match_t[None, :]) | (
                series_t[cq, None] == series_t[None, :]
            )
            sim_c.masked_fill_(invalid, -1e9)
            order_c = torch.argsort(sim_c, dim=1, descending=True, stable=True)

            ord_invalid = invalid.gather(1, order_c)
            sa_ord = (arch_t[order_c] == arch_t[cq, None]) & (~ord_invalid)
            sb_ord = (bucket_t[order_c] == bucket_t[cq, None]) & sa_ord
            pos_cnt = sa_ord.sum(dim=1)
            has_pos = pos_cnt > 0
            if not bool(has_pos.any().item()):
                continue

            first_rank = sa_ord.to(torch.int8).argmax(dim=1) + 1  # (C,)
            r1_c = (first_rank <= 1).float()
            r5_c = (first_rank <= 5).float()
            r10_c = (first_rank <= 10).float()
            r20_c = (first_rank <= 20).float()
            mrr_c = 1.0 / first_rank.float()

            sa_f = sa_ord.float()
            cum_hits = sa_f.cumsum(dim=1)
            ap_c = ((cum_hits / ranks_t) * sa_f).sum(dim=1) / pos_cnt.float().clamp(min=1.0)

            top_rel = sa_ord[:, :k_top].float() + sb_ord[:, :k_top].float()
            dcg_c = ((torch.pow(2.0, top_rel) - 1.0) * discounts_t[None, :]).sum(dim=1)

            n_two = sb_ord.sum(dim=1).cpu().tolist()
            n_one = (sa_ord & (~sb_ord)).sum(dim=1).cpu().tolist()
            n_val = (~ord_invalid).sum(dim=1).cpu().tolist()
            has_pos_l = has_pos.cpu().tolist()
            r1_l = r1_c.cpu().tolist()
            r5_l = r5_c.cpu().tolist()
            r10_l = r10_c.cpu().tolist()
            r20_l = r20_c.cpu().tolist()
            ap_l = ap_c.cpu().tolist()
            mrr_l = mrr_c.cpu().tolist()
            dcg_l = dcg_c.cpu().tolist()
            disc_l = discounts_t.cpu().tolist()

            for li, qi in enumerate(chunk_q):
                if not has_pos_l[li]:
                    continue
                ideal_len = min(k_top, int(n_val[li]))
                t2 = min(ideal_len, int(n_two[li]))
                t1 = max(0, min(ideal_len - t2, int(n_one[li])))
                idcg = sum(3.0 * disc_l[i] for i in range(t2)) + sum(
                    1.0 * disc_l[i] for i in range(t2, t2 + t1)
                )
                r1_vals.append(float(r1_l[li]))
                r5_vals.append(float(r5_l[li]))
                r10_vals.append(float(r10_l[li]))
                r20_vals.append(float(r20_l[li]))
                ap_vals.append(float(ap_l[li]))
                mrr_vals.append(float(mrr_l[li]))
                ndcg10_vals.append((float(dcg_l[li]) / idcg) if idcg > 0.0 else 0.0)
                q_series.append(windows[qi].series_group_id)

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
