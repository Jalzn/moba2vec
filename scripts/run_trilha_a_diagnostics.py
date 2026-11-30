#!/usr/bin/env python3
"""Trilha A scientific diagnostics, baseline fairness controls, patch-shift audit, and case study.

Preserves strict governance:
- All fairness controls (LightGBM-Reg, MLP B4b probe, B3 Sinkhorn OT, B1 per-archetype & strict
  masking) run exclusively on split_b_cross_patch.val (100% Patch 7.40).
- Patch shift audit computes label-free descriptive statistics comparing Patch 7.40 vs 7.41.
- Qualitative case study uses the frozen Stage-4 MOBA2Vec v3 checkpoint and 7.40-trained probes
  to export one real Patch 7.41 teamfight with 1 Hz trajectories and cross-patch Event-Tag-Masked
  retrieval neighbors for visualization.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from moba2vec.archetypes import (
    ARCHETYPE_NAMES,
    B4B_OBJECTIVE_NAMES,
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
    extract_window_tabular_features,
    fit_pca_retrieval_embeddings,
)
from moba2vec.config import create_output_dir, get_storage_paths, write_json
from moba2vec.dataset import ShardedMatchStore, apply_ablation_and_masks
from moba2vec.determinism import seed_everything
from moba2vec.metrics import (
    average_precision_from_relevances,
    binary_prob_metrics,
    cluster_bootstrap_ci,
    compute_linear_cka,
    recall_at_k,
    reciprocal_rank,
)
from moba2vec.model import MOBA2VecConfig, MOBA2VecStage1
from moba2vec.probes import series_subsample_mask
from moba2vec.retrieval import (
    MatchStyleRecord,
    evaluate_b1_retrieval,
    evaluate_b3_team_fingerprinting,
)
from moba2vec.schema import (
    DEFAULT_STRIDE_S,
    DEFAULT_WINDOW_S,
    GLOBAL_INDEX,
    HERO_INDEX,
    MAP_INDEX,
    PREHORN_SECONDS,
    apply_t_swap_window,
)
from moba2vec.splits import SplitEntry, load_match_records, load_split_entries
from moba2vec.train import extract_window_embeddings, load_checkpoint_safetensors


def _split_train_for_probe_tuning(
    entries: Sequence[SplitEntry], tune_fraction: float = 0.15
) -> tuple[list[SplitEntry], list[SplitEntry]]:
    """Chronological series-level internal split for probe hyperparameter tuning."""
    ordered = sorted(entries, key=lambda e: (e["start_time_utc"], e["match_id"]))
    series_order: list[str] = []
    seen: set[str] = set()
    for e in ordered:
        sg = e["series_group_id"]
        if sg not in seen:
            seen.add(sg)
            series_order.append(sg)
    n_tune = max(1, int(round(len(series_order) * tune_fraction)))
    tune_set = set(series_order[-n_tune:])
    tr = [e for e in ordered if e["series_group_id"] not in tune_set]
    tu = [e for e in ordered if e["series_group_id"] in tune_set]
    if not tr:
        return ordered[:-1], ordered[-1:]
    return tr, tu


def _collect_samples(
    store: ShardedMatchStore,
    entries: Sequence[SplitEntry],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    stride_s: int = DEFAULT_STRIDE_S,
    b4b_step_s: int = 30,
    b1_distractor_ratio: int = 5,
    seed: int = 0,
) -> tuple[
    list[ArchetypeWindow],
    list[B4AWinProbSample],
    list[B4BVaepSample],
    list[B4CTeamfightSample],
]:
    b1_raw: list[ArchetypeWindow] = []
    b4a: list[B4AWinProbSample] = []
    b4b: list[B4BVaepSample] = []
    b4c: list[B4CTeamfightSample] = []
    for e in entries:
        mid = e["match_id"]
        sgid = e["series_group_id"]
        meta = store.match_info(mid)
        nf = meta["num_frames"]
        win = store.read_window(mid, 0, nf)
        b1_raw.extend(
            extract_b1_archetypes(
                mid,
                sgid,
                win.hero_x,
                win.map_x,
                win.map_mask.astype(np.uint8),
                win.global_x,
                window_s=window_s,
                stride_s=stride_s,
            )
        )
        b4a.extend(extract_b4a_winprob_samples(mid, sgid, nf, e["radiant_win"], window_s=window_s))
        b4b.extend(
            extract_b4b_vaep_samples(
                mid, sgid, win.hero_x, win.global_x, window_s=window_s, step_s=b4b_step_s
            )
        )
        b4c.extend(
            extract_b4c_teamfight_samples(mid, sgid, win.hero_x, win.global_x, window_s=window_s)
        )
    b1_gal = sample_b1_gallery(b1_raw, distractor_ratio=b1_distractor_ratio, seed=seed)
    return b1_gal, b4a, b4b, b4c


def _causal_items(
    mids: Sequence[int], qframes: Sequence[int], window_s: int
) -> list[tuple[int, int]]:
    return [(m, max(0, q - window_s + 1)) for m, q in zip(mids, qframes, strict=True)]


def _extract_tabular(
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    event_tag_masked: bool = False,
    strict_mask_tower_cum: bool = False,
) -> NDArray[np.float32]:
    rows: list[NDArray[np.float32]] = []
    tower_cum_idx = HERO_INDEX["asinh_tower_dmg_cum"]
    for mid, sf in items:
        win = store.read_window(mid, sf, window_s)
        if event_tag_masked:
            win = apply_ablation_and_masks(win, event_tag_masked=True)
        if strict_mask_tower_cum:
            hx = win.hero_x.copy()
            hx[:, :, tower_cum_idx] = 0.0
            win = type(win)(
                hero_x=hx,
                map_x=win.map_x,
                map_mask=win.map_mask,
                edges_cl=win.edges_cl,
                global_x=win.global_x,
            )
        rows.append(extract_window_tabular_features(win))
    return np.stack(rows, axis=0) if rows else np.zeros((0, 267), dtype=np.float32)


# ---------------------------------------------------------------------------
# Diag 1: Regularized + Early-Stopped + Platt-Calibrated LightGBM (val)
# ---------------------------------------------------------------------------
def _fit_eval_lgbm_reg_binary(
    x_tr: NDArray[np.float32],
    y_tr: NDArray[np.int64],
    tr_series: Sequence[str],
    x_va: NDArray[np.float32],
    y_va: NDArray[np.int64],
    x_ev: NDArray[np.float32],
    y_ev: NDArray[np.int64],
    ev_series: Sequence[str],
    *,
    label_fraction: float,
    seed: int = 0,
    n_jobs: int = 8,
    bootstrap_resamples: int = 2000,
) -> dict[str, object]:
    mask = series_subsample_mask(tr_series, label_fraction, seed)
    x_sub = x_tr[mask]
    y_sub = y_tr[mask]
    if np.unique(y_sub).size < 2:
        return {"skipped_single_class": True, "label_fraction": label_fraction}

    best_nll = float("inf")
    best_model: lgb.LGBMClassifier | None = None
    best_cfg: dict[str, float | int] = {}

    for leaves in (7, 15, 31):
        for reg_l in (1.0, 10.0, 50.0):
            for min_child in (20, 50, 100):
                mc = max(5, min(min_child, x_sub.shape[0] // 4))
                clf = lgb.LGBMClassifier(
                    n_estimators=400,
                    num_leaves=leaves,
                    learning_rate=0.03,
                    reg_lambda=reg_l,
                    min_child_samples=mc,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=seed,
                    n_jobs=n_jobs,
                    verbosity=-1,
                )
                clf.fit(
                    x_sub,
                    y_sub,
                    eval_set=[(x_va, y_va)],
                    callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
                )
                va_p = np.asarray(clf.predict_proba(x_va), dtype=np.float64)[:, 1]
                va_nll = binary_prob_metrics(y_va, va_p)["log_loss"]
                if va_nll < best_nll:
                    best_nll = va_nll
                    best_model = clf
                    best_cfg = {
                        "num_leaves": leaves,
                        "reg_lambda": reg_l,
                        "min_child_samples": mc,
                        "best_iteration": int(clf.best_iteration_ or 400),
                    }

    assert best_model is not None
    ev_p = np.asarray(best_model.predict_proba(x_ev), dtype=np.float64)[:, 1]
    raw_m = binary_prob_metrics(y_ev, ev_p)
    brier_ci = cluster_bootstrap_ci(
        ((ev_p - y_ev.astype(np.float64)) ** 2).tolist(),
        ev_series,
        num_resamples=bootstrap_resamples,
        seed=seed,
    )

    # Platt calibration (sigmoid on validation logits)
    va_p_best = np.asarray(best_model.predict_proba(x_va), dtype=np.float64)[:, 1]
    va_logits = np.log(
        np.clip(va_p_best, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(va_p_best, 1e-6, 1.0 - 1e-6))
    )
    ev_logits = np.log(np.clip(ev_p, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(ev_p, 1e-6, 1.0 - 1e-6)))
    cal = LogisticRegression(C=10.0, max_iter=200)
    cal.fit(va_logits.reshape(-1, 1), y_va)
    ev_p_cal = np.asarray(cal.predict_proba(ev_logits.reshape(-1, 1)), dtype=np.float64)[:, 1]
    cal_m = binary_prob_metrics(y_ev, ev_p_cal)

    return {
        "label_fraction": label_fraction,
        "best_cfg": best_cfg,
        "n_train": int(x_sub.shape[0]),
        "n_eval": int(y_ev.size),
        **raw_m,
        "brier_ci95": [brier_ci.ci_low, brier_ci.ci_high],
        "platt_calibrated": cal_m,
    }


# ---------------------------------------------------------------------------
# Diag 2: Frozen 2-layer MLP Probe for B4b VAEP (val)
# ---------------------------------------------------------------------------
def _fit_eval_mlp_b4b(
    x_tr: NDArray[np.float32],
    y_obj_tr: NDArray[np.int64],
    tr_series: Sequence[str],
    x_va: NDArray[np.float32],
    y_obj_va: NDArray[np.int64],
    x_ev: NDArray[np.float32],
    y_obj_ev: NDArray[np.int64],
    ev_series: Sequence[str],
    *,
    label_fraction: float,
    device: torch.device,
    seed: int = 0,
    hidden_dim: int = 128,
    epochs: int = 25,
    batch_size: int = 512,
) -> dict[str, object]:
    """Train one shared-trunk 2-layer MLP multi-label head over frozen embeddings."""
    seed_everything(seed, deterministic_algorithms=False)
    mask = series_subsample_mask(tr_series, label_fraction, seed)
    scaler = StandardScaler()
    x_tr_s = np.asarray(scaler.fit_transform(x_tr[mask].astype(np.float64)), dtype=np.float32)
    x_va_s = np.asarray(scaler.transform(x_va.astype(np.float64)), dtype=np.float32)
    x_ev_s = np.asarray(scaler.transform(x_ev.astype(np.float64)), dtype=np.float32)
    y_tr_f = y_obj_tr[mask].astype(np.float32)
    y_va_f = y_obj_va.astype(np.float32)

    dim = x_tr_s.shape[1]
    n_out = y_tr_f.shape[1]
    mlp = nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, hidden_dim),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(hidden_dim, n_out),
    ).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    xt_tr = torch.from_numpy(x_tr_s).to(device)
    yt_tr = torch.from_numpy(y_tr_f).to(device)
    xt_va = torch.from_numpy(x_va_s).to(device)
    yt_va = torch.from_numpy(y_va_f).to(device)
    xt_ev = torch.from_numpy(x_ev_s).to(device)

    best_va_loss = float("inf")
    best_state: dict[str, torch.Tensor] = {}
    n_samples = xt_tr.shape[0]

    for _ in range(epochs):
        mlp.train()
        perm = torch.randperm(n_samples, device=device)
        for i0 in range(0, n_samples, batch_size):
            idx = perm[i0 : i0 + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(mlp(xt_tr[idx]), yt_tr[idx])
            loss.backward()
            opt.step()

        mlp.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(mlp(xt_va), yt_va).item())
        if va_loss < best_va_loss:
            best_va_loss = va_loss
            best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}

    if best_state:
        mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        ev_probs = torch.sigmoid(mlp(xt_ev)).cpu().numpy().astype(np.float64)

    per_obj: dict[str, dict[str, object]] = {}
    auprcs: list[float] = []
    for j, name in enumerate(B4B_OBJECTIVE_NAMES):
        m = binary_prob_metrics(y_obj_ev[:, j], ev_probs[:, j])
        ci = cluster_bootstrap_ci(
            ((ev_probs[:, j] - y_obj_ev[:, j].astype(np.float64)) ** 2).tolist(),
            ev_series,
            num_resamples=1000,
            seed=seed,
        )
        per_obj[name] = {**m, "brier_ci95": [ci.ci_low, ci.ci_high]}
        auprcs.append(float(m["auprc"]))

    return {
        "label_fraction": label_fraction,
        "hidden_dim": hidden_dim,
        "n_train": int(n_samples),
        "n_eval": int(y_obj_ev.shape[0]),
        "macro_objective_auprc": float(np.mean(auprcs)),
        "per_objective": per_obj,
    }


# ---------------------------------------------------------------------------
# Diag 3: B3 Distributional Aggregators (Mean, Mean+Std, GeM, Sinkhorn OT)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _run_b3_distributional(
    model: MOBA2VecStage1,
    store: ShardedMatchStore,
    val_entries: Sequence[SplitEntry],
    matches_csv: Path,
    *,
    device: torch.device,
    seed: int = 0,
) -> dict[str, object]:
    rec_by_mid = {r.match_id: r for r in load_match_records(matches_csv)}
    model.eval().to(device)
    use_bf16 = device.type == "cuda"

    seg_clouds: list[NDArray[np.float32]] = []
    mean_vecs: list[NDArray[np.float32]] = []
    mean_std_vecs: list[NDArray[np.float32]] = []
    gem_vecs: list[NDArray[np.float32]] = []
    style_recs: list[MatchStyleRecord] = []
    draft_vecs: list[NDArray[np.float32]] = []
    econ_vecs: list[NDArray[np.float32]] = []

    for e in val_entries:
        mid = e["match_id"]
        meta = store.match_info(mid)
        nf = meta["num_frames"]
        starts = list(
            range(
                PREHORN_SECONDS,
                max(PREHORN_SECONDS + 1, nf - DEFAULT_WINDOW_S + 1),
                DEFAULT_STRIDE_S,
            )
        )
        if not starts:
            starts = [max(0, nf - DEFAULT_WINDOW_S)]
        mr = rec_by_mid[mid]
        start_days = float(mr.start_time_utc.timestamp()) / 86400.0
        hids = meta["hero_ids"]

        for persp in (0, 1):
            chunks: list[NDArray[np.float32]] = []
            for b0 in range(0, len(starts), 256):
                bs = starts[b0 : b0 + 256]
                hl, ml, mkl, el, gl = [], [], [], [], []
                for sf in bs:
                    w = store.read_window(mid, sf, DEFAULT_WINDOW_S)
                    hx, mx, mk, ex, gx = w.hero_x, w.map_x, w.map_mask, w.edges_cl, w.global_x
                    if persp == 1:
                        hx, mx, ex, gx = apply_t_swap_window(hx, mx, ex, gx)
                    hl.append(hx)
                    ml.append(mx)
                    mkl.append(mk)
                    el.append(ex)
                    gl.append(gx)
                ht = torch.from_numpy(np.stack(hl)).to(device)
                mt = torch.from_numpy(np.stack(ml)).to(device)
                mkt = torch.from_numpy(np.stack(mkl)).to(device)
                et = torch.from_numpy(np.stack(el)).to(device)
                gt = torch.from_numpy(np.stack(gl)).to(device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z, _, _ = model(ht, mt, mkt, et, gt, causal=False)
                else:
                    z, _, _ = model(ht, mt, mkt, et, gt, causal=False)
                chunks.append(z.float().cpu().numpy().astype(np.float32))

            segs = np.concatenate(chunks, axis=0)  # (M, D)
            # Uniformly subsample up to 32 segments for fast batched Sinkhorn OT
            if segs.shape[0] > 32:
                idx = np.linspace(0, segs.shape[0] - 1, 32).round().astype(np.int64)
                cloud = segs[idx]
            else:
                cloud = segs
            seg_clouds.append(cloud)

            mu = segs.mean(axis=0)
            sd = segs.std(axis=0)
            # Signed GeM pooling (p=3)
            gem = np.sign(segs) * (np.abs(segs) ** 3.0)
            gem_v = np.sign(gem.mean(axis=0)) * (np.abs(gem.mean(axis=0)) ** (1.0 / 3.0))

            mean_vecs.append(mu)
            mean_std_vecs.append(np.concatenate([mu, sd], axis=0))
            gem_vecs.append(gem_v.astype(np.float32))

            team_h = hids[:5] if persp == 0 else hids[5:]
            bow = np.zeros(200, dtype=np.float32)
            for h in team_h:
                if 0 <= int(h) < 200:
                    bow[int(h)] = 1.0
            draft_vecs.append(bow)
            w_end = store.read_window(mid, max(0, nf - DEFAULT_WINDOW_S), DEFAULT_WINDOW_S)
            econ_vecs.append(
                np.array(
                    [
                        float(w_end.global_x[-1, GLOBAL_INDEX["diff_net_worth"]])
                        * (1.0 if persp == 0 else -1.0),
                        float(nf) / 3600.0,
                    ],
                    dtype=np.float32,
                )
            )
            style_recs.append(
                MatchStyleRecord(
                    match_id=mid,
                    series_group_id=e["series_group_id"],
                    team_id=mr.radiant_team_id if persp == 0 else mr.dire_team_id,
                    start_ts_days=start_days,
                    duration_s=nf,
                    won=bool(e["radiant_win"]) if persp == 0 else not bool(e["radiant_win"]),
                    hero_ids=frozenset(int(x) for x in team_h),
                )
            )

    draft_mat = np.stack(draft_vecs, axis=0)
    econ_mat = np.stack(econ_vecs, axis=0)

    out: dict[str, object] = {
        "mean_pool": evaluate_b3_team_fingerprinting(
            np.stack(mean_vecs),
            style_recs,
            draft_embeddings=draft_mat,
            economy_embeddings=econ_mat,
            seed=seed,
        ),
        "mean_std_concat": evaluate_b3_team_fingerprinting(
            np.stack(mean_std_vecs),
            style_recs,
            draft_embeddings=draft_mat,
            economy_embeddings=econ_mat,
            seed=seed,
        ),
        "gem_p3": evaluate_b3_team_fingerprinting(
            np.stack(gem_vecs),
            style_recs,
            draft_embeddings=draft_mat,
            economy_embeddings=econ_mat,
            seed=seed,
        ),
    }

    # Batched GPU Sinkhorn OT similarity matrix on valid B3 pairs
    n_rec = len(style_recs)
    max_m = max(c.shape[0] for c in seg_clouds)
    dim = seg_clouds[0].shape[1]
    clouds_t = torch.zeros((n_rec, max_m, dim), dtype=torch.float32, device=device)
    weights_t = torch.zeros((n_rec, max_m), dtype=torch.float32, device=device)
    for i, c in enumerate(seg_clouds):
        m = c.shape[0]
        ct = torch.from_numpy(c).to(device)
        clouds_t[i, :m] = torch.nn.functional.normalize(ct, dim=-1)
        weights_t[i, :m] = 1.0 / float(m)

    def _batched_sinkhorn(
        q_idx: int, cand_idxs: list[int], eps: float = 0.08, iters: int = 20
    ) -> NDArray[np.float64]:
        if not cand_idxs:
            return np.zeros((0,), dtype=np.float64)
        qa = clouds_t[q_idx]  # (M, D)
        wa = weights_t[q_idx]  # (M,)
        log_a = torch.log(wa.clamp(min=1e-9))  # (M,)
        cb = clouds_t[cand_idxs]  # (C, M, D)
        wb = weights_t[cand_idxs]  # (C, M)
        log_b = torch.log(wb.clamp(min=1e-9))  # (C, M)
        # Cost (C, M, M)
        sim_c = torch.einsum("md,cnd->cmn", qa, cb)
        cost = (1.0 - sim_c).clamp(min=0.0)
        # Mask padded positions
        valid_a = wa > 0.0
        valid_b = wb > 0.0
        cost = cost.masked_fill(~valid_a[None, :, None], 10.0)
        cost = cost.masked_fill(~valid_b[:, None, :], 10.0)
        k_log = -cost / eps
        f = torch.zeros((len(cand_idxs), max_m), device=device)
        g = torch.zeros((len(cand_idxs), max_m), device=device)
        for _ in range(iters):
            f = eps * (log_a[None, :] - torch.logsumexp(k_log + (g[:, None, :] / eps), dim=2))
            g = eps * (log_b - torch.logsumexp(k_log + (f[:, :, None] / eps), dim=1))
        plan = torch.exp((f[:, :, None] + g[:, None, :] - cost) / eps)
        valid_pair = valid_a[None, :, None] & valid_b[:, None, :]
        dist = (plan * cost * valid_pair.to(plan.dtype)).sum(dim=(1, 2))
        return (-dist).cpu().numpy().astype(np.float64)

    def _eval_ot_subset(confounder_controlled: bool) -> dict[str, object]:
        r5_v, ap_v, mrr_v = [], [], []
        q_ser: list[str] = []
        for qi, qr in enumerate(style_recs):
            cands: list[int] = []
            for gj, gr in enumerate(style_recs):
                if gr.match_id == qr.match_id or gr.series_group_id == qr.series_group_id:
                    continue
                if abs(gr.start_ts_days - qr.start_ts_days) > 45.0:
                    continue
                if confounder_controlled:
                    if gr.won != qr.won:
                        continue
                    if abs(gr.duration_s - qr.duration_s) > 300:
                        continue
                    union = len(qr.hero_ids | gr.hero_ids)
                    jacc = len(qr.hero_ids & gr.hero_ids) / float(union) if union > 0 else 0.0
                    if jacc > 0.20:
                        continue
                cands.append(gj)
            if not cands:
                continue
            scores = _batched_sinkhorn(qi, cands)
            order = [cands[k] for k in np.argsort(-scores).tolist()]
            rels = [1.0 if style_recs[gj].team_id == qr.team_id else 0.0 for gj in order]
            if not any(r > 0.0 for r in rels):
                continue
            r5_v.append(recall_at_k(rels, 5))
            ap_v.append(average_precision_from_relevances(rels))
            mrr_v.append(reciprocal_rank(rels))
            q_ser.append(qr.series_group_id)
        map_ci = cluster_bootstrap_ci(ap_v, q_ser, num_resamples=2000, seed=seed)
        return {
            "num_queries": len(q_ser),
            "recall_at_5": float(np.mean(r5_v)),
            "mAP": map_ci.mean,
            "mAP_ci95": [map_ci.ci_low, map_ci.ci_high],
            "mrr": float(np.mean(mrr_v)),
        }

    out["sinkhorn_ot"] = {
        "b3a_cross_series": _eval_ot_subset(False),
        "b3b_confounder_controlled": _eval_ot_subset(True),
        "linear_cka_vs_draft": compute_linear_cka(np.stack(mean_vecs), draft_mat),
        "linear_cka_vs_economy": compute_linear_cka(np.stack(mean_vecs), econ_mat),
    }
    return out


# ---------------------------------------------------------------------------
# Diag 4: B1 Breakdown per Archetype + Strict Masking (asinh_tower_dmg_cum)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _extract_strict_masked_neural(
    model: MOBA2VecStage1 | FlatSTMAE,
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    device: torch.device,
    batch_size: int = 256,
) -> NDArray[np.float32]:
    model.eval().to(device)
    use_bf16 = device.type == "cuda"
    tower_idx = HERO_INDEX["asinh_tower_dmg_cum"]
    chunks: list[NDArray[np.float32]] = []
    for b0 in range(0, len(items), batch_size):
        bs = items[b0 : b0 + batch_size]
        hl, ml, mkl, el, gl = [], [], [], [], []
        for mid, sf in bs:
            w = apply_ablation_and_masks(
                store.read_window(mid, sf, DEFAULT_WINDOW_S), event_tag_masked=True
            )
            hx = w.hero_x.copy()
            hx[:, :, tower_idx] = 0.0
            hl.append(hx)
            ml.append(w.map_x)
            mkl.append(w.map_mask)
            el.append(w.edges_cl)
            gl.append(w.global_x)
        ht = torch.from_numpy(np.stack(hl)).to(device)
        mt = torch.from_numpy(np.stack(ml)).to(device)
        mkt = torch.from_numpy(np.stack(mkl)).to(device)
        et = torch.from_numpy(np.stack(el)).to(device)
        gt = torch.from_numpy(np.stack(gl)).to(device)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if isinstance(model, MOBA2VecStage1):
                    z, _, _ = model(ht, mt, mkt, et, gt, causal=False)
                else:
                    z = model.encode_window(ht, mt, mkt, et, gt, causal=False)
        else:
            if isinstance(model, MOBA2VecStage1):
                z, _, _ = model(ht, mt, mkt, et, gt, causal=False)
            else:
                z = model.encode_window(ht, mt, mkt, et, gt, causal=False)
        chunks.append(z.float().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def _b1_per_archetype(
    embeddings: NDArray[np.float32],
    windows: Sequence[ArchetypeWindow],
    *,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Compute Recall@5 and mAP broken down by each of the 6 non-neutral B1 archetypes."""
    emb_t = torch.nn.functional.normalize(torch.from_numpy(embeddings).to(device), dim=-1)
    n = len(windows)
    arch_ids = torch.tensor([w.archetype_id for w in windows], device=device)
    mids = torch.tensor([w.match_id for w in windows], device=device)
    s_map: dict[str, int] = {}
    s_ids_list: list[int] = []
    for w in windows:
        if w.series_group_id not in s_map:
            s_map[w.series_group_id] = len(s_map)
        s_ids_list.append(s_map[w.series_group_id])
    s_ids = torch.tensor(s_ids_list, device=device)

    per_arch_r5: dict[str, list[float]] = {a: [] for a in ARCHETYPE_NAMES if a != "neutral"}
    per_arch_ap: dict[str, list[float]] = {a: [] for a in ARCHETYPE_NAMES if a != "neutral"}

    query_indices = [i for i, w in enumerate(windows) if w.archetype != "neutral"]
    ranks = torch.arange(1, n + 1, device=device, dtype=torch.float32)

    with torch.no_grad():
        for c0 in range(0, len(query_indices), 128):
            cq = query_indices[c0 : c0 + 128]
            qt = torch.tensor(cq, device=device)
            sim = torch.matmul(emb_t[qt], emb_t.T)
            invalid = (mids[qt][:, None] == mids[None, :]) | (s_ids[qt][:, None] == s_ids[None, :])
            sim = sim.masked_fill(invalid, -1e9)
            order = torch.argsort(sim, dim=1, descending=True)
            sorted_arch = arch_ids[order]
            sorted_valid = ~torch.gather(invalid, 1, order)
            is_pos = (sorted_arch == arch_ids[qt][:, None]) & sorted_valid
            pos_f = is_pos.to(torch.float32)
            r5 = (pos_f[:, :5].sum(dim=1) > 0.0).to(torch.float32).cpu().tolist()
            n_pos = pos_f.sum(dim=1).clamp(min=1.0)
            cum_pos = pos_f.cumsum(dim=1)
            ap = ((cum_pos / ranks[None, :]) * pos_f).sum(dim=1) / n_pos
            ap_l = ap.cpu().tolist()
            has_pos = (pos_f.sum(dim=1) > 0.0).cpu().tolist()
            for li, qi in enumerate(cq):
                if has_pos[li]:
                    aname_q = str(windows[qi].archetype)
                    per_arch_r5[aname_q].append(float(r5[li]))
                    per_arch_ap[aname_q].append(float(ap_l[li]))

    out: dict[str, dict[str, float]] = {}
    for aname_k in per_arch_r5:
        out[aname_k] = {
            "num_queries": float(len(per_arch_r5[aname_k])),
            "recall_at_5": float(np.mean(per_arch_r5[aname_k])) if per_arch_r5[aname_k] else 0.0,
            "mAP": float(np.mean(per_arch_ap[aname_k])) if per_arch_ap[aname_k] else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# Diag 5: Quantitative Patch Shift Audit (7.40 vs 7.41 on pro_v1)
# ---------------------------------------------------------------------------
def _compute_patch_shift(
    store_v1: ShardedMatchStore,
    train_740: Sequence[SplitEntry],
    val_740: Sequence[SplitEntry],
    test_741: Sequence[SplitEntry],
) -> dict[str, object]:
    def _part_stats(entries: Sequence[SplitEntry]) -> tuple[dict[str, float], NDArray[np.float64]]:
        durs: list[float] = []
        rad_wins: list[float] = []
        hero_counts = np.zeros(200, dtype=np.float64)
        snow15_hits: list[float] = []
        snow25_hits: list[float] = []
        rosh_per_m: list[float] = []
        mk_per_m: list[float] = []
        for e in entries:
            mid = e["match_id"]
            if not store_v1.has_match(mid):
                continue
            meta = store_v1.match_info(mid)
            nf = meta["num_frames"]
            durs.append(float(nf - PREHORN_SECONDS) / 60.0)
            rw = bool(e["radiant_win"])
            rad_wins.append(1.0 if rw else 0.0)
            for h in meta["hero_ids"]:
                if 0 <= int(h) < 200:
                    hero_counts[int(h)] += 1.0
            win = store_v1.read_window(mid, 0, nf)
            # Approximate actual gold diff from asinh(diff_nw / 1000) -> sinh * 1000
            for mark_min, bucket in ((15, snow15_hits), (25, snow25_hits)):
                t_idx = PREHORN_SECONDS + mark_min * 60
                if t_idx < nf:
                    dnw_scaled = float(win.global_x[t_idx, GLOBAL_INDEX["diff_net_worth"]])
                    dnw_gold = math.sinh(dnw_scaled) * 1000.0
                    if abs(dnw_gold) >= 3000.0:
                        leader_won = (dnw_gold > 0.0) == rw
                        bucket.append(1.0 if leader_won else 0.0)
            b4b_s = extract_b4b_vaep_samples(
                mid, e["series_group_id"], win.hero_x, win.global_x, step_s=60
            )
            rosh_per_m.append(
                float(
                    sum(
                        1 for s in b4b_s if s.objective_labels[4] == 1 or s.objective_labels[5] == 1
                    )
                )
            )
            mk_per_m.append(
                float(
                    sum(
                        1 for s in b4b_s if s.objective_labels[6] == 1 or s.objective_labels[7] == 1
                    )
                )
            )
        p_hero = hero_counts / max(1.0, float(hero_counts.sum()))
        return (
            {
                "n_matches": float(len(durs)),
                "duration_mean_min": float(np.mean(durs)),
                "duration_median_min": float(np.median(durs)),
                "radiant_win_rate": float(np.mean(rad_wins)),
                "snowball_15m_3k_winrate": float(np.mean(snow15_hits)) if snow15_hits else 0.0,
                "snowball_25m_3k_winrate": float(np.mean(snow25_hits)) if snow25_hits else 0.0,
                "roshan_windows_per_match": float(np.mean(rosh_per_m)),
                "multikill_windows_per_match": float(np.mean(mk_per_m)),
                "unique_heroes_picked": float(np.sum(hero_counts > 0)),
            },
            p_hero,
        )

    s_tr, p_tr = _part_stats(train_740)
    s_va, p_va = _part_stats(val_740)
    s_te, p_te = _part_stats(test_741)

    return {
        "patch_740_train": s_tr,
        "patch_740_val": s_va,
        "patch_741_test": s_te,
        "hero_pick_js_dist_train_vs_val_740": float(jensenshannon(p_tr, p_va)),
        "hero_pick_js_dist_train_740_vs_test_741": float(jensenshannon(p_tr, p_te)),
        "hero_pick_js_dist_val_740_vs_test_741": float(jensenshannon(p_va, p_te)),
    }


# ---------------------------------------------------------------------------
# Diag 6: Real Patch 7.41 Qualitative Teamfight Case Study
# ---------------------------------------------------------------------------
@torch.no_grad()
def _extract_qualitative_case_study(
    model: MOBA2VecStage1,
    store_v1: ShardedMatchStore,
    train_740: Sequence[SplitEntry],
    val_740: Sequence[SplitEntry],
    test_741: Sequence[SplitEntry],
    *,
    device: torch.device,
    seed: int = 0,
) -> dict[str, object]:
    """Select one even-gold Patch 7.41 teamfight and retrieve cross-patch masked neighbors."""
    tr_avail = [e for e in train_740 if store_v1.has_match(e["match_id"])]
    va_avail = [e for e in val_740 if store_v1.has_match(e["match_id"])]
    te_avail = [e for e in test_741 if store_v1.has_match(e["match_id"])]

    # Train 7.40-only probes: B4c (k=5s) on MOBA2Vec, LGBM 1Hz, and Economy-Only
    b4c_tr: list[B4CTeamfightSample] = []
    for e in tr_avail:
        mid = e["match_id"]
        nf = store_v1.match_info(mid)["num_frames"]
        win = store_v1.read_window(mid, 0, nf)
        b4c_tr.extend(
            extract_b4c_teamfight_samples(mid, e["series_group_id"], win.hero_x, win.global_x)
        )

    tr_k5 = [s for s in b4c_tr if s.k_seconds == 5]
    tr_items = _causal_items(
        [s.match_id for s in tr_k5], [s.query_frame for s in tr_k5], DEFAULT_WINDOW_S
    )
    y_tr = np.array([s.radiant_won_fight for s in tr_k5], dtype=np.int64)

    x_moba_tr = extract_window_embeddings(
        model, store_v1, tr_items, device=device, causal=True, batch_size=256, num_workers=4
    )
    sc_moba = StandardScaler()
    clf_moba = LogisticRegression(C=0.01, max_iter=500, random_state=seed)
    clf_moba.fit(sc_moba.fit_transform(x_moba_tr.astype(np.float64)), y_tr)

    x_tab_tr = _extract_tabular(store_v1, tr_items)
    clf_lgb = lgb.LGBMClassifier(
        n_estimators=150,
        num_leaves=15,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=8,
        verbosity=-1,
    )
    clf_lgb.fit(x_tab_tr, y_tr)

    econ_rows = []
    for mid, sf in tr_items:
        w = store_v1.read_window(mid, sf, DEFAULT_WINDOW_S)
        econ_rows.append(
            extract_confounder_features(w, store_v1.match_info(mid)["hero_ids"], "economy_only")
        )
    sc_econ = StandardScaler()
    clf_econ = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
    clf_econ.fit(sc_econ.fit_transform(np.stack(econ_rows).astype(np.float64)), y_tr)

    # Search Patch 7.41 test teamfights (first 250 matches) for an even-gold dramatic fight
    best_score = -1.0
    best_cand: (
        tuple[SplitEntry, B4CTeamfightSample, list[float], list[float], list[float], float] | None
    ) = None

    for e in te_avail[:250]:
        mid = e["match_id"]
        nf = store_v1.match_info(mid)["num_frames"]
        win = store_v1.read_window(mid, 0, nf)
        fights = extract_b4c_teamfight_samples(mid, e["series_group_id"], win.hero_x, win.global_x)
        for s in fights:
            if s.k_seconds != 0:
                continue
            t0 = s.query_frame
            game_min = (t0 - PREHORN_SECONDS) / 60.0
            if not (15.0 <= game_min <= 42.0):
                continue
            if t0 < 60 or t0 + 30 >= nf:
                continue
            dnw_gold = math.sinh(float(win.global_x[t0, GLOBAL_INDEX["diff_net_worth"]])) * 1000.0
            if abs(dnw_gold) > 2500.0:
                continue
            # Require real kills in the fight window
            kills_w = float(win.hero_x[t0 : t0 + 25, :, HERO_INDEX["cl_kills_1s"]].sum())
            if kills_w < 3.0:
                continue

            # Score curve from -30s to +25s
            rel_ts = list(range(-30, 26))
            items_c = [(mid, max(0, (t0 + dt) - DEFAULT_WINDOW_S + 1)) for dt in rel_ts]
            zm = extract_window_embeddings(
                model, store_v1, items_c, device=device, causal=True, batch_size=64
            )
            pm = clf_moba.predict_proba(sc_moba.transform(zm.astype(np.float64)))[:, 1].tolist()
            zt = _extract_tabular(store_v1, items_c)
            pl = np.asarray(clf_lgb.predict_proba(zt), dtype=np.float64)[:, 1].tolist()
            ze = np.stack(
                [
                    extract_confounder_features(
                        store_v1.read_window(mid, sf, DEFAULT_WINDOW_S),
                        store_v1.match_info(mid)["hero_ids"],
                        "economy_only",
                    )
                    for _, sf in items_c
                ]
            )
            pe = clf_econ.predict_proba(sc_econ.transform(ze.astype(np.float64)))[:, 1].tolist()

            # Prefer cases where MOBA2Vec predicts the true winner strongly at k=0s and k=5s
            # while Economy-Only stays near 0.50 (or leans slightly wrong)
            y_true = float(s.radiant_won_fight)
            p_m0, p_m5 = pm[30], pm[35]
            p_e0, p_e5 = pe[30], pe[35]
            p_l0, p_l5 = pl[30], pl[35]
            # Signed confidence toward true winner
            sign = 1.0 if y_true == 1.0 else -1.0
            m_adv0 = sign * (p_m0 - 0.5)
            m_adv5 = sign * (p_m5 - 0.5)
            e_abs0 = abs(p_e0 - 0.5)
            e_abs5 = abs(p_e5 - 0.5)
            l_adv0 = sign * (p_l0 - 0.5)
            if m_adv0 > 0.10 and m_adv5 > 0.22 and e_abs0 < 0.12:
                score = (
                    m_adv0 * 2.0
                    + m_adv5
                    + (m_adv0 - l_adv0)
                    + (m_adv5 - sign * (p_l5 - 0.5))
                    - e_abs5
                )
                if score > best_score:
                    best_score = score
                    best_cand = (e, s, pm, pl, pe, dnw_gold)

    assert best_cand is not None, "No qualifying even-gold Patch 7.41 teamfight found"
    q_entry, q_fight, p_moba_curve, p_lgb_curve, p_econ_curve, dnw_gold = best_cand
    q_mid = q_entry["match_id"]
    q_t0 = q_fight.query_frame
    q_hids = set(int(x) for x in store_v1.match_info(q_mid)["hero_ids"])

    def _pack_minimap(
        mid: int, t_center: int, t_start_rel: int, t_end_rel: int
    ) -> dict[str, object]:
        nf = store_v1.match_info(mid)["num_frames"]
        s0 = max(0, t_center + t_start_rel)
        s1 = min(nf, t_center + t_end_rel + 1)
        w = store_v1.read_window(mid, s0, s1 - s0)
        pos_x = w.hero_x[:, :, HERO_INDEX["pos_x"]].tolist()
        pos_y = w.hero_x[:, :, HERO_INDEX["pos_y"]].tolist()
        alive = w.hero_x[:, :, HERO_INDEX["is_alive"]].tolist()
        # Extract combat arcs summed over [0, +5s]
        c0 = max(0, (t_center - s0))
        c1 = min(w.edges_cl.shape[0], c0 + 6)
        edge_sum = w.edges_cl[c0:c1].sum(axis=0)  # (10, 10, 4)
        arcs: list[dict[str, float | int]] = []
        for i in range(10):
            for j in range(10):
                if i == j:
                    continue
                val = float(edge_sum[i, j, 0] + edge_sum[i, j, 2])
                if val > 0.35:
                    arcs.append({"src": i, "dst": j, "weight": round(val, 3)})
        # Extract active wards/buildings/roshan at t_center
        f_idx = min(w.map_x.shape[0] - 1, max(0, t_center - s0))
        entities: list[dict[str, float]] = []
        for k in range(w.map_x.shape[1]):
            if not bool(w.map_mask[f_idx, k]):
                continue
            entities.append(
                {
                    "type_norm": round(float(w.map_x[f_idx, k, MAP_INDEX["type_id_norm"]]), 3),
                    "side": float(w.map_x[f_idx, k, MAP_INDEX["side"]]),
                    "x": round(float(w.map_x[f_idx, k, MAP_INDEX["pos_x"]]), 4),
                    "y": round(float(w.map_x[f_idx, k, MAP_INDEX["pos_y"]]), 4),
                    "is_building": float(w.map_x[f_idx, k, MAP_INDEX["is_building"]]),
                    "is_roshan": float(w.map_x[f_idx, k, MAP_INDEX["is_roshan"]]),
                    "is_ward": float(w.map_x[f_idx, k, MAP_INDEX["is_ward"]]),
                }
            )
        return {
            "match_id": mid,
            "t_center": t_center,
            "game_min": round((t_center - PREHORN_SECONDS) / 60.0, 2),
            "hero_ids": [int(x) for x in store_v1.match_info(mid)["hero_ids"]],
            "pos_x": [[round(v, 4) for v in row] for row in pos_x],
            "pos_y": [[round(v, 4) for v in row] for row in pos_y],
            "alive": [[round(v, 1) for v in row] for row in alive],
            "combat_arcs": arcs,
            "map_entities": entities,
        }

    # Cross-patch Event-Tag-Masked retrieval using pre-engagement window [q_t0 - 30, q_t0]
    q_win_start = max(0, q_t0 - DEFAULT_WINDOW_S)
    q_emb = extract_window_embeddings(
        model, store_v1, [(q_mid, q_win_start)], device=device, causal=False, event_tag_masked=True
    )[0]
    q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-8)

    def _find_best_neighbor(
        pool_entries: Sequence[SplitEntry], patch_label: str
    ) -> dict[str, object]:
        cand_wins: list[ArchetypeWindow] = []
        for e in pool_entries[:250]:
            if e["series_group_id"] == q_entry["series_group_id"]:
                continue
            mid = e["match_id"]
            hset = set(int(x) for x in store_v1.match_info(mid)["hero_ids"])
            jacc = len(q_hids & hset) / float(len(q_hids | hset))
            if jacc > 0.25:
                continue
            nf = store_v1.match_info(mid)["num_frames"]
            w = store_v1.read_window(mid, 0, nf)
            archs = extract_b1_archetypes(
                mid,
                e["series_group_id"],
                w.hero_x,
                w.map_x,
                w.map_mask.astype(np.uint8),
                w.global_x,
            )
            for aw in archs:
                if aw.archetype in (
                    "major_teamfight",
                    "roshan_contest",
                    "smoke_gank",
                    "high_ground_siege",
                ):
                    cand_wins.append(aw)
        items_p = [(aw.match_id, aw.start_frame) for aw in cand_wins]
        embs = extract_window_embeddings(
            model,
            store_v1,
            items_p,
            device=device,
            causal=False,
            event_tag_masked=True,
            batch_size=256,
        )
        embs_n = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        sims = embs_n @ q_emb
        best_i = int(np.argmax(sims))
        best_aw = cand_wins[best_i]
        hset = set(int(x) for x in store_v1.match_info(best_aw.match_id)["hero_ids"])
        jacc = len(q_hids & hset) / float(len(q_hids | hset))
        mm = _pack_minimap(best_aw.match_id, best_aw.start_frame + 15, -15, 5)
        return {
            "patch": patch_label,
            "cosine_sim": round(float(sims[best_i]), 4),
            "archetype": best_aw.archetype,
            "outcome_bucket": int(best_aw.outcome_bucket),
            "hero_jaccard_vs_query": round(jacc, 3),
            "shared_heroes": int(len(q_hids & hset)),
            **mm,
        }

    top_741 = _find_best_neighbor(te_avail, "7.41")
    top_740 = _find_best_neighbor(va_avail, "7.40")

    return {
        "query": {
            "patch": "7.41",
            "series_group_id": q_entry["series_group_id"],
            "radiant_won_fight": int(q_fight.radiant_won_fight),
            "diff_net_worth_gold_at_k0": round(dnw_gold, 1),
            **_pack_minimap(q_mid, q_t0, -15, 5),
        },
        "causal_curves": {
            "rel_seconds": list(range(-30, 26)),
            "moba2vec_prob": [round(v, 4) for v in p_moba_curve],
            "lgbm_1hz_prob": [round(v, 4) for v in p_lgb_curve],
            "economy_only_prob": [round(v, 4) for v in p_econ_curve],
        },
        "retrieved_event_tag_masked": [top_741, top_740],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Trilha A diagnostics and qualitative case study."
    )
    parser.add_argument("--moba-ckpt", type=Path, required=True)
    parser.add_argument("--flat-ckpt", type=Path, required=True)
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    seed_everything(args.seed, deterministic_algorithms=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    storage = get_storage_paths(args.storage_root)

    out_dir = create_output_dir(args.results_root / "stage3_trilha_a" / "diagnostics")
    store_740 = ShardedMatchStore(storage.shards_dir / "pro_740")
    store_v1 = ShardedMatchStore(storage.shards_dir / "pro_v1")

    train_entries = load_split_entries(
        storage.splits_manifest, "split_b_cross_patch", "train", stage=1, core_pro_only=True
    )
    val_entries = load_split_entries(
        storage.splits_manifest, "split_b_cross_patch", "val", stage=1, core_pro_only=True
    )
    test_entries = load_split_entries(
        storage.splits_manifest,
        "split_b_cross_patch",
        "test",
        stage=4,
        allow_test=True,
        confirm_frozen_eval=True,
        core_pro_only=True,
    )

    train_avail = [e for e in train_entries if store_740.has_match(e["match_id"])]
    val_avail = [e for e in val_entries if store_740.has_match(e["match_id"])]
    p_tr_entries, p_tu_entries = _split_train_for_probe_tuning(train_avail, tune_fraction=0.15)

    # Load frozen models
    m_cfg = MOBA2VecConfig(use_state_recon=True)
    moba = MOBA2VecStage1(m_cfg)
    load_checkpoint_safetensors(moba, args.moba_ckpt, device)

    f_cfg = FlatSTMAEConfig()
    flat = FlatSTMAE(f_cfg)
    load_checkpoint_safetensors(flat, args.flat_ckpt, device)

    print("[Trilha A] Collecting val/train samples on pro_740...", flush=True)
    b1_tr, b4a_tr, b4b_tr, _ = _collect_samples(store_740, p_tr_entries, seed=args.seed)
    _, b4a_tu, b4b_tu, _ = _collect_samples(store_740, p_tu_entries, seed=args.seed + 1)
    b1_ev, b4a_ev, b4b_ev, _ = _collect_samples(store_740, val_avail, seed=args.seed + 2)

    b4a_tr_it = _causal_items(
        [s.match_id for s in b4a_tr], [s.query_frame for s in b4a_tr], DEFAULT_WINDOW_S
    )
    b4a_tu_it = _causal_items(
        [s.match_id for s in b4a_tu], [s.query_frame for s in b4a_tu], DEFAULT_WINDOW_S
    )
    b4a_ev_it = _causal_items(
        [s.match_id for s in b4a_ev], [s.query_frame for s in b4a_ev], DEFAULT_WINDOW_S
    )

    b4b_tr_it = _causal_items(
        [s.match_id for s in b4b_tr], [s.query_frame for s in b4b_tr], DEFAULT_WINDOW_S
    )
    b4b_tu_it = _causal_items(
        [s.match_id for s in b4b_tu], [s.query_frame for s in b4b_tu], DEFAULT_WINDOW_S
    )
    b4b_ev_it = _causal_items(
        [s.match_id for s in b4b_ev], [s.query_frame for s in b4b_ev], DEFAULT_WINDOW_S
    )

    # 1. LightGBM-Reg (B4a 100% & 10% on pro_740 val)
    print("[Trilha A] 1/6 Running LightGBM-Reg + Platt calibration on pro_740 val...", flush=True)
    x_tab_a_tr = _extract_tabular(store_740, b4a_tr_it)
    x_tab_a_tu = _extract_tabular(store_740, b4a_tu_it)
    x_tab_a_ev = _extract_tabular(store_740, b4a_ev_it)
    lgbm_reg: dict[str, object] = {}
    for frac in (1.0, 0.1):
        fk = f"frac_{int(round(frac * 100)):03d}"
        lgbm_reg[fk] = _fit_eval_lgbm_reg_binary(
            x_tab_a_tr,
            np.array([s.radiant_win for s in b4a_tr], dtype=np.int64),
            [s.series_group_id for s in b4a_tr],
            x_tab_a_tu,
            np.array([s.radiant_win for s in b4a_tu], dtype=np.int64),
            x_tab_a_ev,
            np.array([s.radiant_win for s in b4a_ev], dtype=np.int64),
            [s.series_group_id for s in b4a_ev],
            label_fraction=frac,
            seed=args.seed,
            n_jobs=args.n_jobs,
        )

    # 2. Frozen 2-layer MLP Probe on MOBA2Vec v3 for B4b VAEP (100% & 10% on pro_740 val)
    print("[Trilha A] 2/6 Running frozen 2-layer MLP B4b probe on MOBA2Vec v3...", flush=True)
    z_b4b_tr = extract_window_embeddings(
        moba, store_740, b4b_tr_it, device=device, causal=True, batch_size=256, num_workers=4
    )
    z_b4b_tu = extract_window_embeddings(
        moba, store_740, b4b_tu_it, device=device, causal=True, batch_size=256, num_workers=4
    )
    z_b4b_ev = extract_window_embeddings(
        moba, store_740, b4b_ev_it, device=device, causal=True, batch_size=256, num_workers=4
    )
    mlp_b4b: dict[str, object] = {}
    for frac in (1.0, 0.1):
        fk = f"frac_{int(round(frac * 100)):03d}"
        mlp_b4b[fk] = _fit_eval_mlp_b4b(
            z_b4b_tr,
            np.array([s.objective_labels for s in b4b_tr], dtype=np.int64),
            [s.series_group_id for s in b4b_tr],
            z_b4b_tu,
            np.array([s.objective_labels for s in b4b_tu], dtype=np.int64),
            z_b4b_ev,
            np.array([s.objective_labels for s in b4b_ev], dtype=np.int64),
            [s.series_group_id for s in b4b_ev],
            label_fraction=frac,
            device=device,
            seed=args.seed,
        )

    # 3. B3 Distributional (Mean, Mean+Std, GeM, Sinkhorn OT) on pro_740 val
    print("[Trilha A] 3/6 Running B3 Distributional Aggregators (incl. Sinkhorn OT)...", flush=True)
    b3_dist = _run_b3_distributional(
        moba, store_740, val_avail, storage.matches_csv, device=device, seed=args.seed
    )

    # 4. B1 Breakdown per Archetype + Strict Masking (asinh_tower_dmg_cum) on pro_740 val
    print(
        "[Trilha A] 4/6 Running B1 per-archetype breakdown & strict tower-cum masking...",
        flush=True,
    )
    b1_tr_it = [(w.match_id, w.start_frame) for w in b1_tr]
    b1_ev_it = [(w.match_id, w.start_frame) for w in b1_ev]
    z_moba_full = extract_window_embeddings(
        moba,
        store_740,
        b1_ev_it,
        device=device,
        causal=False,
        event_tag_masked=False,
        batch_size=256,
        num_workers=4,
    )
    z_moba_mask = extract_window_embeddings(
        moba,
        store_740,
        b1_ev_it,
        device=device,
        causal=False,
        event_tag_masked=True,
        batch_size=256,
        num_workers=4,
    )
    z_moba_strict = _extract_strict_masked_neural(moba, store_740, b1_ev_it, device=device)

    z_flat_mask = extract_window_embeddings(
        flat,
        store_740,
        b1_ev_it,
        device=device,
        causal=False,
        event_tag_masked=True,
        batch_size=256,
        num_workers=4,
    )
    z_flat_strict = _extract_strict_masked_neural(flat, store_740, b1_ev_it, device=device)

    tab_b1_tr = _extract_tabular(store_740, b1_tr_it, event_tag_masked=False)
    tab_b1_mask = _extract_tabular(store_740, b1_ev_it, event_tag_masked=True)
    tab_b1_strict = _extract_tabular(
        store_740, b1_ev_it, event_tag_masked=True, strict_mask_tower_cum=True
    )
    z_pca_mask = fit_pca_retrieval_embeddings(tab_b1_tr, tab_b1_mask, seed=args.seed)
    z_pca_strict = fit_pca_retrieval_embeddings(tab_b1_tr, tab_b1_strict, seed=args.seed)

    b1_audit = {
        "per_archetype_masked": {
            "moba2vec_v3": _b1_per_archetype(z_moba_mask, b1_ev, device=device),
            "flat_stmae": _b1_per_archetype(z_flat_mask, b1_ev, device=device),
            "pca_1hz": _b1_per_archetype(z_pca_mask, b1_ev, device=device),
        },
        "per_archetype_full_moba2vec": _b1_per_archetype(z_moba_full, b1_ev, device=device),
        "strict_masked_no_tower_cum": {
            "moba2vec_v3": evaluate_b1_retrieval(
                z_moba_strict, b1_ev, mode_name="strict_masked", seed=args.seed
            ),
            "flat_stmae": evaluate_b1_retrieval(
                z_flat_strict, b1_ev, mode_name="strict_masked", seed=args.seed
            ),
            "pca_1hz": evaluate_b1_retrieval(
                z_pca_strict, b1_ev, mode_name="strict_masked", seed=args.seed
            ),
        },
    }

    # 5. Patch Shift Audit (7.40 vs 7.41 on pro_v1)
    print(
        "[Trilha A] 5/6 Computing quantitative Patch 7.40 -> 7.41 distribution shift...", flush=True
    )
    patch_shift = _compute_patch_shift(store_v1, train_entries, val_entries, test_entries)

    # 6. Qualitative Case Study (Patch 7.41 real teamfight + cross-patch masked retrieval)
    print("[Trilha A] 6/6 Extracting Patch 7.41 qualitative teamfight case study...", flush=True)
    case_study = _extract_qualitative_case_study(
        moba, store_v1, train_entries, val_entries, test_entries, device=device, seed=args.seed
    )

    summary = {
        "lgbm_regularized_b4a_val": lgbm_reg,
        "mlp_b4b_probe_moba2vec_val": mlp_b4b,
        "b3_distributional_moba2vec_val": b3_dist,
        "b1_archetype_and_strict_audit_val": b1_audit,
        "patch_shift_740_vs_741": patch_shift,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "qualitative_case_study.json", case_study)
    print(f"[Trilha A] Complete in {summary['elapsed_s']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
