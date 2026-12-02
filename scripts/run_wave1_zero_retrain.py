#!/usr/bin/env python3
"""Wave 1 Zero-Retrain Readout & Post-Processing Suite over frozen MOBA2Vec v3.

Governance (AGENTS.md Rule 5):
- Strictly locked to split_b_cross_patch, profile='pro_740', eval_split='val' (100% Patch 7.40).
- Hard-errors if called with test or Patch 7.41.
- All post-processing transforms (WhiteningTransform, ConfounderProjector, VLADTransitionAggregator,
  StandardScaler, and probe hyperparameters) fit strictly on train / internal train_tune.
- B1 is always reported in Dual-Mode (Full-Stream AND Event-Tag-Masked side-by-side).
- Output directory is immutable (create_output_dir refuses overwrite).
"""

from __future__ import annotations

import argparse
import gc
import subprocess
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from moba2vec.archetypes import (
    ArchetypeWindow,
    B4BVaepSample,
    extract_b1_archetypes,
    extract_b4b_vaep_samples,
    sample_b1_gallery,
)
from moba2vec.baselines_tabular import extract_confounder_features
from moba2vec.config import create_output_dir, get_storage_paths, write_json
from moba2vec.dataset import ShardedMatchStore, WindowArrays
from moba2vec.determinism import seed_everything
from moba2vec.model import MOBA2VecConfig, MOBA2VecStage1
from moba2vec.readouts import (
    ConfounderProjector,
    VLADTransitionAggregator,
    WhiteningTransform,
    aggregate_phase_gem,
    build_multiscale_b1_embedding,
    build_multiscale_b4_features,
    build_t_sym_embedding,
    combine_b3_representations,
    evaluate_b1_mirror_max_retrieval,
    evaluate_b1_retrieval_with_breakdown,
    evaluate_b3_suite_entry,
    evaluate_b4b_multiscale_linear,
    extract_rich_window_features,
    signed_gem_pool,
    train_eval_b4b_attentive_probe,
    train_eval_b4b_resmlp_probe,
)
from moba2vec.retrieval import MatchStyleRecord
from moba2vec.schema import (
    DEFAULT_STRIDE_S,
    DEFAULT_WINDOW_S,
    GLOBAL_INDEX,
    PREHORN_SECONDS,
    apply_t_swap_window,
)
from moba2vec.splits import SplitEntry, load_match_records, load_split_entries
from moba2vec.train import load_checkpoint_safetensors


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unversioned"


def _enforce_wave1_governance(split_name: str, profile: str, eval_split: str) -> None:
    """Hard guard preventing any accidental access to Patch 7.41 or test splits."""
    if split_name != "split_b_cross_patch":
        raise ValueError(f"Wave 1 is locked to split_b_cross_patch, got split_name={split_name!r}")
    if profile != "pro_740":
        raise ValueError(f"Wave 1 is locked to pro_740 (Patch 7.40), got profile={profile!r}")
    if eval_split != "val":
        raise ValueError(
            f"Wave 1 must NEVER touch test/Patch 7.41; eval_split must be 'val', got {eval_split!r}"
        )


def _assert_patch_740_only(entries: Sequence[SplitEntry], label: str) -> None:
    bad = [e["major_patch"] for e in entries if e["major_patch"] != "7.40"]
    if bad:
        raise ValueError(
            f"Governance violation in {label}: found non-7.40 patches ({sorted(set(bad))})"
        )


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
    n_tune = max(1, int(round(len(series_order) * tune_fraction)))
    n_tune = min(len(series_order) - 1, n_tune)
    tune_set = set(series_order[-n_tune:])
    tr = [e for e in ordered if e["series_group_id"] not in tune_set]
    tu = [e for e in ordered if e["series_group_id"] in tune_set]
    return tr, tu


def _collect_b1_windows(
    store: ShardedMatchStore,
    entries: Sequence[SplitEntry],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    stride_s: int = DEFAULT_STRIDE_S,
    distractor_ratio: int = 5,
    seed: int = 0,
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
    return sample_b1_gallery(raw, distractor_ratio=distractor_ratio, seed=seed)


def _collect_b4b_samples(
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


def _causal_items(samples: Sequence[B4BVaepSample], window_s: int) -> list[tuple[int, int]]:
    items: list[tuple[int, int]] = []
    for s in samples:
        if s.query_frame < window_s - 1:
            raise ValueError(
                f"Non-causal B4b sample: query_frame={s.query_frame} < "
                f"window_s - 1 ({window_s - 1})"
            )
        items.append((s.match_id, s.query_frame - window_s + 1))
    return items


# ---------------------------------------------------------------------------
# Section A — B1 Zero-Retrain Suite (Dual-Mode: Full-Stream & Event-Tag-Masked)
# ---------------------------------------------------------------------------
def run_section_a_b1(
    model: MOBA2VecStage1,
    store: ShardedMatchStore,
    train_entries: Sequence[SplitEntry],
    val_entries: Sequence[SplitEntry],
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_train_fit_windows: int,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Run all Section A B1 zero-retrain variants in Dual-Mode (Full + Event-Tag-Masked)."""
    print("[Wave1-A] Collecting B1 windows on pro_740 train & val...", flush=True)
    b1_tr = _collect_b1_windows(store, train_entries, seed=seed)
    b1_va = _collect_b1_windows(store, val_entries, seed=seed + 2)

    if len(b1_tr) > max_train_fit_windows:
        rng = np.random.default_rng(seed)
        sel = sorted(rng.choice(len(b1_tr), size=max_train_fit_windows, replace=False).tolist())
        b1_tr_fit = [b1_tr[i] for i in sel]
    else:
        b1_tr_fit = b1_tr

    tr_items = [(w.match_id, w.start_frame) for w in b1_tr_fit]
    va_items = [(w.match_id, w.start_frame) for w in b1_va]
    print(
        f"[Wave1-A] B1 train_fit windows={len(tr_items)}, val gallery={len(va_items)}",
        flush=True,
    )

    def _run_one_mode(mask_event_tags: bool, mode_name: str) -> dict[str, object]:
        print(f"[Wave1-A] Extracting rich features ({mode_name}, orig + T_swap)...", flush=True)
        tr_orig = extract_rich_window_features(
            model,
            store,
            tr_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            mask_event_tags=mask_event_tags,
            apply_t_swap=False,
            num_workers=num_workers,
        )
        tr_swap = extract_rich_window_features(
            model,
            store,
            tr_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            mask_event_tags=mask_event_tags,
            apply_t_swap=True,
            num_workers=num_workers,
        )
        va_orig = extract_rich_window_features(
            model,
            store,
            va_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            mask_event_tags=mask_event_tags,
            apply_t_swap=False,
            num_workers=num_workers,
        )
        va_swap = extract_rich_window_features(
            model,
            store,
            va_items,
            batch_size=batch_size,
            device=device,
            causal=False,
            mask_event_tags=mask_event_tags,
            apply_t_swap=True,
            num_workers=num_workers,
        )

        # Fit all post-processors strictly on train (symmetrized train + swap for Z_2 variants).
        z_tr_both = np.concatenate([tr_orig.z_attn, tr_swap.z_attn], axis=0)
        abtt_z = WhiteningTransform(mode="abtt", abtt_remove_top_r=2).fit(tr_orig.z_attn)
        soft_z = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(tr_orig.z_attn)
        soft_z_sym = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(z_tr_both)

        ms_tr_orig = build_multiscale_b1_embedding(tr_orig)
        ms_tr_swap = build_multiscale_b1_embedding(tr_swap)
        ms_va_orig = build_multiscale_b1_embedding(va_orig)
        ms_va_swap = build_multiscale_b1_embedding(va_swap)
        soft_ms_sym = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(
            np.concatenate([ms_tr_orig, ms_tr_swap], axis=0)
        )

        z_va_soft_o = soft_z_sym.transform(va_orig.z_attn)
        z_va_soft_s = soft_z_sym.transform(va_swap.z_attn)
        ms_va_soft_o = soft_ms_sym.transform(ms_va_orig)
        ms_va_soft_s = soft_ms_sym.transform(ms_va_swap)

        variants: dict[str, object] = {
            "v3_raw_z_attn": evaluate_b1_retrieval_with_breakdown(
                va_orig.z_attn,
                b1_va,
                mode_name=mode_name,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "v3_abtt_r2": evaluate_b1_retrieval_with_breakdown(
                abtt_z.transform(va_orig.z_attn),
                b1_va,
                mode_name=mode_name,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "v3_soft_whiten_a05": evaluate_b1_retrieval_with_breakdown(
                soft_z.transform(va_orig.z_attn),
                b1_va,
                mode_name=mode_name,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "v3_tsym_soft_whiten_a05": evaluate_b1_retrieval_with_breakdown(
                build_t_sym_embedding(z_va_soft_o, z_va_soft_s),
                b1_va,
                mode_name=mode_name,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "v3_mirror_max_soft_whiten_a05": evaluate_b1_mirror_max_retrieval(
                z_va_soft_o,
                z_va_soft_s,
                b1_va,
                mode_name=mode_name,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "v3_multiscale_tsym_soft_whiten_a05": evaluate_b1_retrieval_with_breakdown(
                build_t_sym_embedding(ms_va_soft_o, ms_va_soft_s),
                b1_va,
                mode_name=mode_name,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
            "v3_multiscale_mirror_max_soft_whiten_a05": evaluate_b1_mirror_max_retrieval(
                ms_va_soft_o,
                ms_va_soft_s,
                b1_va,
                mode_name=mode_name,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            ),
        }
        return variants

    full_res = _run_one_mode(mask_event_tags=False, mode_name="full_stream")
    mask_res = _run_one_mode(mask_event_tags=True, mode_name="event_tag_masked")

    # Present every variant in Dual-Mode (full_stream AND event_tag_masked side by side).
    dual_mode_variants: dict[str, object] = {}
    for name in full_res:
        dual_mode_variants[name] = {
            "full_stream": full_res[name],
            "event_tag_masked": mask_res[name],
        }
    return {
        "n_train_fit_windows": len(tr_items),
        "n_val_gallery_windows": len(va_items),
        "variants": dual_mode_variants,
    }


# ---------------------------------------------------------------------------
# Section B — B4b Causal Readout & Attentive Probe Suite (100% & 10% labels)
# ---------------------------------------------------------------------------
def run_section_b_b4b(
    model: MOBA2VecStage1,
    store: ShardedMatchStore,
    train_fit_entries: Sequence[SplitEntry],
    train_tune_entries: Sequence[SplitEntry],
    val_entries: Sequence[SplitEntry],
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, object]:
    """Run strictly causal B4b readout & attentive probe suite at 100% and 10% labels."""
    print("[Wave1-B] Collecting strictly causal B4b samples on pro_740...", flush=True)
    b4b_tr = _collect_b4b_samples(store, train_fit_entries)
    b4b_tu = _collect_b4b_samples(store, train_tune_entries)
    b4b_va = _collect_b4b_samples(store, val_entries)
    print(
        f"[Wave1-B] B4b samples: train_fit={len(b4b_tr)}, "
        f"train_tune={len(b4b_tu)}, val={len(b4b_va)}",
        flush=True,
    )

    tr_items = _causal_items(b4b_tr, DEFAULT_WINDOW_S)
    tu_items = _causal_items(b4b_tu, DEFAULT_WINDOW_S)
    va_items = _causal_items(b4b_va, DEFAULT_WINDOW_S)

    print("[Wave1-B] Extracting strictly causal rich features + fp16 sequences...", flush=True)
    f_tr = extract_rich_window_features(
        model,
        store,
        tr_items,
        batch_size=batch_size,
        device=device,
        causal=True,
        return_sequences=True,
        num_workers=num_workers,
    )
    f_tu = extract_rich_window_features(
        model,
        store,
        tu_items,
        batch_size=batch_size,
        device=device,
        causal=True,
        return_sequences=True,
        num_workers=num_workers,
    )
    f_va = extract_rich_window_features(
        model,
        store,
        va_items,
        batch_size=batch_size,
        device=device,
        causal=True,
        return_sequences=True,
        num_workers=num_workers,
    )

    y_obj_tr = np.array([s.objective_labels for s in b4b_tr], dtype=np.int64)
    y_nw_tr = np.array([s.delta_nw_60s for s in b4b_tr], dtype=np.float64)
    ser_tr = [s.series_group_id for s in b4b_tr]

    y_obj_tu = np.array([s.objective_labels for s in b4b_tu], dtype=np.int64)
    y_nw_tu = np.array([s.delta_nw_60s for s in b4b_tu], dtype=np.float64)
    ser_tu = [s.series_group_id for s in b4b_tu]

    y_obj_va = np.array([s.objective_labels for s in b4b_va], dtype=np.int64)
    y_nw_va = np.array([s.delta_nw_60s for s in b4b_va], dtype=np.float64)
    ser_va = [s.series_group_id for s in b4b_va]

    ms_tr = build_multiscale_b4_features(f_tr)
    ms_tu = build_multiscale_b4_features(f_tu)
    ms_va = build_multiscale_b4_features(f_va)

    assert f_tr.seq_u is not None and f_tr.frame_f is not None
    assert f_tu.seq_u is not None and f_tu.frame_f is not None
    assert f_va.seq_u is not None and f_va.frame_f is not None

    out: dict[str, dict[str, object]] = {
        "v3_u_last_linear_expanded": {},
        "v3_multiscale_linear_expanded": {},
        "v3_multiscale_resmlp": {},
        "v3_causal_attentive_probe": {},
    }

    for frac in (1.0, 0.1):
        fk = f"frac_{int(round(frac * 100)):03d}"
        print(f"[Wave1-B] Running B4b probes at {fk}...", flush=True)
        out["v3_u_last_linear_expanded"][fk] = evaluate_b4b_multiscale_linear(
            f_tr.u_last,
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            f_tu.u_last,
            y_obj_tu,
            y_nw_tu,
            f_va.u_last,
            y_obj_va,
            y_nw_va,
            ser_va,
            label_fraction=frac,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            tune_series=ser_tu,
        )
        out["v3_multiscale_linear_expanded"][fk] = evaluate_b4b_multiscale_linear(
            ms_tr,
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            ms_tu,
            y_obj_tu,
            y_nw_tu,
            ms_va,
            y_obj_va,
            y_nw_va,
            ser_va,
            label_fraction=frac,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            tune_series=ser_tu,
        )
        out["v3_multiscale_resmlp"][fk] = train_eval_b4b_resmlp_probe(
            ms_tr,
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            ms_tu,
            y_obj_tu,
            y_nw_tu,
            ms_va,
            y_obj_va,
            y_nw_va,
            ser_va,
            label_fraction=frac,
            device=device,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            tune_series=ser_tu,
        )
        out["v3_causal_attentive_probe"][fk] = train_eval_b4b_attentive_probe(
            f_tr.seq_u,
            f_tr.frame_f,
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            f_tu.seq_u,
            f_tu.frame_f,
            y_obj_tu,
            y_nw_tu,
            f_va.seq_u,
            f_va.frame_f,
            y_obj_va,
            y_nw_va,
            ser_va,
            label_fraction=frac,
            device=device,
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
            tune_series=ser_tu,
        )

    del f_tr, f_tu, f_va, ms_tr, ms_tu, ms_va
    gc.collect()
    return {
        "n_train_fit": len(b4b_tr),
        "n_train_tune": len(b4b_tu),
        "n_val": len(b4b_va),
        "probes": out,
    }


# ---------------------------------------------------------------------------
# Section C — B3 Team Fingerprinting Suite (B3a, B3b + consistent CKA)
# ---------------------------------------------------------------------------
def _extract_b3_partition(
    model: MOBA2VecStage1,
    store: ShardedMatchStore,
    entries: Sequence[SplitEntry],
    matches_csv: Path,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[
    list[NDArray[np.float32]],
    list[NDArray[np.float32]],
    list[MatchStyleRecord],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """Batch-extract per-(match, perspective) segment clouds, times, records & confounders."""
    rec_by_mid = {r.match_id: r for r in load_match_records(matches_csv)}

    all_items: list[tuple[int, int]] = []
    match_slices: list[tuple[SplitEntry, int, int, list[int]]] = []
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
        s1 = len(all_items)
        match_slices.append((e, s0, s1, starts))

    feats_rad = extract_rich_window_features(
        model,
        store,
        all_items,
        batch_size=batch_size,
        device=device,
        causal=False,
        apply_t_swap=False,
        z_only=True,
        num_workers=num_workers,
    )
    feats_dir = extract_rich_window_features(
        model,
        store,
        all_items,
        batch_size=batch_size,
        device=device,
        causal=False,
        apply_t_swap=True,
        z_only=True,
        num_workers=num_workers,
    )

    seg_clouds: list[NDArray[np.float32]] = []
    seg_times_list: list[NDArray[np.float32]] = []
    style_recs: list[MatchStyleRecord] = []
    draft_vecs: list[NDArray[np.float32]] = []
    econ_vecs: list[NDArray[np.float32]] = []
    dur_score_vecs: list[NDArray[np.float32]] = []
    end_econ_2d_vecs: list[NDArray[np.float32]] = []

    for e, s0, s1, starts in match_slices:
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

        for persp, z_src, w_p in (
            (0, feats_rad.z_attn, w_mid),
            (1, feats_dir.z_attn, w_mid_swap),
        ):
            seg_clouds.append(z_src[s0:s1].copy())
            seg_times_list.append(times_s)

            h_order = hids if persp == 0 else (hids[5:10] + hids[:5])
            team_h = h_order[:5]
            draft_vecs.append(extract_confounder_features(w_p, h_order, "draft_only"))
            econ_vecs.append(extract_confounder_features(w_p, h_order, "economy_only"))
            dur_score_vecs.append(extract_confounder_features(w_p, h_order, "duration_score"))
            end_econ_2d_vecs.append(
                np.array(
                    [
                        end_dnw * (1.0 if persp == 0 else -1.0),
                        float(mr.duration_s) / 3600.0,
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
                    duration_s=mr.duration_s,
                    won=bool(e["radiant_win"]) if persp == 0 else not bool(e["radiant_win"]),
                    hero_ids=frozenset(int(x) for x in team_h),
                )
            )

    del feats_rad, feats_dir
    gc.collect()

    return (
        seg_clouds,
        seg_times_list,
        style_recs,
        np.stack(draft_vecs, axis=0),
        np.stack(econ_vecs, axis=0),
        np.stack(dur_score_vecs, axis=0),
        np.stack(end_econ_2d_vecs, axis=0),
    )


def run_section_c_b3(
    model: MOBA2VecStage1,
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
) -> dict[str, object]:
    """Run B3 zero-retrain style suite fitting all projectors & codebooks strictly on train."""
    print("[Wave1-C] Extracting B3 segment clouds on pro_740 train & val...", flush=True)
    tr_clouds, tr_times, _, tr_draft, tr_econ, tr_dur_score, tr_end_econ = _extract_b3_partition(
        model,
        store,
        train_entries,
        matches_csv,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    va_clouds, va_times, va_recs, va_draft, va_econ, va_dur_score, va_end_econ = (
        _extract_b3_partition(
            model,
            store,
            val_entries,
            matches_csv,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
        )
    )
    print(
        f"[Wave1-C] Extracted train_team_matches={len(tr_clouds)}, "
        f"val_team_matches={len(va_clouds)}",
        flush=True,
    )

    tr_conf = np.concatenate([tr_econ, tr_end_econ, tr_dur_score, tr_draft], axis=1)

    # 1 & 2. MeanPool & Signed GeM (p=3) baselines
    va_mean = np.stack([c.mean(axis=0) for c in va_clouds], axis=0)
    va_gem = np.stack([signed_gem_pool(c, p=3.0) for c in va_clouds], axis=0)

    # 3. Phase-Stratified GeM (0-10 / 10-25 / 25m+)
    tr_pgem = np.stack(
        [aggregate_phase_gem(c, t, p=3.0) for c, t in zip(tr_clouds, tr_times, strict=True)],
        axis=0,
    )
    va_pgem = np.stack(
        [aggregate_phase_gem(c, t, p=3.0) for c, t in zip(va_clouds, va_times, strict=True)],
        axis=0,
    )

    # 4. Confounder-Projected Phase-GeM (fitted strictly on train, auto ridge & unscaled binary)
    proj_pgem = ConfounderProjector(ridge_alpha=None, max_proj_dims=32, scale_binary=False).fit(
        tr_pgem, tr_conf
    )
    tr_pgem_cp = proj_pgem.transform(tr_pgem)
    va_pgem_cp = proj_pgem.transform(va_pgem)

    def _eval_row(embs: NDArray[np.float32]) -> dict[str, object]:
        return evaluate_b3_suite_entry(
            embs,
            va_recs,
            draft_embeddings=va_draft,
            economy_embeddings=va_econ,
            extra_cka_matrices={"linear_cka_vs_end_econ_2d": va_end_econ},
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )

    results: dict[str, object] = {
        # Mandatory AGENTS.md Rule 5 confounder baselines
        "confounder_draft_only": _eval_row(va_draft),
        "confounder_economy_only": _eval_row(va_econ),
        "confounder_duration_score": _eval_row(va_dur_score),
        # Frozen MOBA2Vec v3 zero-retrain aggregators
        "mean_pool": _eval_row(va_mean),
        "signed_gem_p3": _eval_row(va_gem),
        "phase_gem_p3": _eval_row(va_pgem),
        "conf_projected_phase_gem_p3": _eval_row(va_pgem_cp),
    }

    # 5. VLAD (K=32, 64), Markov Transition Histogram, and Combined representations
    for k in (32, 64):
        print(
            f"[Wave1-C] Fitting VLADTransitionAggregator (K={k}) strictly on train...", flush=True
        )
        agg = VLADTransitionAggregator(n_clusters=k, seed=seed).fit(tr_clouds)
        tr_vlad, tr_trans = agg.transform_all(tr_clouds)
        va_vlad, va_trans = agg.transform_all(va_clouds)

        va_comb = combine_b3_representations([va_pgem_cp, va_vlad, va_trans])
        tr_comb = combine_b3_representations([tr_pgem_cp, tr_vlad, tr_trans])
        proj_comb = ConfounderProjector(ridge_alpha=None, max_proj_dims=32, scale_binary=False).fit(
            tr_comb, tr_conf
        )
        va_comb_cp = proj_comb.transform(va_comb)

        results[f"vlad_k{k}"] = _eval_row(va_vlad)
        results[f"markov_transition_k{k}"] = _eval_row(va_trans)
        results[f"combined_cp_pgem_vlad_trans_k{k}"] = _eval_row(va_comb)
        results[f"conf_projected_combined_k{k}"] = _eval_row(va_comb_cp)

    return {
        "n_train_team_matches": len(tr_clouds),
        "n_val_team_matches": len(va_clouds),
        "confounder_definitions": {
            "draft": "400-dim Stage-2 perspective-aligned [own, enemy] hero bag-of-words",
            "economy": "17-dim Stage-2 perspective-aligned mid-match economy_only vector",
            "duration_score": "4-dim Stage-2 perspective-aligned duration_score vector",
            "end_econ_2d": "[end_diff_net_worth * perspective_sign, mr.duration_s / 3600.0]",
        },
        "aggregators": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Wave 1 Zero-Retrain Readout & Post-Processing Suite on frozen MOBA2Vec v3."
    )
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--split-name", type=str, default="split_b_cross_patch")
    parser.add_argument("--profile", type=str, default="pro_740")
    parser.add_argument("--eval-split", type=str, default="val")
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--run-name", type=str, default="v3_seed0")
    parser.add_argument("--sections", nargs="+", choices=("a", "b", "c"), default=["a", "b", "c"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-b1-train-windows", type=int, default=30000)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    _enforce_wave1_governance(args.split_name, args.profile, args.eval_split)

    t0 = time.perf_counter()
    seed_everything(args.seed, deterministic_algorithms=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    storage = get_storage_paths(args.storage_root)

    ckpt_path = (
        args.ckpt
        if args.ckpt is not None
        else storage.checkpoints_dir
        / "stage15c"
        / "moba2vec_v3_seed0"
        / "stage1_online.safetensors"
    )
    if not ckpt_path.expanduser().resolve().exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out_dir = create_output_dir(args.results_root / "wave1_zero_retrain" / args.run_name)
    store = ShardedMatchStore(storage.shards_dir / args.profile)

    train_entries = load_split_entries(
        storage.splits_manifest, args.split_name, "train", stage=1, core_pro_only=True
    )
    val_entries = load_split_entries(
        storage.splits_manifest, args.split_name, "val", stage=1, core_pro_only=True
    )
    _assert_patch_740_only(train_entries, "train")
    _assert_patch_740_only(val_entries, "val")

    train_avail = [e for e in train_entries if store.has_match(e["match_id"])]
    val_avail = [e for e in val_entries if store.has_match(e["match_id"])]
    tr_fit_entries, tr_tune_entries = _split_train_chronological_by_series(
        train_avail, tune_fraction=0.15
    )

    m_cfg = MOBA2VecConfig(use_state_recon=True)
    model = MOBA2VecStage1(m_cfg)
    load_checkpoint_safetensors(model, ckpt_path, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    summary: dict[str, object] = {
        "split_name": args.split_name,
        "profile": args.profile,
        "eval_split": args.eval_split,
        "checkpoint": str(ckpt_path.expanduser().resolve()),
        "n_train_matches": len(train_avail),
        "n_train_fit_matches": len(tr_fit_entries),
        "n_train_tune_matches": len(tr_tune_entries),
        "n_val_matches": len(val_avail),
        "seed": args.seed,
    }

    if "a" in args.sections:
        sec_a = run_section_a_b1(
            model,
            store,
            train_avail,
            val_avail,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_train_fit_windows=args.max_b1_train_windows,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        summary["section_a_b1_zero_retrain"] = sec_a
        write_json(out_dir / "section_a_b1.json", sec_a)

    if "b" in args.sections:
        sec_b = run_section_b_b4b(
            model,
            store,
            tr_fit_entries,
            tr_tune_entries,
            val_avail,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        summary["section_b_b4b_causal_probes"] = sec_b
        write_json(out_dir / "section_b_b4b.json", sec_b)

    if "c" in args.sections:
        sec_c = run_section_c_b3(
            model,
            store,
            train_avail,
            val_avail,
            storage.matches_csv,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            bootstrap_resamples=args.bootstrap_resamples,
            seed=args.seed,
        )
        summary["section_c_b3_style_suite"] = sec_c
        write_json(out_dir / "section_c_b3.json", sec_c)

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    manifest: dict[str, object] = {
        "git_sha": _git_sha(),
        "timestamp_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "args": {
            "ckpt": str(ckpt_path.expanduser().resolve()),
            "split_name": args.split_name,
            "profile": args.profile,
            "eval_split": args.eval_split,
            "run_name": args.run_name,
            "sections": list(args.sections),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "max_b1_train_windows": args.max_b1_train_windows,
            "bootstrap_resamples": args.bootstrap_resamples,
            "seed": args.seed,
        },
    }
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "summary.json", summary)
    print(f"[Wave1] Complete in {summary['elapsed_s']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
