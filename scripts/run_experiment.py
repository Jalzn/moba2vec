#!/usr/bin/env python3
"""Unified experiment runner for MOBA2Vec Stage 1A baselines and Stage 1.5+ SSL arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from moba2vec.archetypes import (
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
    ConfounderKind,
    extract_confounder_features,
    extract_window_tabular_features,
    fit_eval_lgbm_b4b_vaep,
    fit_eval_lgbm_binary,
    fit_pca_retrieval_embeddings,
)
from moba2vec.config import create_output_dir, get_storage_paths, load_toml, write_json
from moba2vec.dataset import ModalityMode, ShardedMatchStore, apply_ablation_and_masks
from moba2vec.determinism import seed_everything
from moba2vec.model import MOBA2VecConfig, MOBA2VecStage1, count_parameters
from moba2vec.probes import fit_eval_b4b_vaep_probe, fit_eval_binary_linear_probe
from moba2vec.retrieval import evaluate_b1_dual_mode
from moba2vec.schema import DEFAULT_STRIDE_S, DEFAULT_WINDOW_S
from moba2vec.splits import Partition, SplitEntry, load_split_entries
from moba2vec.train import (
    Stage1TrainConfig,
    extract_window_embeddings,
    load_checkpoint_safetensors,
    train_flat_stmae,
    train_moba2vec_stage1,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unversioned"


def _cfg_dict(cfg: Mapping[str, object], key: str) -> Mapping[str, object]:
    raw = cfg.get(key, {})
    return cast(Mapping[str, object], raw) if isinstance(raw, Mapping) else {}


def _as_int(val: object, default: int) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(val)
    return default


def _as_float(val: object, default: float) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    return default


def _as_bool(val: object, default: bool) -> bool:
    return val if isinstance(val, bool) else default


def _as_str(val: object, default: str) -> str:
    return val if isinstance(val, str) else default


def _as_float_list(val: object, default: list[float]) -> list[float]:
    if isinstance(val, list):
        return [float(x) for x in val if isinstance(x, (int, float))]
    return list(default)


def _split_train_for_probe_tuning(
    entries: Sequence[SplitEntry], tune_fraction: float = 0.15
) -> tuple[list[SplitEntry], list[SplitEntry]]:
    """Split train entries chronologically by series_group_id into probe_train and probe_tune."""
    ordered_series: list[str] = []
    seen: set[str] = set()
    for e in entries:
        sgid = e["series_group_id"]
        if sgid not in seen:
            seen.add(sgid)
            ordered_series.append(sgid)
    if len(ordered_series) < 2:
        return list(entries), list(entries)
    n_tune = max(1, int(round(len(ordered_series) * tune_fraction)))
    n_tune = min(len(ordered_series) - 1, n_tune)
    tune_set = set(ordered_series[-n_tune:])
    p_train = [e for e in entries if e["series_group_id"] not in tune_set]
    p_tune = [e for e in entries if e["series_group_id"] in tune_set]
    return p_train, p_tune


def _collect_benchmarks_for_entries(
    store: ShardedMatchStore,
    entries: Sequence[SplitEntry],
    *,
    window_s: int,
    stride_s: int,
    b4b_step_s: int,
    b1_distractor_ratio: int,
    seed: int,
) -> tuple[
    list[ArchetypeWindow],
    list[B4AWinProbSample],
    list[B4BVaepSample],
    list[B4CTeamfightSample],
]:
    """Extract B1 gallery windows and B4a/b/c causal samples over available matches."""
    b1_raw: list[ArchetypeWindow] = []
    b4a: list[B4AWinProbSample] = []
    b4b: list[B4BVaepSample] = []
    b4c: list[B4CTeamfightSample] = []

    for e in entries:
        mid = e["match_id"]
        if not store.has_match(mid):
            continue
        sgid = e["series_group_id"]
        win = store.read_match(mid)
        num_frames = int(win.hero_x.shape[0])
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
        b4a.extend(
            extract_b4a_winprob_samples(mid, sgid, num_frames, e["radiant_win"], window_s=window_s)
        )
        b4b.extend(
            extract_b4b_vaep_samples(
                mid, sgid, win.hero_x, win.global_x, window_s=window_s, step_s=b4b_step_s
            )
        )
        b4c.extend(
            extract_b4c_teamfight_samples(mid, sgid, win.hero_x, win.global_x, window_s=window_s)
        )

    b1_gallery = sample_b1_gallery(b1_raw, distractor_ratio=b1_distractor_ratio, seed=seed)
    return b1_gallery, b4a, b4b, b4c


def _causal_window_items(
    match_ids: Sequence[int], query_frames: Sequence[int], window_s: int
) -> list[tuple[int, int]]:
    return [(m, max(0, q - window_s + 1)) for m, q in zip(match_ids, query_frames, strict=True)]


def _extract_tabular_matrix(
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    window_s: int,
    modality: ModalityMode,
    drop_networth: bool,
    event_tag_masked: bool,
    temporal_step_s: int,
) -> NDArray[np.float32]:
    rows: list[NDArray[np.float32]] = []
    for mid, start_f in items:
        win = store.read_window(mid, start_f, window_s)
        win = apply_ablation_and_masks(
            win,
            modality=modality,
            drop_networth=drop_networth,
            event_tag_masked=event_tag_masked,
            temporal_step_s=temporal_step_s,
        )
        rows.append(extract_window_tabular_features(win))
    return np.stack(rows, axis=0) if rows else np.zeros((0, 267), dtype=np.float32)


def _extract_confounder_matrix(
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    window_s: int,
    kind: ConfounderKind,
    event_tag_masked: bool = False,
) -> NDArray[np.float32]:
    rows: list[NDArray[np.float32]] = []
    for mid, start_f in items:
        win = store.read_window(mid, start_f, window_s)
        if event_tag_masked:
            win = apply_ablation_and_masks(win, event_tag_masked=True)
        hero_ids = store.match_info(mid)["hero_ids"]
        rows.append(extract_confounder_features(win, hero_ids, kind))
    return np.stack(rows, axis=0) if rows else np.zeros((0, 4), dtype=np.float32)


def _evaluate_b4_with_linear_probes(
    x_b4a_tr: NDArray[np.float32],
    b4a_tr: Sequence[B4AWinProbSample],
    x_b4a_tu: NDArray[np.float32],
    b4a_tu: Sequence[B4AWinProbSample],
    x_b4a_ev: NDArray[np.float32],
    b4a_ev: Sequence[B4AWinProbSample],
    x_b4b_tr: NDArray[np.float32],
    b4b_tr: Sequence[B4BVaepSample],
    x_b4b_tu: NDArray[np.float32],
    b4b_tu: Sequence[B4BVaepSample],
    x_b4b_ev: NDArray[np.float32],
    b4b_ev: Sequence[B4BVaepSample],
    x_b4c_tr: NDArray[np.float32],
    b4c_tr: Sequence[B4CTeamfightSample],
    x_b4c_tu: NDArray[np.float32],
    b4c_tu: Sequence[B4CTeamfightSample],
    x_b4c_ev: NDArray[np.float32],
    b4c_ev: Sequence[B4CTeamfightSample],
    *,
    label_fractions: Sequence[float],
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, object]:
    b4a_res: dict[str, object] = {}
    b4b_res: dict[str, object] = {}
    b4c_res: dict[str, object] = {}

    for frac in label_fractions:
        fkey = f"frac_{int(round(frac * 100)):03d}"
        if b4a_tr and b4a_tu and b4a_ev:
            b4a_res[fkey] = fit_eval_binary_linear_probe(
                x_b4a_tr,
                np.array([s.radiant_win for s in b4a_tr], dtype=np.int64),
                [s.series_group_id for s in b4a_tr],
                x_b4a_tu,
                np.array([s.radiant_win for s in b4a_tu], dtype=np.int64),
                x_b4a_ev,
                np.array([s.radiant_win for s in b4a_ev], dtype=np.int64),
                [s.series_group_id for s in b4a_ev],
                label_fraction=frac,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
                tune_series=[s.series_group_id for s in b4a_tu],
            )
        if b4b_tr and b4b_tu and b4b_ev:
            b4b_res[fkey] = fit_eval_b4b_vaep_probe(
                x_b4b_tr,
                np.array([s.objective_labels for s in b4b_tr], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_tr], dtype=np.float64),
                [s.series_group_id for s in b4b_tr],
                x_b4b_tu,
                np.array([s.objective_labels for s in b4b_tu], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_tu], dtype=np.float64),
                x_b4b_ev,
                np.array([s.objective_labels for s in b4b_ev], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_ev], dtype=np.float64),
                [s.series_group_id for s in b4b_ev],
                label_fraction=frac,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
                tune_series=[s.series_group_id for s in b4b_tu],
            )

    # B4c broken down by k in {0, 3, 5}s at 100% labels
    for k in (0, 3, 5):
        tr_idx = [i for i, s in enumerate(b4c_tr) if s.k_seconds == k]
        tu_idx = [i for i, s in enumerate(b4c_tu) if s.k_seconds == k]
        ev_idx = [i for i, s in enumerate(b4c_ev) if s.k_seconds == k]
        if tr_idx and tu_idx and ev_idx:
            b4c_res[f"k_{k}s"] = fit_eval_binary_linear_probe(
                x_b4c_tr[tr_idx],
                np.array([b4c_tr[i].radiant_won_fight for i in tr_idx], dtype=np.int64),
                [b4c_tr[i].series_group_id for i in tr_idx],
                x_b4c_tu[tu_idx],
                np.array([b4c_tu[i].radiant_won_fight for i in tu_idx], dtype=np.int64),
                x_b4c_ev[ev_idx],
                np.array([b4c_ev[i].radiant_won_fight for i in ev_idx], dtype=np.int64),
                [b4c_ev[i].series_group_id for i in ev_idx],
                label_fraction=1.0,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )

    return {"b4a_winprob": b4a_res, "b4b_vaep": b4b_res, "b4c_teamfight": b4c_res}


def _evaluate_b4_with_lgbm(
    x_b4a_tr: NDArray[np.float32],
    b4a_tr: Sequence[B4AWinProbSample],
    x_b4a_tu: NDArray[np.float32],
    b4a_tu: Sequence[B4AWinProbSample],
    x_b4a_ev: NDArray[np.float32],
    b4a_ev: Sequence[B4AWinProbSample],
    x_b4b_tr: NDArray[np.float32],
    b4b_tr: Sequence[B4BVaepSample],
    x_b4b_tu: NDArray[np.float32],
    b4b_tu: Sequence[B4BVaepSample],
    x_b4b_ev: NDArray[np.float32],
    b4b_ev: Sequence[B4BVaepSample],
    x_b4c_tr: NDArray[np.float32],
    b4c_tr: Sequence[B4CTeamfightSample],
    x_b4c_tu: NDArray[np.float32],
    b4c_tu: Sequence[B4CTeamfightSample],
    x_b4c_ev: NDArray[np.float32],
    b4c_ev: Sequence[B4CTeamfightSample],
    *,
    label_fractions: Sequence[float],
    n_estimators: int,
    n_jobs: int,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, object]:
    b4a_res: dict[str, object] = {}
    b4b_res: dict[str, object] = {}
    b4c_res: dict[str, object] = {}

    for frac in label_fractions:
        fkey = f"frac_{int(round(frac * 100)):03d}"
        if b4a_tr and b4a_tu and b4a_ev:
            b4a_res[fkey] = fit_eval_lgbm_binary(
                x_b4a_tr,
                np.array([s.radiant_win for s in b4a_tr], dtype=np.int64),
                [s.series_group_id for s in b4a_tr],
                x_b4a_tu,
                np.array([s.radiant_win for s in b4a_tu], dtype=np.int64),
                x_b4a_ev,
                np.array([s.radiant_win for s in b4a_ev], dtype=np.int64),
                [s.series_group_id for s in b4a_ev],
                label_fraction=frac,
                seed=seed,
                n_estimators=n_estimators,
                n_jobs=n_jobs,
                bootstrap_resamples=bootstrap_resamples,
                val_series=[s.series_group_id for s in b4a_tu],
            )
        if b4b_tr and b4b_tu and b4b_ev:
            b4b_res[fkey] = fit_eval_lgbm_b4b_vaep(
                x_b4b_tr,
                np.array([s.objective_labels for s in b4b_tr], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_tr], dtype=np.float64),
                [s.series_group_id for s in b4b_tr],
                x_b4b_tu,
                np.array([s.objective_labels for s in b4b_tu], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_tu], dtype=np.float64),
                x_b4b_ev,
                np.array([s.objective_labels for s in b4b_ev], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_ev], dtype=np.float64),
                [s.series_group_id for s in b4b_ev],
                label_fraction=frac,
                seed=seed,
                n_estimators=n_estimators,
                n_jobs=n_jobs,
                bootstrap_resamples=bootstrap_resamples,
                val_series=[s.series_group_id for s in b4b_tu],
            )

    for k in (0, 3, 5):
        tr_idx = [i for i, s in enumerate(b4c_tr) if s.k_seconds == k]
        tu_idx = [i for i, s in enumerate(b4c_tu) if s.k_seconds == k]
        ev_idx = [i for i, s in enumerate(b4c_ev) if s.k_seconds == k]
        if tr_idx and tu_idx and ev_idx:
            b4c_res[f"k_{k}s"] = fit_eval_lgbm_binary(
                x_b4c_tr[tr_idx],
                np.array([b4c_tr[i].radiant_won_fight for i in tr_idx], dtype=np.int64),
                [b4c_tr[i].series_group_id for i in tr_idx],
                x_b4c_tu[tu_idx],
                np.array([b4c_tu[i].radiant_won_fight for i in tu_idx], dtype=np.int64),
                x_b4c_ev[ev_idx],
                np.array([b4c_ev[i].radiant_won_fight for i in ev_idx], dtype=np.int64),
                [b4c_ev[i].series_group_id for i in ev_idx],
                label_fraction=1.0,
                seed=seed,
                n_estimators=n_estimators,
                n_jobs=n_jobs,
                bootstrap_resamples=bootstrap_resamples,
            )

    return {"b4a_winprob": b4a_res, "b4b_vaep": b4b_res, "b4c_teamfight": b4c_res}


def run_experiment_from_config(
    config_path: Path,
    *,
    storage_root: Path | None = None,
    results_root: Path | None = None,
    device_str: str = "auto",
    run_name_override: str | None = None,
    allow_test: bool = False,
    confirm_frozen_eval: bool = False,
) -> Path:
    """Execute one experiment arm from TOML config and save immutable results/ artifacts."""
    t0 = time.perf_counter()
    res_root = results_root if results_root is not None else Path("results")
    cfg = load_toml(config_path)
    cfg_bytes = json.dumps(cfg, sort_keys=True).encode("utf-8")
    cfg_hash = hashlib.sha256(cfg_bytes).hexdigest()[:12]

    exp = _cfg_dict(cfg, "experiment")
    data_cfg = _cfg_dict(cfg, "data")
    eval_cfg = _cfg_dict(cfg, "eval")
    train_raw = _cfg_dict(cfg, "train")
    model_raw = _cfg_dict(cfg, "model")

    arm = _as_str(exp.get("arm"), "moba2vec_stage1")
    stage_num = _as_int(exp.get("stage"), 1)
    stage_dir = _as_str(exp.get("stage_dir"), f"stage{stage_num}")
    seed = _as_int(exp.get("seed"), 0)
    run_name = run_name_override or _as_str(exp.get("run_name"), f"{arm}_seed{seed}")

    seed_everything(seed, deterministic_algorithms=(device_str == "cpu"))

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    storage = get_storage_paths(storage_root)
    profile = _as_str(data_cfg.get("shard_profile"), "pro_740")
    split_name = _as_str(data_cfg.get("split_name"), "split_b_cross_patch")
    eval_part = cast(Partition, _as_str(data_cfg.get("eval_partition"), "val"))
    core_pro_only = _as_bool(data_cfg.get("core_pro_only"), True)
    window_s = _as_int(data_cfg.get("window_s"), DEFAULT_WINDOW_S)
    stride_s = _as_int(data_cfg.get("stride_s"), DEFAULT_STRIDE_S)
    modality = cast(ModalityMode, _as_str(data_cfg.get("modality"), "full"))
    drop_networth = _as_bool(data_cfg.get("drop_networth"), False)
    temporal_step_s = _as_int(data_cfg.get("temporal_step_s"), 1)

    b4b_step_s = _as_int(eval_cfg.get("b4b_step_s"), 30)
    b1_distractor_ratio = _as_int(eval_cfg.get("b1_distractor_ratio"), 5)
    bootstrap_resamples = _as_int(eval_cfg.get("bootstrap_resamples"), 2000)
    label_fractions = _as_float_list(eval_cfg.get("label_fractions"), [1.0, 0.1])
    eval_batch_size = _as_int(eval_cfg.get("batch_size"), 128)
    eval_num_workers = _as_int(eval_cfg.get("num_workers"), 0)
    b1_eval_standardized = _as_bool(eval_cfg.get("b1_eval_standardized"), False)

    out_dir = create_output_dir(res_root / stage_dir / run_name)
    ckpt_dir = storage.checkpoints_dir / stage_dir / run_name

    # Load splits with strict locked-test & Patch 7.41 guards
    audit_log = storage.root / "test_eval_audit.log"
    train_entries = load_split_entries(
        storage.splits_manifest,
        split_name,
        "train",
        stage=stage_num,
        core_pro_only=core_pro_only,
    )
    eval_entries = load_split_entries(
        storage.splits_manifest,
        split_name,
        eval_part,
        stage=stage_num,
        allow_test=allow_test,
        confirm_frozen_eval=confirm_frozen_eval,
        core_pro_only=core_pro_only,
        audit_log_path=audit_log,
        seed=seed,
        config_hash=cfg_hash,
    )

    store = ShardedMatchStore(storage.shards_dir / profile)
    train_avail = [e for e in train_entries if store.has_match(e["match_id"])]
    eval_avail = [e for e in eval_entries if store.has_match(e["match_id"])]
    if not train_avail or not eval_avail:
        raise RuntimeError(
            f"Insufficient sharded matches in {storage.shards_dir / profile}: "
            f"train_avail={len(train_avail)}, eval_avail={len(eval_avail)}"
        )

    if eval_part == "test":
        val_entries = load_split_entries(
            storage.splits_manifest,
            split_name,
            "val",
            stage=stage_num,
            core_pro_only=core_pro_only,
        )
        p_train_entries = train_avail
        p_tune_entries = [e for e in val_entries if store.has_match(e["match_id"])]
    else:
        p_train_entries, p_tune_entries = _split_train_for_probe_tuning(train_avail)

    # Extract deterministic B1 & B4a/b/c evaluation sets
    b1_tr, b4a_tr, b4b_tr, b4c_tr = _collect_benchmarks_for_entries(
        store,
        p_train_entries,
        window_s=window_s,
        stride_s=stride_s,
        b4b_step_s=b4b_step_s,
        b1_distractor_ratio=b1_distractor_ratio,
        seed=seed,
    )
    _, b4a_tu, b4b_tu, b4c_tu = _collect_benchmarks_for_entries(
        store,
        p_tune_entries,
        window_s=window_s,
        stride_s=stride_s,
        b4b_step_s=b4b_step_s,
        b1_distractor_ratio=b1_distractor_ratio,
        seed=seed + 1,
    )
    b1_ev, b4a_ev, b4b_ev, b4c_ev = _collect_benchmarks_for_entries(
        store,
        eval_avail,
        window_s=window_s,
        stride_s=stride_s,
        b4b_step_s=b4b_step_s,
        b1_distractor_ratio=b1_distractor_ratio,
        seed=seed + 2,
    )

    b1_tr_items = [(w.match_id, w.start_frame) for w in b1_tr]
    b1_ev_items = [(w.match_id, w.start_frame) for w in b1_ev]
    b4a_tr_items = _causal_window_items(
        [s.match_id for s in b4a_tr], [s.query_frame for s in b4a_tr], window_s
    )
    b4a_tu_items = _causal_window_items(
        [s.match_id for s in b4a_tu], [s.query_frame for s in b4a_tu], window_s
    )
    b4a_ev_items = _causal_window_items(
        [s.match_id for s in b4a_ev], [s.query_frame for s in b4a_ev], window_s
    )
    b4b_tr_items = _causal_window_items(
        [s.match_id for s in b4b_tr], [s.query_frame for s in b4b_tr], window_s
    )
    b4b_tu_items = _causal_window_items(
        [s.match_id for s in b4b_tu], [s.query_frame for s in b4b_tu], window_s
    )
    b4b_ev_items = _causal_window_items(
        [s.match_id for s in b4b_ev], [s.query_frame for s in b4b_ev], window_s
    )
    b4c_tr_items = _causal_window_items(
        [s.match_id for s in b4c_tr], [s.query_frame for s in b4c_tr], window_s
    )
    b4c_tu_items = _causal_window_items(
        [s.match_id for s in b4c_tu], [s.query_frame for s in b4c_tu], window_s
    )
    b4c_ev_items = _causal_window_items(
        [s.match_id for s in b4c_ev], [s.query_frame for s in b4c_ev], window_s
    )

    summary: dict[str, object] = {
        "arm": arm,
        "run_name": run_name,
        "stage": stage_num,
        "stage_dir": stage_dir,
        "seed": seed,
        "split_name": split_name,
        "eval_partition": eval_part,
        "shard_profile": profile,
        "modality": modality,
        "drop_networth": drop_networth,
        "temporal_step_s": temporal_step_s,
        "n_train_matches": len(train_avail),
        "n_eval_matches": len(eval_avail),
    }
    history: list[dict[str, float]] = []

    if arm == "confounders":
        kinds: tuple[ConfounderKind, ...] = ("draft_only", "economy_only", "duration_score")
        sub_results: dict[str, object] = {}
        for kind in kinds:
            c_b1_tr = _extract_confounder_matrix(store, b1_tr_items, window_s=window_s, kind=kind)
            c_b1_ev_full = _extract_confounder_matrix(
                store, b1_ev_items, window_s=window_s, kind=kind, event_tag_masked=False
            )
            c_b1_ev_mask = _extract_confounder_matrix(
                store, b1_ev_items, window_s=window_s, kind=kind, event_tag_masked=True
            )
            z_full = fit_pca_retrieval_embeddings(c_b1_tr, c_b1_ev_full, seed=seed)
            z_mask = fit_pca_retrieval_embeddings(c_b1_tr, c_b1_ev_mask, seed=seed)
            b1_res = evaluate_b1_dual_mode(
                z_full, z_mask, b1_ev, bootstrap_resamples=bootstrap_resamples, seed=seed
            )
            b4_res = _evaluate_b4_with_linear_probes(
                _extract_confounder_matrix(store, b4a_tr_items, window_s=window_s, kind=kind),
                b4a_tr,
                _extract_confounder_matrix(store, b4a_tu_items, window_s=window_s, kind=kind),
                b4a_tu,
                _extract_confounder_matrix(store, b4a_ev_items, window_s=window_s, kind=kind),
                b4a_ev,
                _extract_confounder_matrix(store, b4b_tr_items, window_s=window_s, kind=kind),
                b4b_tr,
                _extract_confounder_matrix(store, b4b_tu_items, window_s=window_s, kind=kind),
                b4b_tu,
                _extract_confounder_matrix(store, b4b_ev_items, window_s=window_s, kind=kind),
                b4b_ev,
                _extract_confounder_matrix(store, b4c_tr_items, window_s=window_s, kind=kind),
                b4c_tr,
                _extract_confounder_matrix(store, b4c_tu_items, window_s=window_s, kind=kind),
                b4c_tu,
                _extract_confounder_matrix(store, b4c_ev_items, window_s=window_s, kind=kind),
                b4c_ev,
                label_fractions=label_fractions,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
            sub_results[kind] = {"b1_retrieval": b1_res, **b4_res}
        summary["confounders"] = sub_results

    elif arm == "lgbm":
        n_est = _as_int(model_raw.get("n_estimators"), 150)
        n_jobs = _as_int(model_raw.get("n_jobs"), 1)
        x_b1_tr = _extract_tabular_matrix(
            store,
            b1_tr_items,
            window_s=window_s,
            modality=modality,
            drop_networth=drop_networth,
            event_tag_masked=False,
            temporal_step_s=temporal_step_s,
        )
        x_b1_ev_full = _extract_tabular_matrix(
            store,
            b1_ev_items,
            window_s=window_s,
            modality=modality,
            drop_networth=drop_networth,
            event_tag_masked=False,
            temporal_step_s=temporal_step_s,
        )
        x_b1_ev_mask = _extract_tabular_matrix(
            store,
            b1_ev_items,
            window_s=window_s,
            modality=modality,
            drop_networth=drop_networth,
            event_tag_masked=True,
            temporal_step_s=temporal_step_s,
        )
        z_full = fit_pca_retrieval_embeddings(x_b1_tr, x_b1_ev_full, seed=seed)
        z_mask = fit_pca_retrieval_embeddings(x_b1_tr, x_b1_ev_mask, seed=seed)
        summary["b1_retrieval"] = evaluate_b1_dual_mode(
            z_full, z_mask, b1_ev, bootstrap_resamples=bootstrap_resamples, seed=seed
        )
        summary.update(
            _evaluate_b4_with_lgbm(
                _extract_tabular_matrix(
                    store,
                    b4a_tr_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4a_tr,
                _extract_tabular_matrix(
                    store,
                    b4a_tu_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4a_tu,
                _extract_tabular_matrix(
                    store,
                    b4a_ev_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4a_ev,
                _extract_tabular_matrix(
                    store,
                    b4b_tr_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4b_tr,
                _extract_tabular_matrix(
                    store,
                    b4b_tu_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4b_tu,
                _extract_tabular_matrix(
                    store,
                    b4b_ev_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4b_ev,
                _extract_tabular_matrix(
                    store,
                    b4c_tr_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4c_tr,
                _extract_tabular_matrix(
                    store,
                    b4c_tu_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4c_tu,
                _extract_tabular_matrix(
                    store,
                    b4c_ev_items,
                    window_s=window_s,
                    modality=modality,
                    drop_networth=drop_networth,
                    event_tag_masked=False,
                    temporal_step_s=temporal_step_s,
                ),
                b4c_ev,
                label_fractions=label_fractions,
                n_estimators=n_est,
                n_jobs=n_jobs,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
        )

    elif arm in ("flat_stmae", "moba2vec_stage1"):
        t_cfg = Stage1TrainConfig(
            epochs=_as_int(train_raw.get("epochs"), 20),
            batch_matches=_as_int(train_raw.get("batch_matches"), 16),
            segments_per_match=_as_int(train_raw.get("segments_per_match"), 4),
            window_s=window_s,
            lr=_as_float(train_raw.get("lr"), 3e-4),
            weight_decay=_as_float(train_raw.get("weight_decay"), 0.05),
            warmup_epochs=_as_int(train_raw.get("warmup_epochs"), 2),
            grad_clip=_as_float(train_raw.get("grad_clip"), 1.0),
            mask_ratio=_as_float(train_raw.get("mask_ratio"), 0.45),
            suffix_prob=_as_float(train_raw.get("suffix_prob"), 0.30),
            causal_prob=_as_float(train_raw.get("causal_prob"), 0.0),
            unmasked_contrastive=_as_bool(train_raw.get("unmasked_contrastive"), False),
            ema_momentum_start=_as_float(train_raw.get("ema_momentum_start"), 0.996),
            ema_momentum_end=_as_float(train_raw.get("ema_momentum_end"), 0.9995),
            lambda_jepa=_as_float(train_raw.get("lambda_jepa"), 1.0),
            lambda_nce=_as_float(train_raw.get("lambda_nce"), 0.5),
            lambda_vc=_as_float(train_raw.get("lambda_vc"), 0.1),
            lambda_recon=_as_float(train_raw.get("lambda_recon"), 0.0),
            temperature=_as_float(train_raw.get("temperature"), 0.07),
            false_neg_gap_s=_as_int(train_raw.get("false_neg_gap_s"), 60),
            temporal_jitter_s=_as_int(train_raw.get("temporal_jitter_s"), 3),
            spatial_sigma=_as_float(train_raw.get("spatial_sigma"), 0.015),
            map_drop_p=_as_float(train_raw.get("map_drop_p"), 0.15),
            event_drop_p=_as_float(train_raw.get("event_drop_p"), 0.15),
            macro_dropout_p=_as_float(train_raw.get("macro_dropout_p"), 0.0),
            enable_t_swap=_as_bool(train_raw.get("enable_t_swap"), True),
            modality=modality,
            drop_networth=drop_networth,
            temporal_step_s=temporal_step_s,
            num_workers=_as_int(train_raw.get("num_workers"), 0),
            use_amp_bf16=_as_bool(train_raw.get("use_amp_bf16"), True),
            seed=seed,
        )

        neural_model: MOBA2VecStage1 | FlatSTMAE
        if arm == "flat_stmae":
            size_preset = _as_str(model_raw.get("preset"), "base")
            f_cfg = (
                FlatSTMAEConfig.tiny()
                if size_preset == "tiny"
                else FlatSTMAEConfig(
                    d_model=_as_int(model_raw.get("d_model"), 512),
                    num_layers=_as_int(model_raw.get("num_layers"), 6),
                    num_heads=_as_int(model_raw.get("num_heads"), 8),
                    dropout=_as_float(model_raw.get("dropout"), 0.0),
                    include_edges_cl=_as_bool(model_raw.get("include_edges_cl"), False),
                )
            )
            flat_m = FlatSTMAE(f_cfg)
            ckpt_in = _as_str(train_raw.get("load_checkpoint"), "")
            if ckpt_in:
                load_checkpoint_safetensors(flat_m, Path(ckpt_in), device)
            else:
                history = train_flat_stmae(
                    flat_m,
                    store,
                    [e["match_id"] for e in train_avail],
                    [e["match_id"] for e in eval_avail],
                    t_cfg,
                    device=device,
                    checkpoint_dir=ckpt_dir,
                )
            neural_model = flat_m
        else:
            size_preset = _as_str(model_raw.get("preset"), "base")
            m_cfg = (
                MOBA2VecConfig.tiny()
                if size_preset == "tiny"
                else MOBA2VecConfig(
                    d_frame=_as_int(model_raw.get("d_frame"), 256),
                    l0_layers=_as_int(model_raw.get("l0_layers"), 3),
                    l0_heads=_as_int(model_raw.get("l0_heads"), 8),
                    d_seg=_as_int(model_raw.get("d_seg"), 384),
                    l1_layers=_as_int(model_raw.get("l1_layers"), 4),
                    l1_heads=_as_int(model_raw.get("l1_heads"), 8),
                    predictor_layers=_as_int(model_raw.get("predictor_layers"), 2),
                    proj_dim=_as_int(model_raw.get("proj_dim"), 256),
                    dropout=_as_float(model_raw.get("dropout"), 0.0),
                    hero_aware=_as_bool(model_raw.get("hero_aware"), False),
                    use_state_recon=_as_bool(model_raw.get("use_state_recon"), False),
                )
            )
            moba_m = MOBA2VecStage1(m_cfg)
            ckpt_in = _as_str(train_raw.get("load_checkpoint"), "")
            if ckpt_in:
                load_checkpoint_safetensors(moba_m, Path(ckpt_in), device)
            else:
                history = train_moba2vec_stage1(
                    moba_m,
                    store,
                    [e["match_id"] for e in train_avail],
                    [e["match_id"] for e in eval_avail],
                    t_cfg,
                    device=device,
                    checkpoint_dir=ckpt_dir,
                )
            neural_model = moba_m

        summary["num_parameters"] = count_parameters(neural_model)
        if history:
            summary["final_epoch_metrics"] = history[-1]

        # Benchmark 1 Dual-Mode (Full-Stream + Event-Tag-Masked, bidirectional)
        z_b1_full = extract_window_embeddings(
            neural_model,
            store,
            b1_ev_items,
            window_s=window_s,
            batch_size=eval_batch_size,
            device=device,
            causal=False,
            modality=modality,
            drop_networth=drop_networth,
            event_tag_masked=False,
            temporal_step_s=temporal_step_s,
            num_workers=eval_num_workers,
            use_amp_bf16=t_cfg.use_amp_bf16,
        )
        z_b1_mask = extract_window_embeddings(
            neural_model,
            store,
            b1_ev_items,
            window_s=window_s,
            batch_size=eval_batch_size,
            device=device,
            causal=False,
            modality=modality,
            drop_networth=drop_networth,
            event_tag_masked=True,
            temporal_step_s=temporal_step_s,
            num_workers=eval_num_workers,
            use_amp_bf16=t_cfg.use_amp_bf16,
        )
        summary["b1_retrieval"] = evaluate_b1_dual_mode(
            z_b1_full, z_b1_mask, b1_ev, bootstrap_resamples=bootstrap_resamples, seed=seed
        )
        if b1_eval_standardized and b1_tr_items:
            # Fit StandardScaler strictly on train B1 windows (zero leakage from val/test)
            z_b1_tr = extract_window_embeddings(
                neural_model,
                store,
                b1_tr_items,
                window_s=window_s,
                batch_size=eval_batch_size,
                device=device,
                causal=False,
                modality=modality,
                drop_networth=drop_networth,
                event_tag_masked=False,
                temporal_step_s=temporal_step_s,
                num_workers=eval_num_workers,
                use_amp_bf16=t_cfg.use_amp_bf16,
            )
            scaler = StandardScaler()
            scaler.fit(z_b1_tr.astype(np.float64))
            z_full_std = np.asarray(
                scaler.transform(z_b1_full.astype(np.float64)), dtype=np.float32
            )
            z_mask_std = np.asarray(
                scaler.transform(z_b1_mask.astype(np.float64)), dtype=np.float32
            )
            summary["b1_retrieval_standardized"] = evaluate_b1_dual_mode(
                z_full_std, z_mask_std, b1_ev, bootstrap_resamples=bootstrap_resamples, seed=seed
            )

        # Benchmark 4a/b/c (strictly causal)
        def _ext_causal(items: Sequence[tuple[int, int]]) -> NDArray[np.float32]:
            return extract_window_embeddings(
                neural_model,
                store,
                items,
                window_s=window_s,
                batch_size=eval_batch_size,
                device=device,
                causal=True,
                modality=modality,
                drop_networth=drop_networth,
                event_tag_masked=False,
                temporal_step_s=temporal_step_s,
                num_workers=eval_num_workers,
                use_amp_bf16=t_cfg.use_amp_bf16,
            )

        summary.update(
            _evaluate_b4_with_linear_probes(
                _ext_causal(b4a_tr_items),
                b4a_tr,
                _ext_causal(b4a_tu_items),
                b4a_tu,
                _ext_causal(b4a_ev_items),
                b4a_ev,
                _ext_causal(b4b_tr_items),
                b4b_tr,
                _ext_causal(b4b_tu_items),
                b4b_tu,
                _ext_causal(b4b_ev_items),
                b4b_ev,
                _ext_causal(b4c_tr_items),
                b4c_tr,
                _ext_causal(b4c_tu_items),
                b4c_tu,
                _ext_causal(b4c_ev_items),
                b4c_ev,
                label_fractions=label_fractions,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
        )
    else:
        raise ValueError(f"Unknown experiment arm: {arm!r}")

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    manifest: dict[str, object] = {
        "timestamp_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(),
        "config_path": str(config_path),
        "config_sha256_prefix": cfg_hash,
        "device": str(device),
        "config": cfg,
    }
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "summary.json", summary)
    if history:
        write_json(out_dir / "history.json", {"epochs": history})
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a MOBA2Vec experiment from TOML config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to TOML config")
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--confirm-frozen-eval", action="store_true")
    args = parser.parse_args()

    out_dir = run_experiment_from_config(
        args.config,
        storage_root=args.storage_root,
        results_root=args.results_root,
        device_str=args.device,
        run_name_override=args.run_name,
        allow_test=args.allow_test,
        confirm_frozen_eval=args.confirm_frozen_eval,
    )
    print(f"Completed experiment run -> {out_dir}")


if __name__ == "__main__":
    main()
