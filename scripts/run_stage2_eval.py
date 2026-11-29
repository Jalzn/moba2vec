#!/usr/bin/env python3
"""Stage 2 evaluation runner: Level-2 MatchEncoder + Benchmarks B2, B3 (with CKA), and B5a."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from moba2vec.archetypes import (
    ArchetypeWindow,
    B4AWinProbSample,
    B4BVaepSample,
    extract_b1_archetypes,
    extract_b4a_winprob_samples,
    extract_b4b_vaep_samples,
    sample_b1_gallery,
)
from moba2vec.baselines_neural import FlatSTMAE, FlatSTMAEConfig
from moba2vec.baselines_tabular import extract_confounder_features
from moba2vec.config import create_output_dir, get_storage_paths, write_json
from moba2vec.dataset import B2PerturbationKind, ModalityMode, ShardedMatchStore
from moba2vec.determinism import seed_everything
from moba2vec.model import MatchEncoder, MOBA2VecConfig, MOBA2VecStage1
from moba2vec.probes import fit_eval_b4b_vaep_probe, fit_eval_binary_linear_probe
from moba2vec.retrieval import (
    MatchStyleRecord,
    evaluate_b2_perturbation_retrieval,
    evaluate_b3_team_fingerprinting,
)
from moba2vec.schema import DEFAULT_STRIDE_S, DEFAULT_WINDOW_S
from moba2vec.splits import Partition, SplitEntry, load_match_records, load_split_entries
from moba2vec.train import extract_window_embeddings, load_checkpoint_safetensors
from moba2vec.train_match import (
    MatchTrajectory,
    Stage2TrainConfig,
    encode_match_embeddings,
    extract_match_trajectories,
    train_match_encoder,
)

B2_PERTURBATIONS: tuple[B2PerturbationKind, ...] = (
    "temporal_drop",
    "spatial_jitter",
    "temporal_shift",
    "modality_dropout",
)
B5A_LABEL_FRACTIONS: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 1.00)


def _split_train_for_tuning(
    entries: Sequence[SplitEntry], tune_fraction: float = 0.15
) -> tuple[list[SplitEntry], list[SplitEntry]]:
    ordered_series: list[str] = []
    seen: set[str] = set()
    for e in entries:
        sgid = e["series_group_id"]
        if sgid not in seen:
            seen.add(sgid)
            ordered_series.append(sgid)
    if len(ordered_series) < 2:
        return list(entries), list(entries)
    n_tune = min(len(ordered_series) - 1, max(1, int(round(len(ordered_series) * tune_fraction))))
    tune_set = set(ordered_series[-n_tune:])
    return (
        [e for e in entries if e["series_group_id"] not in tune_set],
        [e for e in entries if e["series_group_id"] in tune_set],
    )


def _build_b3_records_and_confounders(
    trajs: Sequence[MatchTrajectory],
    store: ShardedMatchStore,
    matches_csv: Path,
    entries_by_mid: dict[int, SplitEntry],
) -> tuple[list[MatchStyleRecord], NDArray[np.float32], NDArray[np.float32]]:
    """Build MatchStyleRecord + match-level Draft & Economy matrices aligned with trajectories."""
    rec_by_mid = {r.match_id: r for r in load_match_records(matches_csv)}
    style_records: list[MatchStyleRecord] = []
    draft_rows: list[NDArray[np.float32]] = []
    econ_rows: list[NDArray[np.float32]] = []

    for tr in trajs:
        mid = tr.match_id
        mrec = rec_by_mid.get(mid)
        entry = entries_by_mid.get(mid)
        if mrec is None or entry is None:
            continue
        team_id = mrec.radiant_team_id if tr.perspective == 0 else mrec.dire_team_id
        won = mrec.radiant_win if tr.perspective == 0 else (not mrec.radiant_win)
        hero_ids = store.match_info(mid)["hero_ids"]
        own_heroes = frozenset(hero_ids[:5] if tr.perspective == 0 else hero_ids[5:10])
        ts_days = mrec.start_time_utc.timestamp() / 86400.0

        style_records.append(
            MatchStyleRecord(
                match_id=mid,
                series_group_id=entry["series_group_id"],
                team_id=team_id,
                start_ts_days=ts_days,
                duration_s=mrec.duration_s,
                won=won,
                hero_ids=own_heroes,
            )
        )
        # Match-level confounder vectors (mid-to-late window)
        n_f = store.match_info(mid)["num_frames"]
        mid_start = max(0, (n_f // 2) - (DEFAULT_WINDOW_S // 2))
        win = store.read_window(mid, mid_start, DEFAULT_WINDOW_S)
        h_order = hero_ids if tr.perspective == 0 else (hero_ids[5:10] + hero_ids[:5])
        draft_rows.append(extract_confounder_features(win, h_order, "draft_only"))
        econ_rows.append(extract_confounder_features(win, h_order, "economy_only"))

    draft_mat = np.stack(draft_rows, axis=0) if draft_rows else np.zeros((0, 400), dtype=np.float32)
    econ_mat = np.stack(econ_rows, axis=0) if econ_rows else np.zeros((0, 17), dtype=np.float32)
    return style_records, draft_mat, econ_mat


def run_stage2_suite(
    *,
    arm: str,
    stage1_ckpt: Path,
    run_name: str,
    stage_dir: str = "stage2",
    stage_num: int = 2,
    storage_root: Path | None = None,
    results_root: Path | None = None,
    shard_profile: str = "pro_740",
    split_name: str = "split_b_cross_patch",
    eval_partition: Partition = "val",
    modality: ModalityMode = "full",
    temporal_step_s: int = 1,
    use_state_recon: bool = False,
    hero_aware: bool = False,
    preset: str = "base",
    s2_epochs: int = 30,
    max_b2_gallery: int = 4000,
    max_b2_queries: int = 800,
    b4b_step_s: int = 30,
    bootstrap_resamples: int = 2000,
    batch_size: int = 256,
    device_str: str = "auto",
    seed: int = 0,
    allow_test: bool = False,
    confirm_frozen_eval: bool = False,
) -> Path:
    """Run B2 Noise Robustness, Stage 2 MatchEncoder + B3a/B3b + CKA, and B5a Label Efficiency."""
    t0 = time.perf_counter()
    seed_everything(seed, deterministic_algorithms=(device_str == "cpu"))
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )

    storage = get_storage_paths(storage_root)
    res_root = results_root if results_root is not None else Path("results")
    out_dir = create_output_dir(res_root / stage_dir / run_name)
    ckpt_dir = storage.checkpoints_dir / stage_dir / run_name

    audit_log = storage.root / "test_eval_audit.log"
    train_entries = load_split_entries(
        storage.splits_manifest, split_name, "train", stage=stage_num, core_pro_only=True
    )
    eval_entries = load_split_entries(
        storage.splits_manifest,
        split_name,
        eval_partition,
        stage=stage_num,
        allow_test=allow_test,
        confirm_frozen_eval=confirm_frozen_eval,
        core_pro_only=True,
        audit_log_path=audit_log,
        seed=seed,
    )

    store = ShardedMatchStore(storage.shards_dir / shard_profile)
    train_avail = [e for e in train_entries if store.has_match(e["match_id"])]
    eval_avail = [e for e in eval_entries if store.has_match(e["match_id"])]
    if not train_avail or not eval_avail:
        raise RuntimeError("Insufficient matches available for Stage 2 evaluation")

    # Instantiate & load frozen Stage 1 backbone
    stage1_model: MOBA2VecStage1 | FlatSTMAE
    if arm == "flat_stmae":
        f_cfg = FlatSTMAEConfig.tiny() if preset == "tiny" else FlatSTMAEConfig()
        stage1_model = FlatSTMAE(f_cfg)
        m_cfg = MOBA2VecConfig.tiny() if preset == "tiny" else MOBA2VecConfig()
        m_cfg = MOBA2VecConfig(
            d_frame=m_cfg.d_frame,
            l0_layers=m_cfg.l0_layers,
            l0_heads=m_cfg.l0_heads,
            d_seg=f_cfg.d_model,
            l1_layers=m_cfg.l1_layers,
            l1_heads=m_cfg.l1_heads,
            predictor_layers=m_cfg.predictor_layers,
            proj_dim=m_cfg.proj_dim,
            d_match=m_cfg.d_match,
            l2_layers=m_cfg.l2_layers,
            l2_heads=m_cfg.l2_heads,
            match_queries=m_cfg.match_queries,
        )
    else:
        base_c = MOBA2VecConfig.tiny() if preset == "tiny" else MOBA2VecConfig()
        m_cfg = MOBA2VecConfig(
            d_frame=base_c.d_frame,
            l0_layers=base_c.l0_layers,
            l0_heads=base_c.l0_heads,
            d_seg=base_c.d_seg,
            l1_layers=base_c.l1_layers,
            l1_heads=base_c.l1_heads,
            predictor_layers=base_c.predictor_layers,
            proj_dim=base_c.proj_dim,
            d_match=base_c.d_match,
            l2_layers=base_c.l2_layers,
            l2_heads=base_c.l2_heads,
            match_queries=base_c.match_queries,
            dropout=base_c.dropout,
            hero_aware=hero_aware,
            use_state_recon=use_state_recon,
        )
        stage1_model = MOBA2VecStage1(m_cfg)

    load_checkpoint_safetensors(stage1_model, stage1_ckpt, device)
    stage1_model.eval()
    use_bf16 = device.type == "cuda"

    # ------------------------------------------------------------------
    # 1. Benchmark 2: Play2vec-style Perturbation Self-Retrieval
    # ------------------------------------------------------------------
    b1_eval_raw: list[ArchetypeWindow] = []
    for e in eval_avail:
        mid = e["match_id"]
        w = store.read_match(mid)
        b1_eval_raw.extend(
            extract_b1_archetypes(
                mid,
                e["series_group_id"],
                w.hero_x,
                w.map_x,
                w.map_mask.astype(np.uint8),
                w.global_x,
                window_s=DEFAULT_WINDOW_S,
                stride_s=DEFAULT_STRIDE_S,
            )
        )
    b1_gal = sample_b1_gallery(b1_eval_raw, distractor_ratio=5, seed=seed)
    rng = np.random.default_rng(seed)
    if len(b1_gal) > max_b2_gallery:
        keep_g = sorted(rng.choice(len(b1_gal), size=max_b2_gallery, replace=False).tolist())
        b2_gal = [b1_gal[i] for i in keep_g]
    else:
        b2_gal = b1_gal

    gal_items = [(w.match_id, w.start_frame) for w in b2_gal]
    gal_embs = extract_window_embeddings(
        stage1_model,
        store,
        gal_items,
        batch_size=batch_size,
        device=device,
        causal=False,
        modality=modality,
        temporal_step_s=temporal_step_s,
        use_amp_bf16=use_bf16,
    )

    n_q = min(max_b2_queries, len(b2_gal))
    q_idx = sorted(rng.choice(len(b2_gal), size=n_q, replace=False).tolist()) if n_q > 0 else []
    q_items = [gal_items[i] for i in q_idx]
    q_series = [b2_gal[i].series_group_id for i in q_idx]

    b2_results: dict[str, object] = {}
    for p_kind in B2_PERTURBATIONS:
        per_sev: dict[str, object] = {}
        for sev in (1, 2, 3):
            q_embs = extract_window_embeddings(
                stage1_model,
                store,
                q_items,
                batch_size=batch_size,
                device=device,
                causal=False,
                modality=modality,
                temporal_step_s=temporal_step_s,
                perturbation_kind=p_kind,
                perturbation_severity=sev,
                perturbation_seed=seed + sev * 17,
                use_amp_bf16=use_bf16,
            )
            per_sev[f"sev_{sev}"] = evaluate_b2_perturbation_retrieval(
                gal_embs,
                q_embs,
                q_idx,
                q_series,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
        b2_results[p_kind] = per_sev

    # ------------------------------------------------------------------
    # 2. Benchmark 3: Level-2 MatchEncoder + B3a/B3b Team Fingerprinting
    # ------------------------------------------------------------------
    train_trajs = extract_match_trajectories(
        stage1_model,
        store,
        [e["match_id"] for e in train_avail],
        device=device,
        batch_size=batch_size,
        modality=modality,
        temporal_step_s=temporal_step_s,
        include_t_swap_dire=True,
        use_amp_bf16=use_bf16,
    )
    eval_trajs = extract_match_trajectories(
        stage1_model,
        store,
        [e["match_id"] for e in eval_avail],
        device=device,
        batch_size=batch_size,
        modality=modality,
        temporal_step_s=temporal_step_s,
        include_t_swap_dire=True,
        use_amp_bf16=use_bf16,
    )

    match_encoder = MatchEncoder(m_cfg)
    s2_cfg = Stage2TrainConfig(epochs=s2_epochs, use_amp_bf16=use_bf16, seed=seed)
    s2_history = train_match_encoder(
        match_encoder,
        train_trajs,
        eval_trajs,
        s2_cfg,
        device=device,
        checkpoint_dir=ckpt_dir,
    )

    eval_z_match = encode_match_embeddings(
        match_encoder,
        eval_trajs,
        max_segments=s2_cfg.max_segments,
        device=device,
        use_amp_bf16=use_bf16,
    )
    eval_z_meanpool = np.stack([t.seg_embs.mean(axis=0) for t in eval_trajs], axis=0).astype(
        np.float32
    )

    entries_by_mid = {e["match_id"]: e for e in eval_avail}
    b3_records, draft_mat, econ_mat = _build_b3_records_and_confounders(
        eval_trajs, store, storage.matches_csv, entries_by_mid
    )

    b3_match_enc = (
        evaluate_b3_team_fingerprinting(
            eval_z_match[: len(b3_records)],
            b3_records,
            draft_embeddings=draft_mat,
            economy_embeddings=econ_mat,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        if b3_records
        else {}
    )
    b3_mean_pool = (
        evaluate_b3_team_fingerprinting(
            eval_z_meanpool[: len(b3_records)],
            b3_records,
            draft_embeddings=draft_mat,
            economy_embeddings=econ_mat,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        if b3_records
        else {}
    )

    # ------------------------------------------------------------------
    # 3. Benchmark 5a: Label Efficiency Curve {1%, 5%, 10%, 25%, 100%}
    # ------------------------------------------------------------------
    if eval_partition == "test":
        val_entries = load_split_entries(
            storage.splits_manifest, split_name, "val", stage=stage_num, core_pro_only=True
        )
        p_tr_entries = train_avail
        p_tu_entries = [e for e in val_entries if store.has_match(e["match_id"])]
    else:
        p_tr_entries, p_tu_entries = _split_train_for_tuning(train_avail)

    def _collect_b4ab(
        entries: Sequence[SplitEntry],
    ) -> tuple[list[B4AWinProbSample], list[B4BVaepSample]]:
        sa: list[B4AWinProbSample] = []
        sb: list[B4BVaepSample] = []
        for e in entries:
            mid = e["match_id"]
            sgid = e["series_group_id"]
            w = store.read_match(mid)
            sa.extend(
                extract_b4a_winprob_samples(mid, sgid, int(w.hero_x.shape[0]), e["radiant_win"])
            )
            sb.extend(extract_b4b_vaep_samples(mid, sgid, w.hero_x, w.global_x, step_s=b4b_step_s))
        return sa, sb

    b4a_tr, b4b_tr = _collect_b4ab(p_tr_entries)
    b4a_tu, b4b_tu = _collect_b4ab(p_tu_entries)
    b4a_ev, b4b_ev = _collect_b4ab(eval_avail)

    def _ext_c(mids: Sequence[int], qfs: Sequence[int]) -> NDArray[np.float32]:
        items = [(m, max(0, q - DEFAULT_WINDOW_S + 1)) for m, q in zip(mids, qfs, strict=True)]
        return extract_window_embeddings(
            stage1_model,
            store,
            items,
            batch_size=batch_size,
            device=device,
            causal=True,
            modality=modality,
            temporal_step_s=temporal_step_s,
            use_amp_bf16=use_bf16,
        )

    xa_tr = _ext_c([s.match_id for s in b4a_tr], [s.query_frame for s in b4a_tr])
    xa_tu = _ext_c([s.match_id for s in b4a_tu], [s.query_frame for s in b4a_tu])
    xa_ev = _ext_c([s.match_id for s in b4a_ev], [s.query_frame for s in b4a_ev])
    xb_tr = _ext_c([s.match_id for s in b4b_tr], [s.query_frame for s in b4b_tr])
    xb_tu = _ext_c([s.match_id for s in b4b_tu], [s.query_frame for s in b4b_tu])
    xb_ev = _ext_c([s.match_id for s in b4b_ev], [s.query_frame for s in b4b_ev])

    b5a_b4a: dict[str, object] = {}
    b5a_b4b: dict[str, object] = {}
    for frac in B5A_LABEL_FRACTIONS:
        fkey = f"frac_{int(round(frac * 100)):03d}"
        if b4a_tr and b4a_tu and b4a_ev:
            b5a_b4a[fkey] = fit_eval_binary_linear_probe(
                xa_tr,
                np.array([s.radiant_win for s in b4a_tr], dtype=np.int64),
                [s.series_group_id for s in b4a_tr],
                xa_tu,
                np.array([s.radiant_win for s in b4a_tu], dtype=np.int64),
                xa_ev,
                np.array([s.radiant_win for s in b4a_ev], dtype=np.int64),
                [s.series_group_id for s in b4a_ev],
                label_fraction=frac,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )
        if b4b_tr and b4b_tu and b4b_ev:
            b5a_b4b[fkey] = fit_eval_b4b_vaep_probe(
                xb_tr,
                np.array([s.objective_labels for s in b4b_tr], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_tr], dtype=np.float64),
                [s.series_group_id for s in b4b_tr],
                xb_tu,
                np.array([s.objective_labels for s in b4b_tu], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_tu], dtype=np.float64),
                xb_ev,
                np.array([s.objective_labels for s in b4b_ev], dtype=np.int64),
                np.array([s.delta_nw_60s for s in b4b_ev], dtype=np.float64),
                [s.series_group_id for s in b4b_ev],
                label_fraction=frac,
                seed=seed,
                bootstrap_resamples=bootstrap_resamples,
            )

    summary: dict[str, object] = {
        "arm": arm,
        "run_name": run_name,
        "stage1_ckpt": str(stage1_ckpt),
        "split_name": split_name,
        "eval_partition": eval_partition,
        "shard_profile": shard_profile,
        "seed": seed,
        "b2_noise_robustness": b2_results,
        "b3_match_encoder": b3_match_enc,
        "b3_mean_pool": b3_mean_pool,
        "b5a_label_efficiency": {"b4a_winprob": b5a_b4a, "b4b_vaep": b5a_b4b},
        "stage2_final_epoch": s2_history[-1] if s2_history else {},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "timestamp_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "history.json", {"epochs": s2_history})
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 MatchEncoder + B2/B3/B5a suite.")
    parser.add_argument("--arm", choices=("moba2vec_stage1", "flat_stmae"), required=True)
    parser.add_argument("--stage1-ckpt", type=Path, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--stage-dir", type=str, default="stage2")
    parser.add_argument("--stage-num", type=int, default=2)
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--shard-profile", type=str, default="pro_740")
    parser.add_argument("--split-name", type=str, default="split_b_cross_patch")
    parser.add_argument("--eval-partition", type=str, default="val")
    parser.add_argument("--use-state-recon", action="store_true")
    parser.add_argument("--hero-aware", action="store_true")
    parser.add_argument("--preset", type=str, default="base")
    parser.add_argument("--s2-epochs", type=int, default=30)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--confirm-frozen-eval", action="store_true")
    args = parser.parse_args()

    out = run_stage2_suite(
        arm=args.arm,
        stage1_ckpt=args.stage1_ckpt,
        run_name=args.run_name,
        stage_dir=args.stage_dir,
        stage_num=args.stage_num,
        storage_root=args.storage_root,
        results_root=args.results_root,
        shard_profile=args.shard_profile,
        split_name=args.split_name,
        eval_partition=cast(Partition, args.eval_partition),
        use_state_recon=args.use_state_recon,
        hero_aware=args.hero_aware,
        preset=args.preset,
        s2_epochs=args.s2_epochs,
        device_str=args.device,
        seed=args.seed,
        allow_test=args.allow_test,
        confirm_frozen_eval=args.confirm_frozen_eval,
    )
    print(f"Completed Stage 2 suite -> {out}")


if __name__ == "__main__":
    main()
