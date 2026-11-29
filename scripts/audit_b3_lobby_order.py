#!/usr/bin/env python3
"""Audit the lobby slot-order confounder in Benchmark 3 via exact S_5 x S_5 hero permutation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from moba2vec.baselines_neural import FlatSTMAE, FlatSTMAEConfig
from moba2vec.config import create_output_dir, get_storage_paths, write_json
from moba2vec.dataset import ShardedMatchStore
from moba2vec.determinism import seed_everything
from moba2vec.model import MOBA2VecConfig, MOBA2VecStage1
from moba2vec.retrieval import MatchStyleRecord, evaluate_b3_team_fingerprinting
from moba2vec.schema import DEFAULT_STRIDE_S, DEFAULT_WINDOW_S, PREHORN_SECONDS, apply_t_swap_window
from moba2vec.splits import load_match_records, load_split_entries
from moba2vec.train import load_checkpoint_safetensors


@torch.no_grad()
def _extract_match_mean_embeddings(
    model: MOBA2VecStage1 | FlatSTMAE,
    store: ShardedMatchStore,
    match_ids: list[int],
    *,
    permute_slots: bool,
    device: torch.device,
    seed: int = 0,
    batch_size: int = 256,
) -> tuple[NDArray[np.float32], list[tuple[int, int]]]:
    """Extract per-match MeanPool embeddings (Radiant + Dire), optionally S_5xS_5 permuted."""
    model.eval()
    model.to(device)
    use_bf16 = device.type == "cuda"
    rng = np.random.default_rng(seed)

    # Pre-generate one fixed random S_5 x S_5 permutation per match when permute_slots=True
    perms: dict[int, NDArray[np.int64]] = {}
    for mid in match_ids:
        if permute_slots:
            p_rad = rng.permutation(5)
            p_dir = 5 + rng.permutation(5)
            perms[mid] = np.concatenate([p_rad, p_dir]).astype(np.int64)
        else:
            perms[mid] = np.arange(10, dtype=np.int64)

    out_vecs: list[NDArray[np.float32]] = []
    keys: list[tuple[int, int]] = []

    for mid in match_ids:
        meta = store.match_info(mid)
        n_f = meta["num_frames"]
        starts = list(
            range(
                PREHORN_SECONDS,
                max(PREHORN_SECONDS + 1, n_f - DEFAULT_WINDOW_S + 1),
                DEFAULT_STRIDE_S,
            )
        )
        if not starts:
            starts = [max(0, n_f - DEFAULT_WINDOW_S)]
        perm = perms[mid]

        for persp in (0, 1):
            seg_chunks: list[NDArray[np.float32]] = []
            for b0 in range(0, len(starts), batch_size):
                b_starts = starts[b0 : b0 + batch_size]
                h_l: list[NDArray[np.float32]] = []
                m_l: list[NDArray[np.float32]] = []
                mk_l: list[NDArray[np.bool_]] = []
                e_l: list[NDArray[np.float32]] = []
                g_l: list[NDArray[np.float32]] = []
                for sf in b_starts:
                    w = store.read_window(mid, sf, DEFAULT_WINDOW_S)
                    hx = w.hero_x[:, perm, :]
                    ex = w.edges_cl[:, perm, :, :][:, :, perm, :]
                    mx, mk, gx = w.map_x, w.map_mask, w.global_x
                    if persp == 1:
                        hx, mx, ex, gx = apply_t_swap_window(hx, mx, ex, gx)
                    h_l.append(hx)
                    m_l.append(mx)
                    mk_l.append(mk)
                    e_l.append(ex)
                    g_l.append(gx)

                ht = torch.from_numpy(np.stack(h_l, axis=0)).to(device, non_blocking=True)
                mt = torch.from_numpy(np.stack(m_l, axis=0)).to(device, non_blocking=True)
                mkt = torch.from_numpy(np.stack(mk_l, axis=0)).to(device, non_blocking=True)
                et = torch.from_numpy(np.stack(e_l, axis=0)).to(device, non_blocking=True)
                gt = torch.from_numpy(np.stack(g_l, axis=0)).to(device, non_blocking=True)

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
                seg_chunks.append(z.float().cpu().numpy().astype(np.float32))

            all_segs = np.concatenate(seg_chunks, axis=0)
            out_vecs.append(all_segs.mean(axis=0))
            keys.append((mid, persp))

    return np.stack(out_vecs, axis=0), keys


def run_b3_permutation_audit(
    *,
    moba_ckpt: Path,
    flat_ckpt: Path,
    run_name: str = "b3_lobby_order_audit",
    storage_root: Path | None = None,
    results_root: Path | None = None,
    shard_profile: str = "pro_740",
    preset: str = "base",
    device_str: str = "auto",
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> Path:
    """Compare B3 Team Fingerprinting under original pid order vs random S_5 x S_5 slot order."""
    seed_everything(seed, deterministic_algorithms=(device_str == "cpu"))
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )
    storage = get_storage_paths(storage_root)
    res_root = results_root if results_root is not None else Path("results")
    out_dir = create_output_dir(res_root / "stage2_audits" / run_name)

    val_entries = load_split_entries(
        storage.splits_manifest, "split_b_cross_patch", "val", stage=2, core_pro_only=True
    )
    store = ShardedMatchStore(storage.shards_dir / shard_profile)
    val_avail = [e for e in val_entries if store.has_match(e["match_id"])]
    val_mids = [e["match_id"] for e in val_avail]
    entries_by_mid = {e["match_id"]: e for e in val_avail}
    rec_by_mid = {r.match_id: r for r in load_match_records(storage.matches_csv)}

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
        use_state_recon=True,
    )
    moba = MOBA2VecStage1(m_cfg)
    load_checkpoint_safetensors(moba, moba_ckpt, device)

    flat = FlatSTMAE(FlatSTMAEConfig.tiny() if preset == "tiny" else FlatSTMAEConfig())
    load_checkpoint_safetensors(flat, flat_ckpt, device)

    results: dict[str, object] = {}
    for label, model in (("moba2vec_v3", moba), ("flat_stmae", flat)):
        per_mode: dict[str, object] = {}
        for mode_name, perm_flag in (("original_pid_order", False), ("permuted_s5_x_s5", True)):
            embs, keys = _extract_match_mean_embeddings(
                model, store, val_mids, permute_slots=perm_flag, device=device, seed=seed
            )
            recs: list[MatchStyleRecord] = []
            keep_idx: list[int] = []
            for idx, (mid, persp) in enumerate(keys):
                mrec = rec_by_mid.get(mid)
                entry = entries_by_mid.get(mid)
                if mrec is None or entry is None:
                    continue
                h_ids = store.match_info(mid)["hero_ids"]
                recs.append(
                    MatchStyleRecord(
                        match_id=mid,
                        series_group_id=entry["series_group_id"],
                        team_id=mrec.radiant_team_id if persp == 0 else mrec.dire_team_id,
                        start_ts_days=mrec.start_time_utc.timestamp() / 86400.0,
                        duration_s=mrec.duration_s,
                        won=mrec.radiant_win if persp == 0 else (not mrec.radiant_win),
                        hero_ids=frozenset(h_ids[:5] if persp == 0 else h_ids[5:10]),
                    )
                )
                keep_idx.append(idx)
            per_mode[mode_name] = evaluate_b3_team_fingerprinting(
                embs[keep_idx], recs, bootstrap_resamples=bootstrap_resamples, seed=seed
            )
        results[label] = per_mode

    write_json(
        out_dir / "summary.json", {"audit": "b3_lobby_slot_order_permutation", "results": results}
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit B3 lobby slot-order confounder via S_5xS_5 permutation."
    )
    parser.add_argument("--moba-ckpt", type=Path, required=True)
    parser.add_argument("--flat-ckpt", type=Path, required=True)
    parser.add_argument("--run-name", type=str, default="b3_lobby_order_audit")
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--shard-profile", type=str, default="pro_740")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = run_b3_permutation_audit(
        moba_ckpt=args.moba_ckpt,
        flat_ckpt=args.flat_ckpt,
        run_name=args.run_name,
        storage_root=args.storage_root,
        results_root=args.results_root,
        shard_profile=args.shard_profile,
        device_str=args.device,
        seed=args.seed,
    )
    print(f"Completed B3 lobby-order audit -> {out}")


if __name__ == "__main__":
    main()
