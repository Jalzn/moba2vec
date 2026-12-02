"""Stage 0 Integrity Gate: CPU math/data verification and H100 I/O, VRAM & repeatability."""

from __future__ import annotations

import argparse
import copy
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from moba2vec.config import get_storage_paths, read_json, sha256_file, write_json
from moba2vec.dataset import ShardedMatchStore, SSLSegmentDataset
from moba2vec.determinism import seed_everything
from moba2vec.losses import (
    sample_contiguous_block_mask,
    st_jepa_loss,
    tactical_infonce_loss,
    update_ema_parameters,
    vicreg_var_cov_loss,
)
from moba2vec.metrics import compute_rankme
from moba2vec.model import MOBA2VecConfig, MOBA2VecStage1, count_parameters
from moba2vec.schema import (
    B1_MASKED_EDGE_CL_INDICES,
    B1_MASKED_GLOBAL_INDICES,
    B1_MASKED_HERO_INDICES,
    MAP_INDEX,
    apply_event_tag_mask_window,
    apply_t_swap_window,
)
from moba2vec.splits import verify_splits_manifest


def run_cpu_gate(
    storage_root: Path,
    *,
    profile: str = "sample",
    seed: int = 0,
) -> dict[str, object]:
    """Run all Stage 0 CPU checks: splits, shards, S_5xS_5, T_180, causality, overfit."""
    paths = get_storage_paths(storage_root)
    manifest = read_json(paths.splits_manifest)
    splits_audit = verify_splits_manifest(manifest)

    shard_dir = paths.shards_dir / profile
    etl_audit = read_json(shard_dir / "etl_audit.json")
    store = ShardedMatchStore(shard_dir)
    mids = store.match_ids()
    if not mids:
        raise ValueError(f"No matches found in shard directory: {shard_dir}")

    # 1. Sample data hygiene & Event-Tag-Masked check
    win = store.read_window(mids[0], start_frame=60, window_s=16)
    finite_ok = bool(
        np.isfinite(win.hero_x).all()
        and np.isfinite(win.map_x).all()
        and np.isfinite(win.edges_cl).all()
        and np.isfinite(win.global_x).all()
    )
    coords_in_bounds = bool(
        np.all(win.hero_x[:, :, 0:2] >= -1.001) and np.all(win.hero_x[:, :, 0:2] <= 1.001)
    )
    mh, mm, mmk, me, mg = apply_event_tag_mask_window(
        win.hero_x, win.map_x, win.map_mask, win.edges_cl, win.global_x
    )
    bldg_or_rosh = (win.map_x[:, :, MAP_INDEX["is_building"]] > 0.5) | (
        win.map_x[:, :, MAP_INDEX["is_roshan"]] > 0.5
    )
    mask_zero_ok = bool(
        np.all(mh[:, :, list(B1_MASKED_HERO_INDICES)] == 0.0)
        and np.all(mg[:, list(B1_MASKED_GLOBAL_INDICES)] == 0.0)
        and np.all(me[:, :, :, list(B1_MASKED_EDGE_CL_INDICES)] == 0.0)
        and not np.any(mmk[bldg_or_rosh])
        and np.all(mm[bldg_or_rosh] == 0.0)
    )

    # 2. Exact S_5 x S_5 invariance & T_180 equivariance
    seed_everything(seed)
    cfg = MOBA2VecConfig.tiny()
    model = MOBA2VecStage1(cfg).eval()

    h_t = torch.from_numpy(win.hero_x[:4])
    m_t = torch.from_numpy(win.map_x[:4])
    mk_t = torch.from_numpy(win.map_mask[:4])
    e_t = torch.from_numpy(win.edges_cl[:4])
    g_t = torch.from_numpy(win.global_x[:4])

    perm = torch.tensor([2, 4, 0, 3, 1, 7, 9, 5, 8, 6], dtype=torch.long)
    with torch.no_grad():
        f_orig, sym_a, diff_a = model.frame_encoder.forward_decomposed(h_t, m_t, mk_t, e_t, g_t)
        f_perm, _, _ = model.frame_encoder.forward_decomposed(
            h_t[:, perm, :], m_t, mk_t, e_t[:, perm, :, :][:, :, perm, :], g_t
        )
        s5_err = float((f_orig - f_perm).abs().max().item())

        hs, ms, es, gs = apply_t_swap_window(
            win.hero_x[:4], win.map_x[:4], win.edges_cl[:4], win.global_x[:4]
        )
        _, sym_b, diff_b = model.frame_encoder.forward_decomposed(
            torch.from_numpy(hs),
            torch.from_numpy(ms),
            mk_t,
            torch.from_numpy(es),
            torch.from_numpy(gs),
        )
        t180_sym_err = float((sym_a - sym_b).abs().max().item())
        t180_diff_err = float((diff_a + diff_b).abs().max().item())

        # 3. Strict online causality check
        frames = model.encode_frames(
            torch.from_numpy(win.hero_x).unsqueeze(0),
            torch.from_numpy(win.map_x).unsqueeze(0),
            torch.from_numpy(win.map_mask).unsqueeze(0),
            torch.from_numpy(win.edges_cl).unsqueeze(0),
            torch.from_numpy(win.global_x).unsqueeze(0),
        )
        frames_p = frames.clone()
        frames_p[:, 8:, :] = frames_p[:, 8:, :] + 3.0
        seq_a = model.segment_encoder.encode_sequence(frames, causal=True)
        seq_b = model.segment_encoder.encode_sequence(frames_p, causal=True)
        causality_err = float((seq_a[:, :8, :] - seq_b[:, :8, :]).abs().max().item())

    # 4. 10-step 1-batch overfit + RankMe + safetensors round-trip
    seed_everything(seed)
    online = MOBA2VecStage1(cfg).train()
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(online.parameters(), lr=3e-3)

    bsz = 4
    w_s = 12
    bh = torch.from_numpy(win.hero_x[:w_s]).unsqueeze(0).repeat(bsz, 1, 1, 1)
    bh = bh + 0.05 * torch.randn_like(bh)
    bm = torch.from_numpy(win.map_x[:w_s]).unsqueeze(0).repeat(bsz, 1, 1, 1)
    bmk = torch.from_numpy(win.map_mask[:w_s]).unsqueeze(0).repeat(bsz, 1, 1)
    be = torch.from_numpy(win.edges_cl[:w_s]).unsqueeze(0).repeat(bsz, 1, 1, 1, 1)
    bg = torch.from_numpy(win.global_x[:w_s]).unsqueeze(0).repeat(bsz, 1, 1)
    m_ids = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    s_frs = torch.tensor([60, 240, 60, 240], dtype=torch.long)

    losses: list[float] = []
    last_z: torch.Tensor | None = None
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        z1, q1, _ = online(bh, bm, bmk, be, bg)
        _, q2, _ = online(bh + 0.005, bm, bmk, be, bg)
        mask = sample_contiguous_block_mask(bsz, w_s, mask_ratio=0.4, num_blocks=2)
        f_v1 = online.encode_frames(bh, bm, bmk, be, bg)
        ctx = online.segment_encoder.encode_sequence(f_v1, visible_mask=~mask)
        pred = online.jepa_predictor(ctx, mask)
        with torch.no_grad():
            _, _, tgt_seq = target(bh, bm, bmk, be, bg)
        loss = (
            st_jepa_loss(pred, tgt_seq, mask)
            + 0.5 * tactical_infonce_loss(q1, q2, m_ids, s_frs)
            + 0.05 * vicreg_var_cov_loss(z1)
        )
        loss.backward()
        opt.step()
        update_ema_parameters(online, target, momentum=0.95)
        losses.append(float(loss.item()))
        last_z = z1.detach()

    assert last_z is not None
    rankme = compute_rankme(last_z)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "gate.safetensors"
        save_file(online.state_dict(), str(ckpt))
        reloaded = MOBA2VecStage1(cfg).eval()
        reloaded.load_state_dict(load_file(str(ckpt)))
        online.eval()
        with torch.no_grad():
            za, _, _ = online(bh, bm, bmk, be, bg)
            zb, _, _ = reloaded(bh, bm, bmk, be, bg)
        safetensors_exact = bool(torch.equal(za, zb))

    checks = {
        "splits_zero_leakage": all(v["zero_leakage_verified"] for v in splits_audit.values()),
        "finite_tensors": finite_ok,
        "coords_in_bounds": coords_in_bounds,
        "event_tag_mask_zeros": mask_zero_ok,
        "s5_invariance_ok": s5_err < 1e-5,
        "t180_equivariance_ok": t180_sym_err < 1e-5 and t180_diff_err < 1e-5,
        "strict_causality_ok": causality_err == 0.0,
        "overfit_loss_decreased": losses[-1] < losses[0],
        "rankme_non_collapsed": rankme > 1.0,
        "safetensors_roundtrip_exact": safetensors_exact,
    }
    passed = all(checks.values())

    return {
        "mode": "cpu",
        "profile": profile,
        "passed": passed,
        "checks": checks,
        "metrics": {
            "s5_max_abs_diff": s5_err,
            "t180_sym_max_abs_diff": t180_sym_err,
            "t180_diff_max_abs_sum": t180_diff_err,
            "causality_max_abs_diff": causality_err,
            "overfit_loss_start": losses[0],
            "overfit_loss_end": losses[-1],
            "overfit_rankme": rankme,
            "base_model_params": count_parameters(MOBA2VecStage1(MOBA2VecConfig())),
        },
        "splits_manifest_sha256": sha256_file(paths.splits_manifest),
        "etl_audit": etl_audit,
    }


def run_gpu_gate(
    storage_root: Path,
    *,
    profile: str = "pro_740",
    batch_matches: int = 32,
    segments_per_match: int = 4,
    num_workers: int = 8,
    num_steps: int = 20,
    seed: int = 0,
) -> dict[str, object]:
    """Run Stage 0 H100 GPU gate: bitwise repeatability, I/O wait, VRAM peak & bf16 stability."""
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 0 GPU gate requires a CUDA GPU (run on infinity-h100-1)")

    paths = get_storage_paths(storage_root)
    disk_free_gb = shutil.disk_usage(paths.root).free / (1024.0**3)
    shard_dir = paths.shards_dir / profile
    store = ShardedMatchStore(shard_dir)
    mids = store.match_ids()
    eff_batch_m = min(batch_matches, max(1, len(mids)))

    # 1. Bitwise repeatability check (2 identical 3-step runs on CUDA with tiny config)
    def _short_deterministic_run() -> dict[str, torch.Tensor]:
        seed_everything(seed, deterministic_algorithms=True)
        m = MOBA2VecStage1(MOBA2VecConfig.tiny()).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        win = store.read_window(mids[0], start_frame=60, window_s=10)
        bh = torch.from_numpy(win.hero_x).unsqueeze(0).repeat(2, 1, 1, 1).cuda()
        bm = torch.from_numpy(win.map_x).unsqueeze(0).repeat(2, 1, 1, 1).cuda()
        bmk = torch.from_numpy(win.map_mask).unsqueeze(0).repeat(2, 1, 1).cuda()
        be = torch.from_numpy(win.edges_cl).unsqueeze(0).repeat(2, 1, 1, 1, 1).cuda()
        bg = torch.from_numpy(win.global_x).unsqueeze(0).repeat(2, 1, 1).cuda()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            z1, _, _ = m(bh, bm, bmk, be, bg)
            loss = vicreg_var_cov_loss(z1)
            loss.backward()
            opt.step()
        return {k: v.detach().cpu() for k, v in m.state_dict().items()}

    state_a = _short_deterministic_run()
    state_b = _short_deterministic_run()
    differing_tensors = sum(1 for k in state_a if not torch.equal(state_a[k], state_b[k]))

    # 2. Full Base model (bf16) I/O + VRAM benchmark
    seed_everything(seed, deterministic_algorithms=False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats()

    ds = SSLSegmentDataset(store, mids, window_s=30, segments_per_match=segments_per_match)
    loader = DataLoader(
        ds,
        batch_size=eff_batch_m,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    cfg = MOBA2VecConfig()
    online = MOBA2VecStage1(cfg).cuda()
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(online.parameters(), lr=3e-4)

    data_wait_s = 0.0
    total_step_s = 0.0
    non_finite_steps = 0
    steps_done = 0
    it = iter(loader)

    for _ in range(num_steps):
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        t_data = time.perf_counter()

        v1 = batch["view1"]
        v2 = batch["view2"]
        bm_sz, ns = batch["match_id"].shape
        bsz = bm_sz * ns
        m_ids = batch["match_id"].reshape(bsz).cuda(non_blocking=True)
        s_frs = batch["start_frame"].reshape(bsz).cuda(non_blocking=True)

        h1 = v1["hero_x"].reshape(bsz, 30, 10, -1).cuda(non_blocking=True)
        m1 = v1["map_x"].reshape(bsz, 30, 48, -1).cuda(non_blocking=True)
        mk1 = v1["map_mask"].reshape(bsz, 30, 48).cuda(non_blocking=True)
        e1 = v1["edges_cl"].reshape(bsz, 30, 10, 10, -1).cuda(non_blocking=True)
        g1 = v1["global_x"].reshape(bsz, 30, -1).cuda(non_blocking=True)

        h2 = v2["hero_x"].reshape(bsz, 30, 10, -1).cuda(non_blocking=True)
        m2 = v2["map_x"].reshape(bsz, 30, 48, -1).cuda(non_blocking=True)
        mk2 = v2["map_mask"].reshape(bsz, 30, 48).cuda(non_blocking=True)
        e2 = v2["edges_cl"].reshape(bsz, 30, 10, 10, -1).cuda(non_blocking=True)
        g2 = v2["global_x"].reshape(bsz, 30, -1).cuda(non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mask = sample_contiguous_block_mask(bsz, 30, device=h1.device)
            z1, q1, ctx = online(h1, m1, mk1, e1, g1, visible_mask=~mask)
            _, q2, _ = online(h2, m2, mk2, e2, g2)
            pred = online.jepa_predictor(ctx, mask)
            with torch.no_grad():
                _, _, tgt_seq = target(h1, m1, mk1, e1, g1)
            loss = (
                st_jepa_loss(pred, tgt_seq, mask)
                + 0.5 * tactical_infonce_loss(q1, q2, m_ids, s_frs)
                + 0.05 * vicreg_var_cov_loss(z1)
            )
        if not torch.isfinite(loss):
            non_finite_steps += 1
        loss.backward()
        opt.step()
        update_ema_parameters(online, target, momentum=0.996)
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        if steps_done >= 2:  # skip warmup steps
            data_wait_s += t_data - t0
            total_step_s += t_end - t0
        steps_done += 1

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024.0**3)
    data_wait_pct = 100.0 * data_wait_s / max(total_step_s, 1e-6)
    measured_steps = max(1, steps_done - 2)
    segs_per_sec = (measured_steps * eff_batch_m * segments_per_match) / max(total_step_s, 1e-6)

    checks = {
        "bitwise_repeatable": differing_tensors == 0,
        "bf16_finite": non_finite_steps == 0,
        "vram_under_65gb": peak_vram_gb < 65.0,
        "data_wait_under_15pct": data_wait_pct < 15.0,
        "disk_free_over_100gb": disk_free_gb >= 100.0,
    }
    return {
        "mode": "gpu",
        "gpu_name": torch.cuda.get_device_name(0),
        "profile": profile,
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "differing_tensors": differing_tensors,
            "non_finite_steps": non_finite_steps,
            "peak_vram_gb": round(peak_vram_gb, 2),
            "data_wait_pct": round(data_wait_pct, 2),
            "segments_per_sec": round(segs_per_sec, 1),
            "disk_free_gb": round(disk_free_gb, 1),
            "batch_segments": eff_batch_m * segments_per_match,
        },
        "splits_manifest_sha256": sha256_file(paths.splits_manifest),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--mode", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--profile", type=str, default="sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = get_storage_paths(args.storage_root)
    if args.mode == "cpu":
        report = run_cpu_gate(paths.root, profile=args.profile, seed=args.seed)
    else:
        report = run_gpu_gate(paths.root, profile=args.profile, seed=args.seed)

    if args.out is not None:
        write_json(args.out, report, overwrite=args.overwrite)

    print(f"Stage 0 Gate ({args.mode}, profile={args.profile}): passed={report['passed']}")
    print(f"  checks:  {report['checks']}")
    print(f"  metrics: {report['metrics']}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
