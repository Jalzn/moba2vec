"""Stage 2 training for Level-2 MatchEncoder over frozen Stage 1 play trajectories."""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import final, override

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from moba2vec.baselines_neural import FlatSTMAE
from moba2vec.dataset import ModalityMode, ShardedMatchStore
from moba2vec.determinism import worker_init_fn
from moba2vec.losses import (
    sample_contiguous_block_mask,
    st_jepa_loss,
    update_ema_parameters,
    vicreg_var_cov_loss,
)
from moba2vec.metrics import compute_rankme
from moba2vec.model import MatchEncoder, MOBA2VecStage1
from moba2vec.schema import (
    DEFAULT_STRIDE_S,
    DEFAULT_WINDOW_S,
    PREHORN_SECONDS,
    apply_t_swap_window,
)
from moba2vec.train import (
    extract_window_embeddings,
    save_checkpoint_safetensors,
)


@dataclass(frozen=True)
class MatchTrajectory:
    """Frozen Stage-1 play embedding sequence for one match perspective (Radiant or T_swap Dire)."""

    match_id: int
    perspective: int  # 0 = Radiant (original), 1 = Dire (T_swap)
    seg_embs: NDArray[np.float32]  # (M, d_seg)
    seg_times_s: NDArray[np.float32]  # (M,)
    duration_s: float


@dataclass(frozen=True)
class Stage2TrainConfig:
    """Hyperparameters for Level-2 MatchEncoder SSL training."""

    epochs: int = 30
    batch_size: int = 64
    max_segments: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 3
    grad_clip: float = 1.0
    mask_ratio: float = 0.35
    seg_drop_p: float = 0.15
    noise_std: float = 0.02
    ema_momentum_start: float = 0.99
    ema_momentum_end: float = 0.999
    lambda_jepa: float = 1.0
    lambda_nce: float = 0.5
    lambda_vc: float = 0.05
    temperature: float = 0.10
    use_amp_bf16: bool = True
    seed: int = 0


def _autocast_ctx(
    device: torch.device, use_amp_bf16: bool
) -> contextlib.AbstractContextManager[object]:
    if device.type == "cuda" and use_amp_bf16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def extract_match_trajectories(
    stage1_model: MOBA2VecStage1 | FlatSTMAE,
    store: ShardedMatchStore,
    match_ids: Sequence[int],
    *,
    device: torch.device,
    window_s: int = DEFAULT_WINDOW_S,
    stride_s: int = DEFAULT_STRIDE_S,
    batch_size: int = 256,
    modality: ModalityMode = "full",
    temporal_step_s: int = 1,
    include_t_swap_dire: bool = True,
    num_workers: int = 0,
    use_amp_bf16: bool = True,
) -> list[MatchTrajectory]:
    """Extract Stage-1 play embedding sequences for each match (Radiant + optional T_swap Dire)."""
    items: list[tuple[int, int]] = []
    match_slices: list[tuple[int, int, int, list[float], float]] = []

    for mid in match_ids:
        if not store.has_match(mid):
            continue
        meta = store.match_info(mid)
        n_frames = meta["num_frames"]
        starts = list(
            range(PREHORN_SECONDS, max(PREHORN_SECONDS + 1, n_frames - window_s + 1), stride_s)
        )
        if not starts:
            starts = [max(0, n_frames - window_s)]
        i0 = len(items)
        for sf in starts:
            items.append((mid, sf))
        i1 = len(items)
        times = [float(max(0, sf - PREHORN_SECONDS)) for sf in starts]
        dur = float(max(1, n_frames - PREHORN_SECONDS))
        match_slices.append((mid, i0, i1, times, dur))

    if not items:
        return []

    embs_rad = extract_window_embeddings(
        stage1_model,
        store,
        items,
        window_s=window_s,
        batch_size=batch_size,
        device=device,
        causal=False,
        modality=modality,
        temporal_step_s=temporal_step_s,
        num_workers=num_workers,
        use_amp_bf16=use_amp_bf16,
    )

    trajectories: list[MatchTrajectory] = []
    for mid, i0, i1, times, dur in match_slices:
        trajectories.append(
            MatchTrajectory(
                match_id=mid,
                perspective=0,
                seg_embs=embs_rad[i0:i1],
                seg_times_s=np.array(times, dtype=np.float32),
                duration_s=dur,
            )
        )

    if include_t_swap_dire:
        stage1_model.eval()
        stage1_model.to(device)
        dim = (
            stage1_model.cfg.d_seg
            if isinstance(stage1_model, MOBA2VecStage1)
            else stage1_model.cfg.d_model
        )
        embs_dir = np.zeros((len(items), dim), dtype=np.float32)
        for b0 in range(0, len(items), batch_size):
            batch_items = items[b0 : b0 + batch_size]
            h_list: list[NDArray[np.float32]] = []
            m_list: list[NDArray[np.float32]] = []
            mk_list: list[NDArray[np.bool_]] = []
            e_list: list[NDArray[np.float32]] = []
            g_list: list[NDArray[np.float32]] = []
            for mid, sf in batch_items:
                w = store.read_window(mid, sf, window_s)
                hs, ms, es, gs = apply_t_swap_window(w.hero_x, w.map_x, w.edges_cl, w.global_x)
                h_list.append(hs)
                m_list.append(ms)
                mk_list.append(w.map_mask)
                e_list.append(es)
                g_list.append(gs)

            hx = torch.from_numpy(np.stack(h_list, axis=0)).to(device, non_blocking=True)
            mx = torch.from_numpy(np.stack(m_list, axis=0)).to(device, non_blocking=True)
            mk = torch.from_numpy(np.stack(mk_list, axis=0)).to(device, non_blocking=True)
            ex = torch.from_numpy(np.stack(e_list, axis=0)).to(device, non_blocking=True)
            gx = torch.from_numpy(np.stack(g_list, axis=0)).to(device, non_blocking=True)
            with _autocast_ctx(device, use_amp_bf16):
                if isinstance(stage1_model, MOBA2VecStage1):
                    z, _, _ = stage1_model(hx, mx, mk, ex, gx, causal=False)
                else:
                    z = stage1_model.encode_window(hx, mx, mk, ex, gx, causal=False)
            embs_dir[b0 : b0 + len(batch_items)] = z.float().cpu().numpy().astype(np.float32)

        for mid, i0, i1, times, dur in match_slices:
            trajectories.append(
                MatchTrajectory(
                    match_id=mid,
                    perspective=1,
                    seg_embs=embs_dir[i0:i1],
                    seg_times_s=np.array(times, dtype=np.float32),
                    duration_s=dur,
                )
            )

    return trajectories


@final
class MatchTrajectoryDataset(Dataset[dict[str, torch.Tensor]]):
    """Padded trajectory dataset producing paired augmented views for Level-2 MatchEncoder SSL."""

    def __init__(
        self,
        trajectories: Sequence[MatchTrajectory],
        *,
        max_segments: int = 256,
        seg_drop_p: float = 0.15,
        noise_std: float = 0.02,
        augment: bool = True,
    ) -> None:
        self.trajectories = list(trajectories)
        self.max_segments = max_segments
        self.seg_drop_p = seg_drop_p
        self.noise_std = noise_std
        self.augment = augment

    def __len__(self) -> int:
        return len(self.trajectories)

    def _pad_and_aug(
        self, traj: MatchTrajectory, rng: np.random.Generator
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
        m_len, dim = traj.seg_embs.shape
        use_len = min(m_len, self.max_segments)
        embs = np.zeros((self.max_segments, dim), dtype=np.float32)
        times = np.zeros((self.max_segments,), dtype=np.float32)
        valid = np.zeros((self.max_segments,), dtype=np.bool_)

        e_slice = traj.seg_embs[:use_len].copy()
        t_slice = traj.seg_times_s[:use_len].copy()
        v_slice = np.ones((use_len,), dtype=np.bool_)

        if self.augment:
            if self.noise_std > 0.0:
                e_slice = e_slice + rng.normal(0.0, self.noise_std, size=e_slice.shape).astype(
                    np.float32
                )
            if self.seg_drop_p > 0.0 and use_len > 4:
                drop = rng.random(use_len) < self.seg_drop_p
                if not drop.all():
                    v_slice[drop] = False

        embs[:use_len] = e_slice
        times[:use_len] = t_slice
        valid[:use_len] = v_slice
        return embs, times, valid

    @override
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        traj = self.trajectories[idx]
        rng = np.random.default_rng()
        e1, t1, v1 = self._pad_and_aug(traj, rng)
        e2, t2, v2 = self._pad_and_aug(traj, rng)
        return {
            "e1": torch.from_numpy(e1),
            "t1": torch.from_numpy(t1),
            "v1": torch.from_numpy(v1),
            "e2": torch.from_numpy(e2),
            "t2": torch.from_numpy(t2),
            "v2": torch.from_numpy(v2),
            "duration_s": torch.tensor(traj.duration_s, dtype=torch.float32),
            "match_id": torch.tensor(traj.match_id, dtype=torch.int64),
        }


def _match_infonce(q1: torch.Tensor, q2: torch.Tensor, temperature: float) -> torch.Tensor:
    bsz = q1.shape[0]
    if bsz < 2:
        return q1.sum() * 0.0
    u1 = torch.nn.functional.normalize(q1.float(), dim=-1)
    u2 = torch.nn.functional.normalize(q2.float(), dim=-1)
    logits = torch.matmul(u1, u2.T) / temperature
    labels = torch.arange(bsz, device=q1.device, dtype=torch.long)
    return 0.5 * (
        torch.nn.functional.cross_entropy(logits, labels)
        + torch.nn.functional.cross_entropy(logits.T, labels)
    )


def train_match_encoder(
    model: MatchEncoder,
    train_trajs: Sequence[MatchTrajectory],
    val_trajs: Sequence[MatchTrajectory],
    cfg: Stage2TrainConfig,
    *,
    device: torch.device,
    checkpoint_dir: Path | None = None,
) -> list[dict[str, float]]:
    """Train Level-2 MatchEncoder with Match ST-JEPA + Match InfoNCE + VICReg."""
    model.to(device)
    target = copy.deepcopy(model).to(device)
    for p in target.parameters():
        p.requires_grad_(False)
    target.eval()

    train_ds = MatchTrajectoryDataset(
        train_trajs,
        max_segments=cfg.max_segments,
        seg_drop_p=cfg.seg_drop_p,
        noise_std=cfg.noise_std,
        augment=True,
    )
    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, max(1, len(train_ds))),
        shuffle=True,
        worker_init_fn=worker_init_fn,
        generator=gen,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95)
    )
    total_steps = cfg.epochs * max(1, len(train_loader))
    warmup_steps = cfg.warmup_epochs * max(1, len(train_loader))
    step = 0
    history: list[dict[str, float]] = []

    for epoch in range(cfg.epochs):
        model.train()
        ep_loss: list[float] = []
        ep_jepa: list[float] = []
        ep_nce: list[float] = []

        for batch in train_loader:
            lr = _cosine_lr(step, total_steps, warmup_steps, cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            e1 = batch["e1"].to(device, non_blocking=True)
            t1 = batch["t1"].to(device, non_blocking=True)
            v1 = batch["v1"].to(device, non_blocking=True)
            e2 = batch["e2"].to(device, non_blocking=True)
            t2 = batch["t2"].to(device, non_blocking=True)
            v2 = batch["v2"].to(device, non_blocking=True)
            dur = batch["duration_s"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device, cfg.use_amp_bf16):
                z1, _, _ = model(e1, t1, dur, v1)
                z2, _, _ = model(e2, t2, dur, v2)
                q1 = model.proj_head(z1)
                q2 = model.proj_head(z2)

                # Match-level ST-JEPA on valid segments
                mask = sample_contiguous_block_mask(
                    e1.shape[0], e1.shape[1], mask_ratio=cfg.mask_ratio, device=device
                )
                mask = mask & v1
                # Ensure every sample retains >=1 visible valid token
                ctx_valid = v1 & (~mask)
                empty_ctx = ~ctx_valid.any(dim=1)
                if empty_ctx.any():
                    ctx_valid[empty_ctx, 0] = True
                    mask[empty_ctx, 0] = False
                _, traj_ctx, _ = model(e1, t1, dur, ctx_valid)
                pred_traj = model.predictor(traj_ctx, mask)
                with torch.no_grad():
                    _, traj_tgt, _ = target(e1, t1, dur, v1)

                loss_jepa = st_jepa_loss(pred_traj, traj_tgt, mask)
                loss_nce = _match_infonce(q1, q2, cfg.temperature)
                loss_vc = 0.5 * (vicreg_var_cov_loss(z1) + vicreg_var_cov_loss(z2))
                loss = (
                    cfg.lambda_jepa * loss_jepa
                    + cfg.lambda_nce * loss_nce
                    + cfg.lambda_vc * loss_vc
                )

            loss.backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            progress = float(step) / float(max(1, total_steps - 1))
            mom = (
                cfg.ema_momentum_start + (cfg.ema_momentum_end - cfg.ema_momentum_start) * progress
            )
            update_ema_parameters(model, target, momentum=mom)
            step += 1

            ep_loss.append(float(loss.item()))
            ep_jepa.append(float(loss_jepa.item()))
            ep_nce.append(float(loss_nce.item()))

        val_z = encode_match_embeddings(
            model,
            val_trajs,
            max_segments=cfg.max_segments,
            device=device,
            use_amp_bf16=cfg.use_amp_bf16,
        )
        val_rankme = compute_rankme(val_z) if val_z.shape[0] >= 2 else 0.0
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_loss": float(np.mean(ep_loss)) if ep_loss else float("nan"),
                "train_jepa": float(np.mean(ep_jepa)) if ep_jepa else float("nan"),
                "train_nce": float(np.mean(ep_nce)) if ep_nce else float("nan"),
                "val_rankme": val_rankme,
            }
        )

    if checkpoint_dir is not None:
        save_checkpoint_safetensors(model, checkpoint_dir / "stage2_match_encoder.safetensors")
    return history


@torch.no_grad()
def encode_match_embeddings(
    model: MatchEncoder,
    trajs: Sequence[MatchTrajectory],
    *,
    max_segments: int = 256,
    batch_size: int = 128,
    device: torch.device,
    use_amp_bf16: bool = True,
) -> NDArray[np.float32]:
    """Encode MatchTrajectory list into (N, d_match) float32 match embeddings."""
    if not trajs:
        return np.zeros((0, model.cfg.d_match), dtype=np.float32)

    ds = MatchTrajectoryDataset(trajs, max_segments=max_segments, augment=False)
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        ds, batch_size=batch_size, shuffle=False
    )
    model.eval()
    model.to(device)
    out: list[NDArray[np.float32]] = []
    for batch in loader:
        e1 = batch["e1"].to(device, non_blocking=True)
        t1 = batch["t1"].to(device, non_blocking=True)
        v1 = batch["v1"].to(device, non_blocking=True)
        dur = batch["duration_s"].to(device, non_blocking=True)
        with _autocast_ctx(device, use_amp_bf16):
            z_m, _, _ = model(e1, t1, dur, v1)
        out.append(z_m.float().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)
