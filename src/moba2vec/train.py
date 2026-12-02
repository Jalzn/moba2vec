"""Stage 1 self-supervised training (MOBA2Vec + Flat ST-MAE) and batched embedding extraction."""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from moba2vec.baselines_neural import FlatSTMAE
from moba2vec.dataset import (
    B2PerturbationKind,
    IndexedWindowDataset,
    ModalityMode,
    ShardedMatchStore,
    SSLSegmentDataset,
)
from moba2vec.determinism import worker_init_fn
from moba2vec.losses import (
    sample_contiguous_block_mask,
    st_jepa_loss,
    tactical_infonce_loss,
    update_ema_parameters,
    vicreg_var_cov_loss,
)
from moba2vec.metrics import compute_alignment_uniformity, compute_rankme
from moba2vec.model import MOBA2VecStage1
from moba2vec.schema import DEFAULT_WINDOW_S


@dataclass(frozen=True)
class Stage1TrainConfig:
    """Hyperparameters for Stage 1 SSL training (MOBA2Vec or Flat ST-MAE)."""

    epochs: int = 20
    batch_matches: int = 16
    segments_per_match: int = 4
    window_s: int = DEFAULT_WINDOW_S
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    mask_ratio: float = 0.45
    suffix_prob: float = 0.30
    causal_prob: float = 0.0
    unmasked_contrastive: bool = False
    ema_momentum_start: float = 0.996
    ema_momentum_end: float = 0.9995
    lambda_jepa: float = 1.0
    lambda_nce: float = 0.5
    lambda_vc: float = 0.1
    lambda_recon: float = 0.0
    temperature: float = 0.07
    false_neg_gap_s: int = 60
    temporal_jitter_s: int = 3
    spatial_sigma: float = 0.015
    map_drop_p: float = 0.15
    event_drop_p: float = 0.15
    macro_dropout_p: float = 0.0
    enable_t_swap: bool = True
    permute_slots_train: bool = False
    modality: ModalityMode = "full"
    drop_networth: bool = False
    temporal_step_s: int = 1
    num_workers: int = 0
    use_amp_bf16: bool = True
    seed: int = 0


def save_checkpoint_safetensors(model: nn.Module, path: Path) -> Path:
    """Save model weights to an immutable .safetensors file (refuses to overwrite)."""
    resolved = path.expanduser().resolve()
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {
        k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
    }
    save_file(tensors, str(resolved))
    return resolved


def load_checkpoint_safetensors(model: nn.Module, path: Path, device: torch.device) -> None:
    """Load model weights strictly from a .safetensors checkpoint."""
    state = load_file(str(path.expanduser().resolve()), device=str(device))
    model.load_state_dict(state, strict=True)


def _cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_ratio: float = 0.05,
) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _ema_momentum(step: int, total_steps: int, m_start: float, m_end: float) -> float:
    if total_steps <= 1:
        return m_end
    progress = min(1.0, max(0.0, float(step) / float(total_steps - 1)))
    return m_start + (m_end - m_start) * progress


def _autocast_ctx(
    device: torch.device, use_amp_bf16: bool
) -> contextlib.AbstractContextManager[object]:
    if device.type == "cuda" and use_amp_bf16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _flatten_ssl_view(
    view: Mapping[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten (B_m, n_s, W, ...) -> (B_m * n_s, W, ...) on target device."""
    hero_x = view["hero_x"]
    bsz_m, n_s, win_s = hero_x.shape[0], hero_x.shape[1], hero_x.shape[2]
    n = bsz_m * n_s
    return (
        hero_x.reshape(n, win_s, hero_x.shape[3], hero_x.shape[4]).to(device, non_blocking=True),
        view["map_x"]
        .reshape(n, win_s, view["map_x"].shape[3], view["map_x"].shape[4])
        .to(device, non_blocking=True),
        view["map_mask"].reshape(n, win_s, view["map_mask"].shape[3]).to(device, non_blocking=True),
        view["edges_cl"]
        .reshape(n, win_s, 10, 10, view["edges_cl"].shape[5])
        .to(device, non_blocking=True),
        view["global_x"].reshape(n, win_s, view["global_x"].shape[3]).to(device, non_blocking=True),
    )


def _build_hero_id_tensor(
    store: ShardedMatchStore,
    match_ids_flat: Sequence[int],
    win_s: int,
    device: torch.device,
) -> torch.Tensor:
    rows = [store.match_info(mid)["hero_ids"][:10] for mid in match_ids_flat]
    t = torch.tensor(rows, dtype=torch.long, device=device)  # (N, 10)
    return t.unsqueeze(1).expand(-1, win_s, -1).contiguous()


@torch.no_grad()
def _eval_stage1_diagnostics(
    online: MOBA2VecStage1,
    target: MOBA2VecStage1,
    val_loader: DataLoader[dict[str, object]],
    store: ShardedMatchStore,
    cfg: Stage1TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    online.eval()
    target.eval()
    z1_chunks: list[torch.Tensor] = []
    z2_chunks: list[torch.Tensor] = []
    jepa_vals: list[float] = []

    for batch in val_loader:
        v1 = cast(Mapping[str, torch.Tensor], batch["view1"])
        v2 = cast(Mapping[str, torch.Tensor], batch["view2"])
        mids = cast(torch.Tensor, batch["match_id"]).reshape(-1).tolist()
        h1, m1, mk1, e1, g1 = _flatten_ssl_view(v1, device)
        h2, m2, mk2, e2, g2 = _flatten_ssl_view(v2, device)
        h_ids = (
            _build_hero_id_tensor(store, mids, h1.shape[1], device)
            if online.cfg.hero_aware
            else None
        )

        with _autocast_ctx(device, cfg.use_amp_bf16):
            mask = sample_contiguous_block_mask(
                h1.shape[0],
                h1.shape[1],
                mask_ratio=cfg.mask_ratio,
                suffix_prob=cfg.suffix_prob,
                device=device,
            )
            f1 = online.encode_frames(h1, m1, mk1, e1, g1, hero_ids=h_ids)
            if cfg.unmasked_contrastive:
                z1, _ = online.segment_encoder(f1, causal=False)
                _, seq_ctx = online.segment_encoder(f1, causal=False, visible_mask=~mask)
            else:
                z1, seq_ctx = online.segment_encoder(f1, causal=False, visible_mask=~mask)
            z2, _, _ = online(h2, m2, mk2, e2, g2, hero_ids=h_ids)
            _, _, seq_tgt = target(h1, m1, mk1, e1, g1, hero_ids=h_ids)
            pred_seq = online.jepa_predictor(seq_ctx, mask)
            jepa = st_jepa_loss(pred_seq, seq_tgt, mask)

        jepa_vals.append(float(jepa.item()))
        z1_chunks.append(z1.float().cpu())
        z2_chunks.append(z2.float().cpu())

    if not z1_chunks:
        return {
            "val_jepa_loss": float("nan"),
            "val_rankme": 0.0,
            "val_alignment": 0.0,
            "val_uniformity": 0.0,
        }

    z1_all = torch.cat(z1_chunks, dim=0)
    z2_all = torch.cat(z2_chunks, dim=0)
    align, unif = compute_alignment_uniformity(z1_all, z2_all)
    return {
        "val_jepa_loss": float(np.mean(jepa_vals)),
        "val_rankme": compute_rankme(z1_all),
        "val_alignment": align,
        "val_uniformity": unif,
    }


def train_moba2vec_stage1(
    model: MOBA2VecStage1,
    store: ShardedMatchStore,
    train_match_ids: Sequence[int],
    val_match_ids: Sequence[int],
    cfg: Stage1TrainConfig,
    *,
    device: torch.device,
    checkpoint_dir: Path | None = None,
) -> list[dict[str, float]]:
    """Train MOBA2Vec Stage 1 (Level 0 + Level 1) with ST-JEPA + Tactical InfoNCE + VICReg."""
    model.to(device)
    target = copy.deepcopy(model).to(device)
    for p in target.parameters():
        p.requires_grad_(False)
    target.eval()

    train_ds = SSLSegmentDataset(
        store,
        train_match_ids,
        window_s=cfg.window_s,
        segments_per_match=cfg.segments_per_match,
        temporal_jitter_s=cfg.temporal_jitter_s,
        spatial_sigma=cfg.spatial_sigma,
        map_drop_p=cfg.map_drop_p,
        event_drop_p=cfg.event_drop_p,
        macro_dropout_p=cfg.macro_dropout_p,
        enable_t_swap=cfg.enable_t_swap,
        modality=cfg.modality,
        drop_networth=cfg.drop_networth,
        temporal_step_s=cfg.temporal_step_s,
        seed=cfg.seed,
    )
    val_ds = SSLSegmentDataset(
        store,
        val_match_ids,
        window_s=cfg.window_s,
        segments_per_match=cfg.segments_per_match,
        temporal_jitter_s=cfg.temporal_jitter_s,
        spatial_sigma=cfg.spatial_sigma,
        map_drop_p=cfg.map_drop_p,
        event_drop_p=cfg.event_drop_p,
        enable_t_swap=False,
        modality=cfg.modality,
        drop_networth=cfg.drop_networth,
        temporal_step_s=cfg.temporal_step_s,
        seed=cfg.seed + 999,
    )

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader: DataLoader[dict[str, object]] = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_matches, max(1, len(train_ds))),
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        generator=gen,
        drop_last=False,
    )
    val_loader: DataLoader[dict[str, object]] = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_matches, max(1, len(val_ds))),
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    global_step = 0
    history: list[dict[str, float]] = []

    for epoch in range(cfg.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        ep_total: list[float] = []
        ep_jepa: list[float] = []
        ep_nce: list[float] = []
        ep_vc: list[float] = []
        ep_recon: list[float] = []

        for batch in train_loader:
            cur_lr = _cosine_lr(global_step, total_steps, warmup_steps, cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            v1 = cast(Mapping[str, torch.Tensor], batch["view1"])
            v2 = cast(Mapping[str, torch.Tensor], batch["view2"])
            mids_t = cast(torch.Tensor, batch["match_id"]).reshape(-1).to(device)
            starts_t = cast(torch.Tensor, batch["start_frame"]).reshape(-1).to(device)

            h1, m1, mk1, e1, g1 = _flatten_ssl_view(v1, device)
            h2, m2, mk2, e2, g2 = _flatten_ssl_view(v2, device)
            h_ids = (
                _build_hero_id_tensor(store, mids_t.cpu().tolist(), h1.shape[1], device)
                if model.cfg.hero_aware
                else None
            )

            optimizer.zero_grad(set_to_none=True)
            use_causal_v2 = bool(cfg.causal_prob > 0.0 and torch.rand(1).item() < cfg.causal_prob)
            with _autocast_ctx(device, cfg.use_amp_bf16):
                mask = sample_contiguous_block_mask(
                    h1.shape[0],
                    h1.shape[1],
                    mask_ratio=cfg.mask_ratio,
                    suffix_prob=cfg.suffix_prob,
                    device=device,
                )
                if cfg.unmasked_contrastive or cfg.causal_prob > 0.0:
                    f1 = model.encode_frames(h1, m1, mk1, e1, g1, hero_ids=h_ids)
                    z1, _ = model.segment_encoder(f1, causal=False)
                    q1 = model.proj_head(z1)
                    _, seq_ctx = model.segment_encoder(f1, causal=False, visible_mask=~mask)
                else:
                    z1, q1, seq_ctx = model(h1, m1, mk1, e1, g1, visible_mask=~mask, hero_ids=h_ids)
                z2, q2, _ = model(h2, m2, mk2, e2, g2, causal=use_causal_v2, hero_ids=h_ids)

                with torch.no_grad():
                    _, _, seq_tgt = target(h1, m1, mk1, e1, g1, hero_ids=h_ids)

                pred_seq = model.jepa_predictor(seq_ctx, mask)
                loss_jepa = st_jepa_loss(pred_seq, seq_tgt, mask)
                loss_nce = tactical_infonce_loss(
                    q1,
                    q2,
                    mids_t,
                    starts_t,
                    temperature=cfg.temperature,
                    false_neg_gap_s=cfg.false_neg_gap_s,
                )
                loss_vc = 0.5 * (vicreg_var_cov_loss(z1) + vicreg_var_cov_loss(z2))
                if cfg.lambda_recon > 0.0 and model.state_recon_head is not None:
                    recon_pred = model.state_recon_head(pred_seq).float()
                    recon_tgt = model.build_state_recon_target(h1, mk1, g1).float()
                    sq_err = (recon_pred - recon_tgt).pow(2).mean(dim=-1)
                    mask_f = mask.to(sq_err.dtype)
                    loss_recon = (sq_err * mask_f).sum() / mask_f.sum().clamp(min=1.0)
                else:
                    loss_recon = loss_jepa.new_zeros(())
                loss = (
                    cfg.lambda_jepa * loss_jepa
                    + cfg.lambda_nce * loss_nce
                    + cfg.lambda_vc * loss_vc
                    + cfg.lambda_recon * loss_recon
                )

            loss.backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            mom = _ema_momentum(
                global_step, total_steps, cfg.ema_momentum_start, cfg.ema_momentum_end
            )
            update_ema_parameters(model, target, momentum=mom)
            global_step += 1

            ep_total.append(float(loss.item()))
            ep_jepa.append(float(loss_jepa.item()))
            ep_nce.append(float(loss_nce.item()))
            ep_vc.append(float(loss_vc.item()))
            ep_recon.append(float(loss_recon.item()))

        val_diag = _eval_stage1_diagnostics(model, target, val_loader, store, cfg, device)
        row = {
            "epoch": float(epoch + 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(np.mean(ep_total)) if ep_total else float("nan"),
            "train_jepa": float(np.mean(ep_jepa)) if ep_jepa else float("nan"),
            "train_nce": float(np.mean(ep_nce)) if ep_nce else float("nan"),
            "train_vc": float(np.mean(ep_vc)) if ep_vc else float("nan"),
            "train_recon": float(np.mean(ep_recon)) if ep_recon else float("nan"),
            **val_diag,
        }
        history.append(row)
        print(
            f"[MOBA2Vec] epoch {epoch + 1:02d}/{cfg.epochs} | "
            f"loss={row['train_loss']:.4f} (jepa={row['train_jepa']:.4f}, "
            f"nce={row['train_nce']:.4f}, vc={row['train_vc']:.4f}, "
            f"recon={row['train_recon']:.4f}) | "
            f"val_rankme={row['val_rankme']:.1f} align={row['val_alignment']:.3f} "
            f"unif={row['val_uniformity']:.3f}",
            flush=True,
        )

    if checkpoint_dir is not None:
        save_checkpoint_safetensors(model, checkpoint_dir / "stage1_online.safetensors")
        save_checkpoint_safetensors(target, checkpoint_dir / "stage1_ema_target.safetensors")

    return history


def train_flat_stmae(
    model: FlatSTMAE,
    store: ShardedMatchStore,
    train_match_ids: Sequence[int],
    val_match_ids: Sequence[int],
    cfg: Stage1TrainConfig,
    *,
    device: torch.device,
    checkpoint_dir: Path | None = None,
) -> list[dict[str, float]]:
    """Train Stage 1A neural baseline (Flat Non-Hierarchical ST-MAE) with MSE loss."""
    model.to(device)
    train_ds = SSLSegmentDataset(
        store,
        train_match_ids,
        window_s=cfg.window_s,
        segments_per_match=cfg.segments_per_match,
        temporal_jitter_s=cfg.temporal_jitter_s,
        spatial_sigma=cfg.spatial_sigma,
        map_drop_p=cfg.map_drop_p,
        event_drop_p=cfg.event_drop_p,
        macro_dropout_p=cfg.macro_dropout_p,
        enable_t_swap=cfg.enable_t_swap,
        modality=cfg.modality,
        drop_networth=cfg.drop_networth,
        temporal_step_s=cfg.temporal_step_s,
        seed=cfg.seed,
    )
    val_ds = SSLSegmentDataset(
        store,
        val_match_ids,
        window_s=cfg.window_s,
        segments_per_match=cfg.segments_per_match,
        temporal_jitter_s=cfg.temporal_jitter_s,
        spatial_sigma=cfg.spatial_sigma,
        map_drop_p=cfg.map_drop_p,
        event_drop_p=cfg.event_drop_p,
        enable_t_swap=False,
        modality=cfg.modality,
        drop_networth=cfg.drop_networth,
        temporal_step_s=cfg.temporal_step_s,
        seed=cfg.seed + 999,
    )

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader: DataLoader[dict[str, object]] = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_matches, max(1, len(train_ds))),
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        generator=gen,
        drop_last=False,
    )
    val_loader: DataLoader[dict[str, object]] = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_matches, max(1, len(val_ds))),
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    global_step = 0
    history: list[dict[str, float]] = []

    for epoch in range(cfg.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        ep_loss: list[float] = []
        for batch in train_loader:
            cur_lr = _cosine_lr(global_step, total_steps, warmup_steps, cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            v1 = cast(Mapping[str, torch.Tensor], batch["view1"])
            h1, m1, mk1, e1, g1 = _flatten_ssl_view(v1, device)

            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device, cfg.use_amp_bf16):
                loss, _ = model(
                    h1,
                    m1,
                    mk1,
                    e1,
                    g1,
                    mask_ratio=cfg.mask_ratio,
                    suffix_prob=cfg.suffix_prob,
                    causal_prob=cfg.causal_prob,
                    permute_slots=cfg.permute_slots_train or model.cfg.permute_slots_train,
                )
            loss.backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            global_step += 1
            ep_loss.append(float(loss.item()))

        model.eval()
        val_losses: list[float] = []
        val_embs: list[torch.Tensor] = []
        val_embs2: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in val_loader:
                v1 = cast(Mapping[str, torch.Tensor], batch["view1"])
                v2 = cast(Mapping[str, torch.Tensor], batch["view2"])
                h1, m1, mk1, e1, g1 = _flatten_ssl_view(v1, device)
                h2, m2, mk2, e2, g2 = _flatten_ssl_view(v2, device)
                with _autocast_ctx(device, cfg.use_amp_bf16):
                    vloss, _ = model(
                        h1, m1, mk1, e1, g1, mask_ratio=cfg.mask_ratio, suffix_prob=cfg.suffix_prob
                    )
                    z1 = model.encode_window(h1, m1, mk1, e1, g1, causal=False)
                    z2 = model.encode_window(h2, m2, mk2, e2, g2, causal=False)
                val_losses.append(float(vloss.item()))
                val_embs.append(z1.float().cpu())
                val_embs2.append(z2.float().cpu())

        if val_embs:
            z1_all = torch.cat(val_embs, dim=0)
            z2_all = torch.cat(val_embs2, dim=0)
            val_rankme = compute_rankme(z1_all)
            val_align, val_unif = compute_alignment_uniformity(z1_all, z2_all)
        else:
            val_rankme, val_align, val_unif = 0.0, 0.0, 0.0
        row = {
            "epoch": float(epoch + 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_mse_loss": float(np.mean(ep_loss)) if ep_loss else float("nan"),
            "val_mse_loss": float(np.mean(val_losses)) if val_losses else float("nan"),
            "val_rankme": val_rankme,
            "val_alignment": val_align,
            "val_uniformity": val_unif,
        }
        history.append(row)
        print(
            f"[FlatSTMAE] epoch {epoch + 1:02d}/{cfg.epochs} | "
            f"train_mse={row['train_mse_loss']:.4f} val_mse={row['val_mse_loss']:.4f} | "
            f"val_rankme={row['val_rankme']:.1f} align={row['val_alignment']:.3f} "
            f"unif={row['val_uniformity']:.3f}",
            flush=True,
        )

    if checkpoint_dir is not None:
        save_checkpoint_safetensors(model, checkpoint_dir / "flat_stmae_final.safetensors")

    return history


@torch.no_grad()
def extract_window_embeddings(
    model: MOBA2VecStage1 | FlatSTMAE,
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    batch_size: int = 128,
    device: torch.device,
    causal: bool = False,
    modality: ModalityMode = "full",
    drop_networth: bool = False,
    event_tag_masked: bool = False,
    temporal_step_s: int = 1,
    perturbation_kind: B2PerturbationKind = "none",
    perturbation_severity: int = 1,
    perturbation_seed: int = 0,
    num_workers: int = 0,
    use_amp_bf16: bool = True,
) -> NDArray[np.float32]:
    """Extract float32 window embeddings (N, D) from MOBA2VecStage1 or FlatSTMAE."""
    if not items:
        dim = model.cfg.d_seg if isinstance(model, MOBA2VecStage1) else model.cfg.d_model
        return np.zeros((0, dim), dtype=np.float32)

    ds = IndexedWindowDataset(
        store,
        items,
        window_s=window_s,
        modality=modality,
        drop_networth=drop_networth,
        event_tag_masked=event_tag_masked,
        temporal_step_s=temporal_step_s,
        perturbation_kind=perturbation_kind,
        perturbation_severity=perturbation_severity,
        perturbation_seed=perturbation_seed,
    )
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model.eval()
    model.to(device)
    chunks: list[NDArray[np.float32]] = []
    for batch in loader:
        hx = batch["hero_x"].to(device, non_blocking=True)
        mx = batch["map_x"].to(device, non_blocking=True)
        mk = batch["map_mask"].to(device, non_blocking=True)
        ex = batch["edges_cl"].to(device, non_blocking=True)
        gx = batch["global_x"].to(device, non_blocking=True)

        with _autocast_ctx(device, use_amp_bf16):
            if isinstance(model, MOBA2VecStage1):
                h_ids = (
                    _build_hero_id_tensor(store, batch["match_id"].tolist(), hx.shape[1], device)
                    if model.cfg.hero_aware
                    else None
                )
                z, _, _ = model(hx, mx, mk, ex, gx, causal=causal, hero_ids=h_ids)
            else:
                z = model.encode_window(hx, mx, mk, ex, gx, causal=causal)
        chunks.append(z.float().cpu().numpy().astype(np.float32))

    return np.concatenate(chunks, axis=0)
