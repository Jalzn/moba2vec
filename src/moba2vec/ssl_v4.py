"""Stage 3 MOBA2Vec v4 SSL dataset, calibrated losses, trainer, extractor & Supervised E2E."""

from __future__ import annotations

import contextlib
import copy
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast, final, override

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from safetensors.torch import load_file
from sklearn.metrics import normalized_mutual_info_score
from torch.utils.data import DataLoader, Dataset

from moba2vec.archetypes import B4B_OBJECTIVE_NAMES, ArchetypeWindow
from moba2vec.baselines_tabular import b4b_objective_t_swap_indices
from moba2vec.dataset import IndexedWindowDataset, ShardedMatchStore, WindowArrays
from moba2vec.determinism import seed_everything, worker_init_fn
from moba2vec.losses import sample_contiguous_block_mask, st_jepa_loss, update_ema_parameters
from moba2vec.metrics import (
    binary_prob_metrics,
    cluster_bootstrap_ci,
    compute_alignment_uniformity,
    compute_rankme,
)
from moba2vec.model_v4 import (
    MOBA2VecV4,
    MOBA2VecV4Config,
    SupervisedE2EModelV4,
    build_v4_future_delta_target,
    build_v4_state_recon_target,
)
from moba2vec.probes import series_subsample_mask
from moba2vec.readouts import WhiteningTransform, compute_b4b_metrics_with_ci, l2_normalize_rows
from moba2vec.schema import (
    DEFAULT_STRIDE_S,
    DEFAULT_WINDOW_S,
    GLOBAL_INDEX,
    GLOBAL_MACRO_SHORTCUT_INDICES,
    GLOBAL_MACRO_SHORTCUT_INDICES_V2,
    HERO_INDEX,
    HERO_MACRO_SHORTCUT_INDICES,
    HERO_MACRO_SHORTCUT_INDICES_V2,
    PREHORN_SECONDS,
    SCHEMA_VERSION_V2,
    apply_event_tag_mask_window,
    apply_t_swap_window,
    infer_schema_version,
)
from moba2vec.train import save_checkpoint_safetensors

# Game-phase time channels kept intact during v4 mild macro dropout (preserves early_laning_dive)
_PHASE_KEEP_GLOBAL_INDICES: frozenset[int] = frozenset(
    GLOBAL_INDEX[name]
    for name in ("log_game_time", "time_sin_1", "time_cos_1", "time_sin_2", "time_cos_2")
)
_V4_MACRO_GLOBAL_V1: tuple[int, ...] = tuple(
    i for i in GLOBAL_MACRO_SHORTCUT_INDICES if i not in _PHASE_KEEP_GLOBAL_INDICES
)
_V4_MACRO_GLOBAL_V2: tuple[int, ...] = tuple(
    i for i in GLOBAL_MACRO_SHORTCUT_INDICES_V2 if i not in _PHASE_KEEP_GLOBAL_INDICES
)


@dataclass(frozen=True)
class V4TrainConfig:
    """Hyperparameters for Stage 3 MOBA2Vec v4 SSL pretraining."""

    epochs: int = 30
    batch_matches: int = 16
    segments_per_match: int = 16
    window_s: int = DEFAULT_WINDOW_S
    horizons_s: tuple[int, ...] = (10, 30, 60)
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    mask_ratio: float = 0.45
    suffix_prob: float = 0.40
    ema_momentum_start: float = 0.992
    ema_momentum_end: float = 0.999
    center_momentum: float = 0.9
    dino_tau_s: float = 0.10
    dino_tau_t: float = 0.04
    dino_tau_t_start: float = 0.07
    dino_tau_t_warmup_epochs: int = 4
    dino_entropy_weight: float = 0.2
    lambda_cw_jepa: float = 1.0
    lambda_ww_jepa: float = 0.5
    lambda_dino: float = 0.5
    lambda_koleo: float = 0.1
    lambda_recon: float = 0.5
    lambda_fut_delta: float = 0.5
    temporal_jitter_s: int = 5
    spatial_sigma: float = 0.015
    map_drop_p: float = 0.15
    event_drop_p: float = 0.15
    macro_dropout_p: float = 0.35
    enable_t_swap: bool = True
    grad_checkpointing: bool = True
    stat_sample_matches: int = 256
    stat_windows_per_match: int = 8
    num_workers: int = 0
    use_amp_bf16: bool = True
    seed: int = 0


def _autocast_ctx(
    device: torch.device, use_amp_bf16: bool
) -> contextlib.AbstractContextManager[object]:
    if device.type == "cuda" and use_amp_bf16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _to_tensor_dict(win: WindowArrays) -> dict[str, torch.Tensor]:
    return {
        "hero_x": torch.from_numpy(np.ascontiguousarray(win.hero_x, dtype=np.float32)),
        "map_x": torch.from_numpy(np.ascontiguousarray(win.map_x, dtype=np.float32)),
        "map_mask": torch.from_numpy(np.ascontiguousarray(win.map_mask, dtype=np.bool_)),
        "edges_cl": torch.from_numpy(np.ascontiguousarray(win.edges_cl, dtype=np.float32)),
        "global_x": torch.from_numpy(np.ascontiguousarray(win.global_x, dtype=np.float32)),
    }


def _swap_window(win: WindowArrays) -> WindowArrays:
    h, m, e, g = apply_t_swap_window(win.hero_x, win.map_x, win.edges_cl, win.global_x)
    return WindowArrays(
        hero_x=h.astype(np.float32, copy=False),
        map_x=m.astype(np.float32, copy=False),
        map_mask=win.map_mask.copy(),
        edges_cl=e.astype(np.float32, copy=False),
        global_x=g.astype(np.float32, copy=False),
    )


def augment_v4_view(
    win: WindowArrays,
    rng: np.random.Generator,
    *,
    spatial_sigma: float = 0.015,
    map_drop_p: float = 0.15,
    event_drop_p: float = 0.15,
    macro_dropout_p: float = 0.35,
    do_t_swap: bool = False,
) -> WindowArrays:
    """Apply v4 augmentations with phase-preserving mild macro dropout (keeps game time intact)."""
    hero = win.hero_x.copy()
    m_x = win.map_x.copy()
    m_mask = win.map_mask.copy()
    edges = win.edges_cl.copy()
    glob = win.global_x.copy()

    if do_t_swap:
        h_s, m_s, e_s, g_s = apply_t_swap_window(hero, m_x, edges, glob)
        hero = h_s.astype(np.float32, copy=False)
        m_x = m_s.astype(np.float32, copy=False)
        edges = e_s.astype(np.float32, copy=False)
        glob = g_s.astype(np.float32, copy=False)

    if spatial_sigma > 0.0:
        noise = rng.normal(0.0, spatial_sigma, size=(hero.shape[0], hero.shape[1], 2)).astype(
            np.float32
        )
        hero[:, :, HERO_INDEX["pos_x"]] = np.clip(
            hero[:, :, HERO_INDEX["pos_x"]] + noise[:, :, 0], -1.0, 1.0
        )
        hero[:, :, HERO_INDEX["pos_y"]] = np.clip(
            hero[:, :, HERO_INDEX["pos_y"]] + noise[:, :, 1], -1.0, 1.0
        )

    if map_drop_p > 0.0:
        drop_m = rng.random(m_mask.shape) < map_drop_p
        m_mask[drop_m] = False
        m_x[drop_m] = 0.0

    if event_drop_p > 0.0:
        ev_cols = [
            HERO_INDEX["cl_ability_casts_1s"],
            HERO_INDEX["cl_item_uses_1s"],
            HERO_INDEX["ping_nearby_1s"],
        ]
        drop_e = rng.random((hero.shape[0], hero.shape[1], len(ev_cols))) < event_drop_p
        sub = hero[:, :, ev_cols]
        sub[drop_e] = 0.0
        hero[:, :, ev_cols] = sub

    # Mild macro dropout keeping game-phase time channels intact for early_laning_dive
    if macro_dropout_p > 0.0 and float(rng.random()) < macro_dropout_p:
        is_v2 = (
            infer_schema_version(int(hero.shape[-1]), int(m_x.shape[-1]), int(glob.shape[-1]))
            == SCHEMA_VERSION_V2
        )
        macro_h = HERO_MACRO_SHORTCUT_INDICES_V2 if is_v2 else HERO_MACRO_SHORTCUT_INDICES
        macro_g = _V4_MACRO_GLOBAL_V2 if is_v2 else _V4_MACRO_GLOBAL_V1
        hero[:, :, list(macro_h)] = 0.0
        glob[:, list(macro_g)] = 0.0

    return WindowArrays(
        hero_x=hero,
        map_x=m_x,
        map_mask=m_mask,
        edges_cl=edges,
        global_x=glob,
    )


@final
class CrossWindowSSLDataset(Dataset[dict[str, object]]):
    """Epoch-deterministic SSL dataset with clean context, aug view & disjoint future windows."""

    def __init__(
        self,
        store: ShardedMatchStore,
        match_ids: Sequence[int],
        *,
        window_s: int = DEFAULT_WINDOW_S,
        segments_per_match: int = 16,
        horizons_s: tuple[int, ...] = (10, 30, 60),
        temporal_jitter_s: int = 5,
        spatial_sigma: float = 0.015,
        map_drop_p: float = 0.15,
        event_drop_p: float = 0.15,
        macro_dropout_p: float = 0.35,
        enable_t_swap: bool = True,
        seed: int = 0,
    ) -> None:
        self.store = store
        self.match_ids = [mid for mid in match_ids if store.has_match(mid)]
        self.window_s = window_s
        self.segments_per_match = segments_per_match
        self.horizons_s = horizons_s
        self.temporal_jitter_s = temporal_jitter_s
        self.spatial_sigma = spatial_sigma
        self.map_drop_p = map_drop_p
        self.event_drop_p = event_drop_p
        self.macro_dropout_p = macro_dropout_p
        self.enable_t_swap = enable_t_swap
        self.base_seed = int(seed)
        self.epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        """Set epoch counter for deterministic, non-repeating sampling across workers."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.match_ids)

    @override
    def __getitem__(self, idx: int) -> dict[str, object]:
        mid = self.match_ids[idx]
        meta = self.store.match_info(mid)
        n_frames = int(meta["num_frames"])
        w = self.window_s
        lo = min(PREHORN_SECONDS, max(0, n_frames - w))
        hi = max(lo + 1, n_frames - w + 1)

        # Deterministic worker- and epoch-seeded RNG (reproducible across runs & workers)
        rng = np.random.default_rng(self.base_seed + self.epoch * 1_000_003 + idx * 1_009)
        starts = np.linspace(lo, hi - 1, num=self.segments_per_match, dtype=np.int64)
        span = max(1, (hi - lo) // max(1, self.segments_per_match))
        offsets = rng.integers(0, span, size=self.segments_per_match)
        starts = np.clip(starts + offsets - span // 2, lo, hi - 1)

        clean_list: list[dict[str, torch.Tensor]] = []
        aug_list: list[dict[str, torch.Tensor]] = []
        fut_lists: list[list[dict[str, torch.Tensor]]] = [[] for _ in self.horizons_s]
        fut_valid = np.zeros((self.segments_per_match, len(self.horizons_s)), dtype=np.bool_)
        fut_starts = np.full((self.segments_per_match, len(self.horizons_s)), -1, dtype=np.int64)
        same_orient = np.ones((self.segments_per_match,), dtype=np.float32)

        for s_i, s_f in enumerate(starts.tolist()):
            do_swap = self.enable_t_swap and bool(rng.random() < 0.5)
            w_clean = self.store.read_window(mid, s_f, w)
            if do_swap:
                w_clean = _swap_window(w_clean)
            clean_list.append(_to_tensor_dict(w_clean))

            # Augmented view for DINO + KoLeo (jittered, mild phase-preserving macro dropout)
            jit = int(rng.integers(-self.temporal_jitter_s, self.temporal_jitter_s + 1))
            s_aug = max(0, min(hi - 1, s_f + jit))
            w_aug_raw = self.store.read_window(mid, s_aug, w)
            do_swap_aug = self.enable_t_swap and bool(rng.random() < 0.5)
            same_orient[s_i] = 1.0 if (do_swap == do_swap_aug) else -1.0
            w_aug = augment_v4_view(
                w_aug_raw,
                rng,
                spatial_sigma=self.spatial_sigma,
                map_drop_p=self.map_drop_p,
                event_drop_p=self.event_drop_p,
                macro_dropout_p=self.macro_dropout_p,
                do_t_swap=do_swap_aug,
            )
            aug_list.append(_to_tensor_dict(w_aug))

            # Strictly disjoint future target windows [s_f + W + Delta, s_f + W + Delta + W)
            t_end = s_f + w
            for h_i, delta in enumerate(self.horizons_s):
                f_start = t_end + delta
                if f_start + w <= n_frames:
                    fut_valid[s_i, h_i] = True
                    fut_starts[s_i, h_i] = f_start
                    w_fut = self.store.read_window(mid, f_start, w)
                    if do_swap:
                        w_fut = _swap_window(w_fut)
                else:
                    # Masked out by fut_valid=False; reuse w_clean as safe dummy shape
                    fut_valid[s_i, h_i] = False
                    w_fut = w_clean
                fut_lists[h_i].append(_to_tensor_dict(w_fut))

        keys = ("hero_x", "map_x", "map_mask", "edges_cl", "global_x")
        v_clean = {k: torch.stack([v[k] for v in clean_list], dim=0) for k in keys}
        v_aug = {k: torch.stack([v[k] for v in aug_list], dim=0) for k in keys}
        # Stack future views as (n_s, H, W, ...)
        v_fut: dict[str, torch.Tensor] = {}
        for k in keys:
            per_h = [
                torch.stack([v[k] for v in fut_lists[h_i]], dim=0)
                for h_i in range(len(self.horizons_s))
            ]
            v_fut[k] = torch.stack(per_h, dim=1)

        return {
            "match_id": torch.full((self.segments_per_match,), mid, dtype=torch.int64),
            "start_frame": torch.tensor(starts, dtype=torch.int64),
            "fut_starts": torch.from_numpy(fut_starts),
            "same_orientation": torch.from_numpy(same_orient),
            "v_clean": v_clean,
            "v_aug": v_aug,
            "v_fut": v_fut,
            "fut_valid": torch.from_numpy(fut_valid),
        }


# ---------------------------------------------------------------------------
# Calibrated Stage 3 SSL Losses
# ---------------------------------------------------------------------------
def multi_horizon_causal_jepa_loss(
    pred_sym: torch.Tensor,  # (B, H, Ds)
    pred_diff: torch.Tensor,  # (B, H, Dd)
    tgt_sym: torch.Tensor,  # (B, H, Ds)
    tgt_diff: torch.Tensor,  # (B, H, Dd)
    valid_mask: torch.Tensor,  # (B, H) bool
) -> torch.Tensor:
    """Cosine + Smooth-L1 loss over disjoint future windows with end-of-match validity masking."""
    valid_f = valid_mask.float()
    denom = valid_f.sum().clamp(min=1.0)

    ps = F.normalize(pred_sym.float(), dim=-1, eps=1e-6)
    ts = F.normalize(tgt_sym.detach().float(), dim=-1, eps=1e-6)
    l_sym = 1.0 - (ps * ts).sum(dim=-1)  # (B, H)

    pf = F.normalize(torch.cat([pred_sym, pred_diff], dim=-1).float(), dim=-1, eps=1e-6)
    tf = F.normalize(torch.cat([tgt_sym, tgt_diff], dim=-1).detach().float(), dim=-1, eps=1e-6)
    l_full = F.smooth_l1_loss(pf, tf, beta=0.5, reduction="none").sum(dim=-1)  # (B, H)

    return (((l_sym + l_full) * valid_f).sum()) / denom


def dino_prototype_loss(
    student_logits_1: torch.Tensor,  # (B, K)
    student_logits_2: torch.Tensor,  # (B, K)
    teacher_logits_1: torch.Tensor,  # (B, K)
    teacher_logits_2: torch.Tensor,  # (B, K)
    center: torch.Tensor,  # (1, K)
    *,
    tau_s: float = 0.10,
    tau_t: float = 0.04,
    entropy_weight: float = 0.2,
) -> tuple[torch.Tensor, float]:
    """Symmetric DINO cross-view prototype loss + MeMAX entropy regularizer."""
    c = center.detach().float()
    p_t1 = F.softmax((teacher_logits_1.detach().float() - c) / tau_t, dim=-1)
    p_t2 = F.softmax((teacher_logits_2.detach().float() - c) / tau_t, dim=-1)

    log_ps1 = F.log_softmax(student_logits_1.float() / tau_s, dim=-1)
    log_ps2 = F.log_softmax(student_logits_2.float() / tau_s, dim=-1)

    ce_12 = -(p_t1 * log_ps2).sum(dim=-1).mean()
    ce_21 = -(p_t2 * log_ps1).sum(dim=-1).mean()
    ce = 0.5 * (ce_12 + ce_21)

    avg_p = 0.5 * (
        F.softmax(student_logits_1.float() / tau_s, dim=-1).mean(dim=0)
        + F.softmax(student_logits_2.float() / tau_s, dim=-1).mean(dim=0)
    )
    proto_ent = -(avg_p * torch.log(avg_p.clamp(min=1e-8))).sum()
    max_ent = math.log(float(avg_p.shape[0]))
    me_max = max_ent - proto_ent  # >= 0; 0 iff uniform prototype usage
    return ce + entropy_weight * me_max, float(proto_ent.detach().item())


def signed_diff_alignment_loss(
    z_d1: torch.Tensor,
    z_d2: torch.Tensor,
    t_d1: torch.Tensor,
    t_d2: torch.Tensor,
    same_orientation: torch.Tensor,
) -> torch.Tensor:
    """Signed cross-view alignment on odd z_diff preserving exact Z_2 parity."""
    sign = same_orientation.float().unsqueeze(-1)  # (B, 1) in {-1.0, +1.0}
    u1 = F.normalize(z_d1.float(), dim=-1, eps=1e-6)
    u2 = F.normalize(z_d2.float(), dim=-1, eps=1e-6)
    vt1 = F.normalize(t_d1.detach().float(), dim=-1, eps=1e-6)
    vt2 = F.normalize(t_d2.detach().float(), dim=-1, eps=1e-6)
    l12 = (1.0 - (u1 * (sign * vt2)).sum(dim=-1)).mean()
    l21 = (1.0 - (u2 * (sign * vt1)).sum(dim=-1)).mean()
    return 0.5 * (l12 + l21)


def dino_teacher_temp(epoch: int, warmup_epochs: int, tau_start: float, tau_end: float) -> float:
    """Linear warmup for DINO teacher temperature (tau_start -> tau_end) preventing lock-in."""
    if warmup_epochs <= 1 or epoch >= warmup_epochs - 1:
        return tau_end
    progress = max(0.0, min(1.0, float(epoch) / float(warmup_epochs - 1)))
    return tau_start + (tau_end - tau_start) * progress


def koleo_uniformity_loss(z: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Exact nearest-neighbor KoLeo regularizer on the unit hypersphere (Oquab et al., 2023)."""
    bsz = z.shape[0]
    if bsz < 2:
        return z.sum() * 0.0
    u = F.normalize(z.float(), dim=-1, eps=eps)
    dots = torch.matmul(u, u.T)
    dist_sq = (2.0 - 2.0 * dots).clamp(min=0.0)
    eye = torch.eye(bsz, dtype=torch.bool, device=z.device)
    dist_sq = dist_sq.masked_fill(eye, 1e9)
    min_dist = torch.sqrt(dist_sq.min(dim=1).values + eps)
    return -torch.log(min_dist + eps).mean()


def zscored_recon_loss(
    pred: torch.Tensor,  # (B, W, D)
    target: torch.Tensor,  # (B, W, D)
    mask: torch.Tensor,  # (B, W) bool
    mean: torch.Tensor,  # (D,)
    std: torch.Tensor,  # (D,)
) -> torch.Tensor:
    """Huber / Smooth-L1 loss on per-channel train-z-scored state reconstruction targets."""
    tgt_z = ((target.float() - mean) / std.clamp(min=1e-3)).clamp(-10.0, 10.0)
    err = F.smooth_l1_loss(pred.float(), tgt_z, beta=1.0, reduction="none").mean(dim=-1)  # (B, W)
    mask_f = mask.float()
    return (err * mask_f).sum() / mask_f.sum().clamp(min=1.0)


def future_global_delta_loss(
    pred: torch.Tensor,  # (B, H, D)
    target: torch.Tensor,  # (B, H, D)
    valid_mask: torch.Tensor,  # (B, H) bool
    mean: torch.Tensor,  # (D,)
    std: torch.Tensor,  # (D,)
) -> torch.Tensor:
    """Smooth-L1 loss on z-scored self-supervised future global deltas over valid horizons."""
    tgt_z = ((target.float() - mean) / std.clamp(min=1e-3)).clamp(-10.0, 10.0)
    err = F.smooth_l1_loss(pred.float(), tgt_z, beta=1.0, reduction="none").mean(dim=-1)  # (B, H)
    valid_f = valid_mask.float()
    return (err * valid_f).sum() / valid_f.sum().clamp(min=1.0)


def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    """Separate 2D+ weights (weight_decay) from 1D norms/biases/embeddings/prototypes (0.0)."""
    no_decay_names = ("bias", "norm", "emb", "prototype", "seed", "quer", "mask_token")
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if param.ndim <= 1 or any(tok in lname for tok in no_decay_names):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups: list[dict[str, object]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def cosine_ema_momentum(step: int, total_steps: int, m_start: float, m_end: float) -> float:
    """Step-calibrated cosine EMA momentum schedule from m_start to m_end."""
    if total_steps <= 1:
        return m_end
    progress = min(1.0, max(0.0, float(step) / float(total_steps - 1)))
    return m_end - (m_end - m_start) * 0.5 * (1.0 + math.cos(math.pi * progress))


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


@dataclass(frozen=True)
class V4TargetStats:
    """Train-split per-channel z-scoring statistics for L_recon and L_fut_delta."""

    recon_mean: torch.Tensor
    recon_std: torch.Tensor
    fut_mean: torch.Tensor
    fut_std: torch.Tensor


@torch.no_grad()
def compute_train_target_stats(
    store: ShardedMatchStore,
    train_match_ids: Sequence[int],
    cfg: V4TrainConfig,
    device: torch.device,
) -> V4TargetStats:
    """Compute per-channel mean/std strictly on training matches (zero val leakage)."""
    avail = [mid for mid in train_match_ids if store.has_match(mid)]
    rng = np.random.default_rng(cfg.seed + 777)
    if len(avail) > cfg.stat_sample_matches:
        chosen_idx = sorted(
            rng.choice(len(avail), size=cfg.stat_sample_matches, replace=False).tolist()
        )
        sample_mids = [avail[i] for i in chosen_idx]
    else:
        sample_mids = avail

    recon_chunks: list[torch.Tensor] = []
    fut_chunks: list[torch.Tensor] = []
    w = cfg.window_s

    for mid in sample_mids:
        nf = int(store.match_info(mid)["num_frames"])
        lo = min(PREHORN_SECONDS, max(0, nf - w))
        hi = max(lo + 1, nf - w + 1)
        starts = np.linspace(lo, hi - 1, num=cfg.stat_windows_per_match, dtype=np.int64)
        for sf in starts.tolist():
            wc_orig = store.read_window(mid, sf, w)
            # Symmetrize over [orig, T_swap] so train-split stats have zero Radiant/Dire side bias
            for do_sw in (False, True):
                wc = _swap_window(wc_orig) if do_sw else wc_orig
                hx = torch.from_numpy(wc.hero_x).unsqueeze(0)
                mx = torch.from_numpy(wc.map_x).unsqueeze(0)
                mk = torch.from_numpy(wc.map_mask).unsqueeze(0)
                gx = torch.from_numpy(wc.global_x).unsqueeze(0)
                rt_raw = build_v4_state_recon_target(hx, mx, mk, gx)
                recon_chunks.append(rt_raw.reshape(-1, rt_raw.shape[-1]))

                t_end = sf + w
                f_hx_l: list[torch.Tensor] = []
                f_gx_l: list[torch.Tensor] = []
                valid_h: list[bool] = []
                for delta in cfg.horizons_s:
                    fs = t_end + delta
                    if fs + w <= nf:
                        wf = store.read_window(mid, fs, w)
                        if do_sw:
                            wf = _swap_window(wf)
                        f_hx_l.append(torch.from_numpy(wf.hero_x))
                        f_gx_l.append(torch.from_numpy(wf.global_x))
                        valid_h.append(True)
                    else:
                        f_hx_l.append(torch.from_numpy(wc.hero_x))
                        f_gx_l.append(torch.from_numpy(wc.global_x))
                        valid_h.append(False)
                if any(valid_h):
                    fhx = torch.stack(f_hx_l, dim=0).unsqueeze(0)
                    fgx = torch.stack(f_gx_l, dim=0).unsqueeze(0)
                    ft = build_v4_future_delta_target(gx[:, -1, :], fhx, fgx)[0]  # (H, D)
                    vm = torch.tensor(valid_h, dtype=torch.bool)
                    fut_chunks.append(ft[vm])

    recon_all = torch.cat(recon_chunks, dim=0).float()
    r_mean = recon_all.mean(dim=0).to(device)
    r_std = recon_all.std(dim=0, unbiased=False).clamp(min=1e-2).to(device)

    if fut_chunks:
        fut_all = torch.cat(fut_chunks, dim=0).float()
        f_mean = fut_all.mean(dim=0).to(device)
        f_std = fut_all.std(dim=0, unbiased=False).clamp(min=1e-2).to(device)
    else:
        f_dim = store.global_dim + 4
        f_mean = torch.zeros(f_dim, device=device)
        f_std = torch.ones(f_dim, device=device)

    return V4TargetStats(recon_mean=r_mean, recon_std=r_std, fut_mean=f_mean, fut_std=f_std)


def _flatten_v4_view(
    view: Mapping[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hx = view["hero_x"]
    bsz_m, n_s, win_s = hx.shape[0], hx.shape[1], hx.shape[2]
    n = bsz_m * n_s
    return (
        hx.reshape(n, win_s, hx.shape[3], hx.shape[4]).to(device, non_blocking=True),
        view["map_x"]
        .reshape(n, win_s, view["map_x"].shape[3], view["map_x"].shape[4])
        .to(device, non_blocking=True),
        view["map_mask"].reshape(n, win_s, view["map_mask"].shape[3]).to(device, non_blocking=True),
        view["edges_cl"]
        .reshape(n, win_s, 10, 10, view["edges_cl"].shape[5])
        .to(device, non_blocking=True),
        view["global_x"].reshape(n, win_s, view["global_x"].shape[3]).to(device, non_blocking=True),
    )


def _flatten_v4_future(
    view: Mapping[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten (B_m, n_s, H, W, ...) -> (B_m * n_s, H, W, ...) on device."""
    hx = view["hero_x"]
    bsz_m, n_s, n_h, win_s = hx.shape[0], hx.shape[1], hx.shape[2], hx.shape[3]
    n = bsz_m * n_s
    return (
        hx.reshape(n, n_h, win_s, hx.shape[4], hx.shape[5]).to(device, non_blocking=True),
        view["map_x"]
        .reshape(n, n_h, win_s, view["map_x"].shape[4], view["map_x"].shape[5])
        .to(device, non_blocking=True),
        view["map_mask"]
        .reshape(n, n_h, win_s, view["map_mask"].shape[4])
        .to(device, non_blocking=True),
        view["edges_cl"]
        .reshape(n, n_h, win_s, 10, 10, view["edges_cl"].shape[6])
        .to(device, non_blocking=True),
        view["global_x"]
        .reshape(n, n_h, win_s, view["global_x"].shape[4])
        .to(device, non_blocking=True),
    )


@torch.no_grad()
def _encode_valid_future_targets_chunked(
    target: MOBA2VecV4,
    fh: torch.Tensor,
    fm: torch.Tensor,
    fmk: torch.Tensor,
    fe: torch.Tensor,
    fg: torch.Tensor,
    fut_valid: torch.Tensor,
    *,
    chunk_size: int,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter future windows by fut_valid and run EMA target in bounded chunks to cap VRAM."""
    bsz, n_h, win_s = fh.shape[0], fh.shape[1], fh.shape[2]
    total = bsz * n_h
    tgt_s = torch.zeros((total, target.cfg.d_seg_sym), device=fh.device, dtype=out_dtype)
    tgt_d = torch.zeros((total, target.cfg.d_seg_diff), device=fh.device, dtype=out_dtype)

    valid_idx = fut_valid.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return tgt_s.reshape(bsz, n_h, -1), tgt_d.reshape(bsz, n_h, -1)

    fh_flat = fh.reshape(total, win_s, 10, fh.shape[-1])
    fm_flat = fm.reshape(total, win_s, fm.shape[3], fm.shape[-1])
    fmk_flat = fmk.reshape(total, win_s, fmk.shape[-1])
    fe_flat = fe.reshape(total, win_s, 10, 10, fe.shape[-1])
    fg_flat = fg.reshape(total, win_s, fg.shape[-1])

    step = max(1, int(chunk_size))
    for c0 in range(0, int(valid_idx.numel()), step):
        c_idx = valid_idx[c0 : c0 + step]
        ft_out = target(
            fh_flat.index_select(0, c_idx),
            fm_flat.index_select(0, c_idx),
            fmk_flat.index_select(0, c_idx),
            fe_flat.index_select(0, c_idx),
            fg_flat.index_select(0, c_idx),
            causal=False,
        )
        tgt_s.index_copy_(0, c_idx, ft_out["z_sym"].to(dtype=out_dtype))
        tgt_d.index_copy_(0, c_idx, ft_out["z_diff"].to(dtype=out_dtype))

    return tgt_s.reshape(bsz, n_h, -1), tgt_d.reshape(bsz, n_h, -1)


@torch.no_grad()
def _eval_v4_diagnostics(
    online: MOBA2VecV4,
    target: MOBA2VecV4,
    val_loader: DataLoader[dict[str, object]],
    cfg: V4TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    online.eval()
    target.eval()
    z1_full_l: list[torch.Tensor] = []
    z1_sym_l: list[torch.Tensor] = []
    z2_sym_l: list[torch.Tensor] = []
    cw_vals: list[float] = []
    ent_vals: list[float] = []
    n_h = len(cfg.horizons_s)
    h_idx_base = torch.arange(n_h, device=device, dtype=torch.long)

    for batch in val_loader:
        v_clean = cast(Mapping[str, torch.Tensor], batch["v_clean"])
        v_aug = cast(Mapping[str, torch.Tensor], batch["v_aug"])
        v_fut = cast(Mapping[str, torch.Tensor], batch["v_fut"])
        fut_valid = cast(torch.Tensor, batch["fut_valid"]).reshape(-1, n_h).to(device)

        h1, m1, mk1, e1, g1 = _flatten_v4_view(v_clean, device)
        h2, m2, mk2, e2, g2 = _flatten_v4_view(v_aug, device)
        fh, fm, fmk, fe, fg = _flatten_v4_future(v_fut, device)
        bsz = h1.shape[0]

        with _autocast_ctx(device, cfg.use_amp_bf16):
            f_s1, f_d1, _, _ = online.encode_frames(h1, m1, mk1, e1, g1)
            z_s1, z_d1, _, _ = online.segment_encoder(f_s1, f_d1, causal=False)
            z_s_ctx, z_d_ctx, _, _ = online.segment_encoder(f_s1, f_d1, causal=True)
            z_ctx = torch.cat([z_s_ctx, z_d_ctx], dim=-1)

            out2 = online(h2, m2, mk2, e2, g2, causal=False)
            z_s2 = out2["z_sym"]

            # Disjoint valid future targets via EMA target encoder in bounded chunks
            tgt_s, tgt_d = _encode_valid_future_targets_chunked(
                target, fh, fm, fmk, fe, fg, fut_valid, chunk_size=bsz, out_dtype=z_s1.dtype
            )

            z_ctx_h = z_ctx.unsqueeze(1).expand(bsz, n_h, -1)
            h_idx = h_idx_base.unsqueeze(0).expand(bsz, n_h)
            pred_s, pred_d = online.cw_jepa_predictor(z_ctx_h, h_idx)
            cw_loss = multi_horizon_causal_jepa_loss(pred_s, pred_d, tgt_s, tgt_d, fut_valid)

            st_logits = online.dino_head(z_s1)
            avg_p = F.softmax(st_logits.float() / cfg.dino_tau_s, dim=-1).mean(dim=0)
            p_ent = float((-(avg_p * torch.log(avg_p.clamp(min=1e-8))).sum()).item())

        cw_vals.append(float(cw_loss.item()))
        ent_vals.append(p_ent)
        z1_full_l.append(torch.cat([z_s1, z_d1], dim=-1).float().cpu())
        z1_sym_l.append(z_s1.float().cpu())
        z2_sym_l.append(z_s2.float().cpu())

    if not z1_full_l:
        return {
            "val_cw_jepa_loss": float("nan"),
            "val_rankme": 0.0,
            "val_rankme_sym": 0.0,
            "val_alignment": 0.0,
            "val_uniformity": 0.0,
            "proto_entropy": 0.0,
        }

    z1_full = torch.cat(z1_full_l, dim=0)
    z1_sym = torch.cat(z1_sym_l, dim=0)
    z2_sym = torch.cat(z2_sym_l, dim=0)
    align, unif = compute_alignment_uniformity(z1_sym, z2_sym)
    return {
        "val_cw_jepa_loss": float(np.mean(cw_vals)),
        "val_rankme": compute_rankme(z1_full),
        "val_rankme_sym": compute_rankme(z1_sym),
        "val_alignment": align,
        "val_uniformity": unif,
        "proto_entropy": float(np.mean(ent_vals)),
    }


def train_moba2vec_v4(
    model: MOBA2VecV4,
    store: ShardedMatchStore,
    train_match_ids: Sequence[int],
    val_match_ids: Sequence[int],
    cfg: V4TrainConfig,
    *,
    device: torch.device,
    checkpoint_dir: Path | None = None,
) -> list[dict[str, float]]:
    """Train Stage 3 MOBA2Vec v4 with Cross-Window Causal JEPA + DINO + KoLeo + Order-Stat Recon."""
    model.to(device)
    model.set_grad_checkpointing(cfg.grad_checkpointing)
    target = copy.deepcopy(model).to(device)
    target.set_grad_checkpointing(False)
    for p in target.parameters():
        p.requires_grad_(False)
    target.eval()

    stats = compute_train_target_stats(store, train_match_ids, cfg, device)

    train_ds = CrossWindowSSLDataset(
        store,
        train_match_ids,
        window_s=cfg.window_s,
        segments_per_match=cfg.segments_per_match,
        horizons_s=cfg.horizons_s,
        temporal_jitter_s=cfg.temporal_jitter_s,
        spatial_sigma=cfg.spatial_sigma,
        map_drop_p=cfg.map_drop_p,
        event_drop_p=cfg.event_drop_p,
        macro_dropout_p=cfg.macro_dropout_p,
        enable_t_swap=cfg.enable_t_swap,
        seed=cfg.seed,
    )
    val_ds = CrossWindowSSLDataset(
        store,
        val_match_ids,
        window_s=cfg.window_s,
        segments_per_match=min(cfg.segments_per_match, 8),
        horizons_s=cfg.horizons_s,
        temporal_jitter_s=cfg.temporal_jitter_s,
        spatial_sigma=cfg.spatial_sigma,
        map_drop_p=cfg.map_drop_p,
        event_drop_p=cfg.event_drop_p,
        macro_dropout_p=cfg.macro_dropout_p,
        enable_t_swap=False,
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

    param_groups = build_adamw_param_groups(model, cfg.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr, betas=(0.9, 0.95))

    steps_per_epoch = max(1, len(train_loader))
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    n_h = len(cfg.horizons_s)
    h_idx_base = torch.arange(n_h, device=device, dtype=torch.long)

    global_step = 0
    history: list[dict[str, float]] = []

    for epoch in range(cfg.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        cur_tau_t = dino_teacher_temp(
            epoch, cfg.dino_tau_t_warmup_epochs, cfg.dino_tau_t_start, cfg.dino_tau_t
        )
        ep_loss: list[float] = []
        ep_cw: list[float] = []
        ep_ww: list[float] = []
        ep_dino: list[float] = []
        ep_diff_align: list[float] = []
        ep_koleo: list[float] = []
        ep_recon: list[float] = []
        ep_fdelta: list[float] = []
        ep_pent: list[float] = []

        for batch in train_loader:
            cur_lr = _cosine_lr(global_step, total_steps, warmup_steps, cfg.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            v_clean = cast(Mapping[str, torch.Tensor], batch["v_clean"])
            v_aug = cast(Mapping[str, torch.Tensor], batch["v_aug"])
            v_fut = cast(Mapping[str, torch.Tensor], batch["v_fut"])
            fut_valid = cast(torch.Tensor, batch["fut_valid"]).reshape(-1, n_h).to(device)
            same_orient = (
                cast(torch.Tensor, batch["same_orientation"])
                .reshape(-1)
                .to(device, non_blocking=True)
            )

            h1, m1, mk1, e1, g1 = _flatten_v4_view(v_clean, device)
            h2, m2, mk2, e2, g2 = _flatten_v4_view(v_aug, device)
            fh, fm, fmk, fe, fg = _flatten_v4_future(v_fut, device)
            bsz, win_s = h1.shape[0], h1.shape[1]

            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device, cfg.use_amp_bf16):
                mask = sample_contiguous_block_mask(
                    bsz,
                    win_s,
                    mask_ratio=cfg.mask_ratio,
                    suffix_prob=cfg.suffix_prob,
                    device=device,
                )

                # 1. Run ALL stop-grad EMA teacher passes BEFORE building the online autograd graph
                # (keeps peak VRAM far below 80 GB by avoiding overlapping teacher & student graphs)
                with torch.no_grad():
                    t_out1 = target(h1, m1, mk1, e1, g1, causal=False)
                    t_out2 = target(h2, m2, mk2, e2, g2, causal=False)
                    t_dino1 = target.dino_head(t_out1["z_sym"])
                    t_dino2 = target.dino_head(t_out2["z_sym"])
                    t_seq1 = t_out1["seq_full"]
                    t_diff1 = t_out1["z_diff"]
                    t_diff2 = t_out2["z_diff"]
                    tgt_fut_s, tgt_fut_d = _encode_valid_future_targets_chunked(
                        target,
                        fh,
                        fm,
                        fmk,
                        fe,
                        fg,
                        fut_valid,
                        chunk_size=bsz,
                        out_dtype=t_out1["z_sym"].dtype,
                    )

                # 2. Clean context frames (encoded once, reused across bidir/causal/masked)
                f_s1, f_d1, _, _ = model.encode_frames(h1, m1, mk1, e1, g1)
                z_s1, z_d1, _, _ = model.segment_encoder(f_s1, f_d1, causal=False)
                z_full1 = torch.cat([z_s1, z_d1], dim=-1)

                z_s_ctx, z_d_ctx, _, _ = model.segment_encoder(f_s1, f_d1, causal=True)
                z_ctx = torch.cat([z_s_ctx, z_d_ctx], dim=-1)

                # Within-window masked context (masked frames zeroed BEFORE Conv1d -> 0.0 leak)
                _, _, u_s_ctx, u_d_ctx = model.segment_encoder(
                    f_s1, f_d1, causal=False, visible_mask=~mask
                )
                seq_ctx = torch.cat([u_s_ctx, u_d_ctx], dim=-1)

                # 3. Augmented view (bidirectional) for DINO + signed z_diff align + KoLeo
                out2 = model(h2, m2, mk2, e2, g2, causal=False)
                z_s2 = out2["z_sym"]
                z_d2 = out2["z_diff"]
                z_full2 = out2["z_full"]

                # 4. Cross-Window Multi-Horizon Causal JEPA Loss
                z_ctx_h = z_ctx.unsqueeze(1).expand(bsz, n_h, -1)
                h_idx = h_idx_base.unsqueeze(0).expand(bsz, n_h)
                pred_fut_s, pred_fut_d = model.cw_jepa_predictor(z_ctx_h, h_idx)
                loss_cw = multi_horizon_causal_jepa_loss(
                    pred_fut_s, pred_fut_d, tgt_fut_s, tgt_fut_d, fut_valid
                )

                # 5. Within-Window Masked ST-JEPA + Z-Scored Order-Stat Reconstruction
                pred_seq = model.ww_jepa_predictor(seq_ctx, mask)
                loss_ww = st_jepa_loss(pred_seq, t_seq1, mask)

                recon_pred = model.state_recon_head(pred_seq)
                recon_tgt = build_v4_state_recon_target(h1, m1, mk1, g1)
                loss_recon = zscored_recon_loss(
                    recon_pred, recon_tgt, mask, stats.recon_mean, stats.recon_std
                )

                # 6. Self-Supervised Future Global Delta Loss (100% raw future frames)
                fdelta_pred = model.future_delta_head(z_ctx_h, h_idx)
                fdelta_tgt = build_v4_future_delta_target(g1[:, -1, :], fh, fg)
                loss_fdelta = future_global_delta_loss(
                    fdelta_pred, fdelta_tgt, fut_valid, stats.fut_mean, stats.fut_std
                )

                # 7. DINO Side-Invariant Prototype Loss + Signed z_diff Alignment + KoLeo
                s_dino1 = model.dino_head(z_s1)
                s_dino2 = model.dino_head(z_s2)
                loss_dino, p_ent = dino_prototype_loss(
                    s_dino1,
                    s_dino2,
                    t_dino1,
                    t_dino2,
                    target.dino_head.get_buffer("center"),
                    tau_s=cfg.dino_tau_s,
                    tau_t=cur_tau_t,
                    entropy_weight=cfg.dino_entropy_weight,
                )
                loss_diff_align = signed_diff_alignment_loss(
                    z_d1, z_d2, t_diff1, t_diff2, same_orient
                )
                loss_koleo = 0.5 * (
                    koleo_uniformity_loss(z_s1) + koleo_uniformity_loss(z_s2)
                ) + 0.5 * (koleo_uniformity_loss(z_full1) + koleo_uniformity_loss(z_full2))

                loss = (
                    cfg.lambda_cw_jepa * loss_cw
                    + cfg.lambda_ww_jepa * loss_ww
                    + cfg.lambda_dino * (loss_dino + 0.25 * loss_diff_align)
                    + cfg.lambda_koleo * loss_koleo
                    + cfg.lambda_recon * loss_recon
                    + cfg.lambda_fut_delta * loss_fdelta
                )

            loss.backward()
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            mom = cosine_ema_momentum(
                global_step, total_steps, cfg.ema_momentum_start, cfg.ema_momentum_end
            )
            update_ema_parameters(model, target, momentum=mom)
            target.dino_head.update_center(
                torch.cat([t_dino1, t_dino2], dim=0), momentum=cfg.center_momentum
            )
            global_step += 1

            ep_loss.append(float(loss.item()))
            ep_cw.append(float(loss_cw.item()))
            ep_ww.append(float(loss_ww.item()))
            ep_dino.append(float(loss_dino.item()))
            ep_diff_align.append(float(loss_diff_align.item()))
            ep_koleo.append(float(loss_koleo.item()))
            ep_recon.append(float(loss_recon.item()))
            ep_fdelta.append(float(loss_fdelta.item()))
            ep_pent.append(p_ent)

        val_diag = _eval_v4_diagnostics(model, target, val_loader, cfg, device)
        row = {
            "epoch": float(epoch + 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "dino_tau_t": float(cur_tau_t),
            "train_loss": float(np.mean(ep_loss)) if ep_loss else float("nan"),
            "train_cw_jepa": float(np.mean(ep_cw)) if ep_cw else float("nan"),
            "train_ww_jepa": float(np.mean(ep_ww)) if ep_ww else float("nan"),
            "train_dino": float(np.mean(ep_dino)) if ep_dino else float("nan"),
            "train_diff_align": float(np.mean(ep_diff_align)) if ep_diff_align else float("nan"),
            "train_koleo": float(np.mean(ep_koleo)) if ep_koleo else float("nan"),
            "train_recon": float(np.mean(ep_recon)) if ep_recon else float("nan"),
            "train_fut_delta": float(np.mean(ep_fdelta)) if ep_fdelta else float("nan"),
            "train_proto_entropy": float(np.mean(ep_pent)) if ep_pent else float("nan"),
            **val_diag,
        }
        history.append(row)
        print(
            f"[MOBA2Vec-v4] ep {epoch + 1:02d}/{cfg.epochs} | "
            f"loss={row['train_loss']:.4f} (cw={row['train_cw_jepa']:.3f}, "
            f"ww={row['train_ww_jepa']:.3f}, dino={row['train_dino']:.3f}, "
            f"koleo={row['train_koleo']:.3f}, rec={row['train_recon']:.3f}, "
            f"fd={row['train_fut_delta']:.3f}) | "
            f"val_rankme={row['val_rankme']:.1f} (sym={row['val_rankme_sym']:.1f}) "
            f"align={row['val_alignment']:.3f} unif={row['val_uniformity']:.3f} "
            f"pent={row['proto_entropy']:.2f}",
            flush=True,
        )

    if checkpoint_dir is not None:
        save_checkpoint_safetensors(model, checkpoint_dir / "stage1_online.safetensors")
        save_checkpoint_safetensors(target, checkpoint_dir / "stage1_ema_target.safetensors")

    return history


# ---------------------------------------------------------------------------
# Single-Pass Frozen Feature Extraction for MOBA2VecV4 (B1, B3, B4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V4WindowFeatures:
    """Rich multi-scale frozen features extracted from MOBA2VecV4 in a single forward pass."""

    z_sym: NDArray[np.float32]  # (N, d_seg_sym) natively T_180-invariant!
    z_diff: NDArray[np.float32]  # (N, d_seg_diff) natively T_180-antisymmetric!
    z_full: NDArray[np.float32]  # (N, d_seg)
    seq_sym_mean: NDArray[np.float32]  # (N, d_seg_sym)
    seq_sym_max: NDArray[np.float32]  # (N, d_seg_sym)
    seq_sym_delta: NDArray[np.float32]  # (N, d_seg_sym)
    seq_full_mean: NDArray[np.float32]  # (N, d_seg)
    seq_full_max: NDArray[np.float32]  # (N, d_seg)
    seq_full_delta: NDArray[np.float32]  # (N, d_seg)
    f_sym_mean: NDArray[np.float32]  # (N, d_frame)
    f_sym_last: NDArray[np.float32]  # (N, d_frame)
    f_diff_last: NDArray[np.float32]  # (N, d_frame)
    r_own_mean: NDArray[np.float32]  # (N, d_frame) pure Radiant own-team state
    r_dir_mean: NDArray[np.float32]  # (N, d_frame) pure Dire own-team state
    seq_u: NDArray[np.float16] | None = None  # (N, W, d_seg)
    frame_f: NDArray[np.float16] | None = None  # (N, W, 2 * d_frame)


@final
class _V4EvalWindowDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        store: ShardedMatchStore,
        items: Sequence[tuple[int, int]],
        *,
        window_s: int = DEFAULT_WINDOW_S,
        mask_event_tags: bool = False,
    ) -> None:
        self.store = store
        self.items = list(items)
        self.window_s = window_s
        self.mask_event_tags = mask_event_tags

    def __len__(self) -> int:
        return len(self.items)

    @override
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        mid, start_f = self.items[idx]
        win = self.store.read_window(mid, start_f, self.window_s)
        hero = win.hero_x
        m_x = win.map_x
        m_mask = win.map_mask
        edges = win.edges_cl
        glob = win.global_x
        if self.mask_event_tags:
            h_m, m_m, mk_m, e_m, g_m = apply_event_tag_mask_window(hero, m_x, m_mask, edges, glob)
            hero = h_m.astype(np.float32, copy=False)
            m_x = m_m.astype(np.float32, copy=False)
            m_mask = mk_m
            edges = e_m.astype(np.float32, copy=False)
            glob = g_m.astype(np.float32, copy=False)
        return {
            "hero_x": torch.from_numpy(np.ascontiguousarray(hero, dtype=np.float32)),
            "map_x": torch.from_numpy(np.ascontiguousarray(m_x, dtype=np.float32)),
            "map_mask": torch.from_numpy(np.ascontiguousarray(m_mask, dtype=np.bool_)),
            "edges_cl": torch.from_numpy(np.ascontiguousarray(edges, dtype=np.float32)),
            "global_x": torch.from_numpy(np.ascontiguousarray(glob, dtype=np.float32)),
        }


def extract_v4_window_features(
    model: MOBA2VecV4,
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    batch_size: int = 128,
    device: torch.device,
    causal: bool = False,
    mask_event_tags: bool = False,
    return_sequences: bool = False,
    team_only: bool = False,
    num_workers: int = 0,
    use_amp_bf16: bool = True,
) -> V4WindowFeatures:
    """Extract rich equivariant features from frozen MOBA2VecV4 in a single forward pass."""
    n_items = len(items)
    d_s = model.cfg.d_seg_sym
    d_d = model.cfg.d_seg_diff
    d_seg = model.cfg.d_seg
    d_f = model.cfg.d_frame

    def _empty(cols: int) -> NDArray[np.float32]:
        return np.zeros((0, cols), dtype=np.float32)

    if n_items == 0:
        return V4WindowFeatures(
            z_sym=_empty(d_s),
            z_diff=_empty(d_d),
            z_full=_empty(d_seg),
            seq_sym_mean=_empty(d_s),
            seq_sym_max=_empty(d_s),
            seq_sym_delta=_empty(d_s),
            seq_full_mean=_empty(d_seg),
            seq_full_max=_empty(d_seg),
            seq_full_delta=_empty(d_seg),
            f_sym_mean=_empty(d_f),
            f_sym_last=_empty(d_f),
            f_diff_last=_empty(d_f),
            r_own_mean=_empty(d_f),
            r_dir_mean=_empty(d_f),
            seq_u=np.zeros((0, window_s, d_seg), dtype=np.float16) if return_sequences else None,
            frame_f=(
                np.zeros((0, window_s, 2 * d_f), dtype=np.float16) if return_sequences else None
            ),
        )

    ds = _V4EvalWindowDataset(store, items, window_s=window_s, mask_event_tags=mask_event_tags)
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    alloc = not team_only
    z_sym_a = np.empty((n_items, d_s), dtype=np.float32) if alloc else _empty(d_s)
    z_diff_a = np.empty((n_items, d_d), dtype=np.float32) if alloc else _empty(d_d)
    z_full_a = np.empty((n_items, d_seg), dtype=np.float32) if alloc else _empty(d_seg)
    s_sym_mean_a = np.empty((n_items, d_s), dtype=np.float32) if alloc else _empty(d_s)
    s_sym_max_a = np.empty((n_items, d_s), dtype=np.float32) if alloc else _empty(d_s)
    s_sym_delta_a = np.empty((n_items, d_s), dtype=np.float32) if alloc else _empty(d_s)
    s_full_mean_a = np.empty((n_items, d_seg), dtype=np.float32) if alloc else _empty(d_seg)
    s_full_max_a = np.empty((n_items, d_seg), dtype=np.float32) if alloc else _empty(d_seg)
    s_full_delta_a = np.empty((n_items, d_seg), dtype=np.float32) if alloc else _empty(d_seg)
    f_sym_mean_a = np.empty((n_items, d_f), dtype=np.float32) if alloc else _empty(d_f)
    f_sym_last_a = np.empty((n_items, d_f), dtype=np.float32) if alloc else _empty(d_f)
    f_diff_last_a = np.empty((n_items, d_f), dtype=np.float32) if alloc else _empty(d_f)
    r_own_mean_a = np.empty((n_items, d_f), dtype=np.float32)
    r_dir_mean_a = np.empty((n_items, d_f), dtype=np.float32)
    seq_u_a = (
        np.empty((n_items, window_s, d_seg), dtype=np.float16)
        if (return_sequences and alloc)
        else None
    )
    frame_f_a = (
        np.empty((n_items, window_s, 2 * d_f), dtype=np.float16)
        if (return_sequences and alloc)
        else None
    )

    model.eval()
    model.to(device)
    cursor = 0
    with torch.inference_mode():
        for batch in loader:
            hx = batch["hero_x"].to(device, non_blocking=True)
            mx = batch["map_x"].to(device, non_blocking=True)
            mk = batch["map_mask"].to(device, non_blocking=True)
            ex = batch["edges_cl"].to(device, non_blocking=True)
            gx = batch["global_x"].to(device, non_blocking=True)
            bsz = hx.shape[0]
            end = cursor + bsz

            with _autocast_ctx(device, use_amp_bf16):
                if team_only:
                    _, _, r_rad, r_dir = model.encode_frames(hx, mx, mk, ex, gx)
                    r_own_mean_a[cursor:end] = r_rad.float().mean(dim=1).cpu().numpy()
                    r_dir_mean_a[cursor:end] = r_dir.float().mean(dim=1).cpu().numpy()
                    cursor = end
                    continue
                out = model(hx, mx, mk, ex, gx, causal=causal)

            u_s = out["u_sym"].float()
            seq_f = out["seq_full"].float()
            f_s = out["f_sym"].float()
            f_d = out["f_diff"].float()

            z_sym_a[cursor:end] = out["z_sym"].float().cpu().numpy()
            z_diff_a[cursor:end] = out["z_diff"].float().cpu().numpy()
            z_full_a[cursor:end] = out["z_full"].float().cpu().numpy()
            s_sym_mean_a[cursor:end] = u_s.mean(dim=1).cpu().numpy()
            s_sym_max_a[cursor:end] = u_s.max(dim=1).values.cpu().numpy()
            s_sym_delta_a[cursor:end] = (u_s[:, -1, :] - u_s[:, 0, :]).cpu().numpy()
            s_full_mean_a[cursor:end] = seq_f.mean(dim=1).cpu().numpy()
            s_full_max_a[cursor:end] = seq_f.max(dim=1).values.cpu().numpy()
            s_full_delta_a[cursor:end] = (seq_f[:, -1, :] - seq_f[:, 0, :]).cpu().numpy()
            f_sym_mean_a[cursor:end] = f_s.mean(dim=1).cpu().numpy()
            f_sym_last_a[cursor:end] = f_s[:, -1, :].cpu().numpy()
            f_diff_last_a[cursor:end] = f_d[:, -1, :].cpu().numpy()
            r_own_mean_a[cursor:end] = out["r_own"].float().mean(dim=1).cpu().numpy()
            r_dir_mean_a[cursor:end] = out["r_dir"].float().mean(dim=1).cpu().numpy()
            if seq_u_a is not None and frame_f_a is not None:
                seq_u_a[cursor:end] = seq_f.clamp(-65500.0, 65500.0).to(torch.float16).cpu().numpy()
                f_cat = torch.cat([f_s, f_d], dim=-1)
                frame_f_a[cursor:end] = (
                    f_cat.clamp(-65500.0, 65500.0).to(torch.float16).cpu().numpy()
                )
            cursor = end

    return V4WindowFeatures(
        z_sym=z_sym_a,
        z_diff=z_diff_a,
        z_full=z_full_a,
        seq_sym_mean=s_sym_mean_a,
        seq_sym_max=s_sym_max_a,
        seq_sym_delta=s_sym_delta_a,
        seq_full_mean=s_full_mean_a,
        seq_full_max=s_full_max_a,
        seq_full_delta=s_full_delta_a,
        f_sym_mean=f_sym_mean_a,
        f_sym_last=f_sym_last_a,
        f_diff_last=f_diff_last_a,
        r_own_mean=r_own_mean_a,
        r_dir_mean=r_dir_mean_a,
        seq_u=seq_u_a,
        frame_f=frame_f_a,
    )


def build_v4_b1_multiscale_sym(feats: V4WindowFeatures) -> NDArray[np.float32]:
    """Single-pass natively T_180-invariant multi-scale B1 embedding over even streams."""
    blocks = (
        feats.z_sym,
        feats.seq_sym_max,
        feats.seq_sym_mean,
        feats.seq_sym_delta,
        feats.f_sym_mean,
    )
    return np.concatenate([l2_normalize_rows(b) for b in blocks], axis=1).astype(np.float32)


def build_v4_b1_sym_absdiff(feats: V4WindowFeatures) -> NDArray[np.float32]:
    """Strictly Z_2 (T_180)-invariant concatenation [z_sym, |z_diff|] for B1 retrieval."""
    return np.concatenate(
        [
            np.asarray(feats.z_sym, dtype=np.float32),
            np.abs(np.asarray(feats.z_diff, dtype=np.float32)),
        ],
        axis=1,
    ).astype(np.float32, copy=False)


def fit_transform_v4_b1_unwhitened_pca(
    tr_feats: V4WindowFeatures,
    ev_feats: V4WindowFeatures,
    *,
    n_components: int = 64,
) -> dict[str, NDArray[np.float32]]:
    """Fit unwhitened PCA (whiten_alpha=0.0) strictly on train_fit and transform eval features.

    Returns L2-normalized embeddings for:
      - ``z_sym_pca64``: unwhitened PCA-64 on even ``z_sym``
      - ``z_sym_absdiff_pca64``: unwhitened PCA-64 on strictly Z_2-invariant ``[z_sym, |z_diff|]``
    """
    pca_sym = WhiteningTransform(
        mode="soft_whiten",
        whiten_alpha=0.0,
        n_components=n_components,
        l2_normalize=True,
    ).fit(tr_feats.z_sym)
    z_sym_pca = pca_sym.transform(ev_feats.z_sym)

    tr_sd = build_v4_b1_sym_absdiff(tr_feats)
    ev_sd = build_v4_b1_sym_absdiff(ev_feats)
    pca_sd = WhiteningTransform(
        mode="soft_whiten",
        whiten_alpha=0.0,
        n_components=n_components,
        l2_normalize=True,
    ).fit(tr_sd)
    z_sd_pca = pca_sd.transform(ev_sd)
    return {
        "z_sym_pca64": z_sym_pca,
        "z_sym_absdiff_pca64": z_sd_pca,
    }


def _js_divergence(p: NDArray[np.float64], q: NDArray[np.float64], eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence (nats) between two 1D probability vectors."""
    ps = p / max(float(np.sum(p)), eps)
    qs = q / max(float(np.sum(q)), eps)
    m = 0.5 * (ps + qs)
    kl_pm = float(
        np.sum(np.where(ps > eps, ps * np.log(np.maximum(ps, eps) / np.maximum(m, eps)), 0.0))
    )
    kl_qm = float(
        np.sum(np.where(qs > eps, qs * np.log(np.maximum(qs, eps) / np.maximum(m, eps)), 0.0))
    )
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def evaluate_dino_prototypes(
    model: MOBA2VecV4,
    store: ShardedMatchStore,
    windows: Sequence[ArchetypeWindow],
    *,
    tau_t: float = 0.04,
    window_s: int = DEFAULT_WINDOW_S,
    batch_size: int = 128,
    device: torch.device,
    mask_event_tags: bool = False,
    num_workers: int = 0,
    use_amp_bf16: bool = True,
    match_team_ids: Mapping[int, tuple[int, int]] | None = None,
    top_k_profiles: int = 15,
    expected_step_s: int | None = DEFAULT_STRIDE_S,
    allow_uncentered: bool = False,
) -> dict[str, object]:
    """Audit emergent DINO prototypes on frozen MOBA2VecV4 evaluation windows.

    Computes prototype utilization, soft/hard marginal entropy & effective prototypes exp(H),
    B1 archetype purity & NMI (strictly on the 6 non-neutral archetypes), top-15 prototype
    profiles (separating overall vs non-neutral purity), and contiguous match-level (z_sym)
    Markov transition matrix summaries (global + deduplicated per-team) for interpretable B3.
    """
    center = model.dino_head.get_buffer("center").detach().float().to(device)
    center_l2_norm = float(torch.linalg.norm(center).item())
    center_max_abs = float(center.abs().max().item()) if center.numel() > 0 else 0.0
    if center_max_abs == 0.0 and float(tau_t) < 0.08 and not allow_uncentered:
        raise ValueError(
            "DINO prototype audit detected an all-zero dino_head.center with sharp teacher "
            f"temperature tau_t={tau_t}. Load stage1_ema_target.safetensors (where EMA center "
            "updates are maintained) instead of stage1_online.safetensors, or pass "
            "allow_uncentered=True explicitly."
        )

    n_proto = int(model.cfg.n_prototypes)
    n_win = len(windows)
    if n_win == 0:
        return {
            "num_windows": 0,
            "num_prototypes": n_proto,
            "tau_t": float(tau_t),
            "mask_event_tags": bool(mask_event_tags),
            "dino_center_l2_norm": center_l2_norm,
            "dino_center_max_abs": center_max_abs,
            "active_prototypes_gt_0_1pct": 0,
            "marginal_entropy_nats": 0.0,
            "effective_prototypes_exp_h": 1.0,
            "hard_marginal_entropy_nats": 0.0,
            "hard_effective_prototypes_exp_h": 1.0,
            "archetype_purity": 0.0,
            "archetype_nmi": 0.0,
            "top_prototypes": [],
            "markov_transition_summary": {
                "transition_level": "match_level_z_sym",
                "expected_step_s": expected_step_s,
                "num_transitions": 0,
                "num_contiguous_transitions": 0,
                "num_skipped_gap_transitions": 0,
                "self_transition_rate": 0.0,
                "mean_transition_entropy_nats": 0.0,
                "top_transitions": [],
                "num_teams": 0,
                "mean_team_self_transition_rate": 0.0,
                "mean_pairwise_js_divergence": 0.0,
                "top_teams": [],
            },
        }

    items = [(w.match_id, w.start_frame) for w in windows]
    ds = _V4EvalWindowDataset(store, items, window_s=window_s, mask_event_tags=mask_event_tags)
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model.eval()
    model.to(device)

    probs_chunks: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for batch in loader:
            hx = batch["hero_x"].to(device, non_blocking=True)
            mx = batch["map_x"].to(device, non_blocking=True)
            mk = batch["map_mask"].to(device, non_blocking=True)
            ex = batch["edges_cl"].to(device, non_blocking=True)
            gx = batch["global_x"].to(device, non_blocking=True)
            with _autocast_ctx(device, use_amp_bf16):
                out = model(hx, mx, mk, ex, gx, causal=False)
                logits = model.dino_head(out["z_sym"])
            p = F.softmax((logits.float() - center) / float(tau_t), dim=-1)
            probs_chunks.append(p.cpu().numpy().astype(np.float32))

    probs = np.concatenate(probs_chunks, axis=0)  # (N, K)
    hard_ids = np.argmax(probs, axis=-1).astype(np.int64)  # (N,)

    counts = np.bincount(hard_ids, minlength=n_proto)
    fracs = counts.astype(np.float64) / float(n_win)
    active_gt_01 = int(np.sum(fracs > 0.001))

    # Soft & hard marginal entropy and effective prototype count exp(H) >= 1.0
    p_soft = np.asarray(probs.mean(axis=0), dtype=np.float64)
    p_soft = p_soft / max(float(p_soft.sum()), 1e-12)
    soft_ent = float(
        -np.sum(np.where(p_soft > 1e-12, p_soft * np.log(np.maximum(p_soft, 1e-12)), 0.0))
    )
    soft_ent = max(0.0, soft_ent)
    eff_soft = float(math.exp(soft_ent))

    hard_ent = float(
        -np.sum(np.where(fracs > 1e-12, fracs * np.log(np.maximum(fracs, 1e-12)), 0.0))
    )
    hard_ent = max(0.0, hard_ent)
    eff_hard = float(math.exp(hard_ent))

    # B1 archetype alignment strictly on the 6 non-neutral B1 archetypes
    non_neutral_idx = [i for i, w in enumerate(windows) if w.archetype != "neutral"]
    if non_neutral_idx:
        y_arch = np.array([windows[i].archetype_id for i in non_neutral_idx], dtype=np.int64)
        c_nn = hard_ids[non_neutral_idx]
        cluster_arch_counts: dict[int, Counter[int]] = defaultdict(Counter)
        for cid, aid in zip(c_nn.tolist(), y_arch.tolist(), strict=True):
            cluster_arch_counts[int(cid)][int(aid)] += 1
        correct_purity = sum(max(cnts.values()) for cnts in cluster_arch_counts.values())
        archetype_purity = float(correct_purity) / float(len(non_neutral_idx))
        archetype_nmi = float(normalized_mutual_info_score(y_arch, c_nn))
        archetype_nmi = max(0.0, min(1.0, archetype_nmi))
    else:
        archetype_purity = 0.0
        archetype_nmi = 0.0

    # Top-K prototype profiles sorted by descending hard count
    order_k = np.argsort(-counts, kind="mergesort")
    top_profiles: list[dict[str, object]] = []
    for k_raw in order_k.tolist():
        k = int(k_raw)
        cnt_k = int(counts[k])
        if cnt_k <= 0 or len(top_profiles) >= top_k_profiles:
            break
        idxs = np.flatnonzero(hard_ids == k)
        arch_counter: Counter[str] = Counter()
        nn_counter: Counter[str] = Counter()
        game_times: list[float] = []
        for idx in idxs.tolist():
            w = windows[idx]
            aname = str(w.archetype)
            arch_counter[aname] += 1
            if aname != "neutral":
                nn_counter[aname] += 1
            game_times.append(float(w.start_frame - PREHORN_SECONDS))
        nn_cnt = int(sum(nn_counter.values()))
        dom_overall_arch, dom_overall_cnt = arch_counter.most_common(1)[0]
        dom_overall_purity = float(dom_overall_cnt) / float(cnt_k)
        if nn_counter:
            dom_nn_arch: str | None = nn_counter.most_common(1)[0][0]
            dom_nn_cnt = int(nn_counter.most_common(1)[0][1])
            dom_nn_purity = float(dom_nn_cnt) / float(nn_cnt)
        else:
            dom_nn_arch = None
            dom_nn_purity = 0.0
        top_profiles.append(
            {
                "prototype_id": k,
                "count": cnt_k,
                "fraction": float(fracs[k]),
                "non_neutral_count": nn_cnt,
                "non_neutral_fraction": float(nn_cnt) / float(cnt_k),
                "mean_confidence": float(np.mean(probs[idxs, k])),
                "dominant_overall_archetype": dom_overall_arch,
                "dominant_overall_purity": dom_overall_purity,
                "dominant_non_neutral_archetype": dom_nn_arch,
                "dominant_non_neutral_purity": dom_nn_purity,
                "dominant_archetype": (
                    dom_nn_arch if dom_nn_arch is not None else dom_overall_arch
                ),
                "dominant_archetype_purity": (
                    dom_nn_purity if dom_nn_arch is not None else dom_overall_purity
                ),
                "mean_game_time_s": float(np.mean(game_times)) if game_times else 0.0,
                "archetype_counts": {a: int(c) for a, c in sorted(arch_counter.items())},
            }
        )

    # Global & per-team match-level (z_sym) contiguous Markov transitions
    by_match: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for idx, w in enumerate(windows):
        by_match[w.match_id].append((w.start_frame, int(hard_ids[idx])))

    trans_counts = np.zeros((n_proto, n_proto), dtype=np.int64)
    team_trans_counts: dict[int, NDArray[np.int64]] = {}
    team_match_counts: Counter[int] = Counter()
    num_skipped_gap_transitions = 0

    for mid, seq in by_match.items():
        seq.sort(key=lambda pair: pair[0])
        if len(seq) < 2:
            continue
        teams_for_match: tuple[int, ...] = ()
        if match_team_ids is not None and mid in match_team_ids:
            r_tid, d_tid = match_team_ids[mid]
            teams_for_match = tuple(sorted({t for t in (int(r_tid), int(d_tid)) if t > 0}))
        match_contig = 0
        for (sf_src, p_src), (sf_dst, p_dst) in zip(seq[:-1], seq[1:], strict=False):
            if expected_step_s is not None and (int(sf_dst) - int(sf_src)) != int(expected_step_s):
                num_skipped_gap_transitions += 1
                continue
            trans_counts[p_src, p_dst] += 1
            match_contig += 1
            for tid in teams_for_match:
                if tid not in team_trans_counts:
                    team_trans_counts[tid] = np.zeros((n_proto, n_proto), dtype=np.int64)
                team_trans_counts[tid][p_src, p_dst] += 1
        if match_contig > 0:
            for tid in teams_for_match:
                team_match_counts[tid] += 1

    total_trans = int(trans_counts.sum())
    if total_trans > 0:
        self_rate = float(np.trace(trans_counts)) / float(total_trans)
        row_sums = trans_counts.sum(axis=1)
        row_ents: list[float] = []
        row_weights: list[float] = []
        for r in range(n_proto):
            rs = int(row_sums[r])
            if rs <= 0:
                continue
            rp = trans_counts[r].astype(np.float64) / float(rs)
            ent_r = float(-np.sum(np.where(rp > 1e-12, rp * np.log(np.maximum(rp, 1e-12)), 0.0)))
            row_ents.append(max(0.0, ent_r))
            row_weights.append(float(rs))
        mean_trans_ent = float(np.average(row_ents, weights=row_weights)) if row_ents else 0.0

        # Top-10 non-self transitions
        off_diag = trans_counts.copy()
        np.fill_diagonal(off_diag, 0)
        flat_idx = np.argsort(-off_diag.ravel(), kind="mergesort")
        top_trans: list[dict[str, object]] = []
        for fi in flat_idx.tolist():
            src = int(fi) // n_proto
            dst = int(fi) % n_proto
            c_sd = int(off_diag[src, dst])
            if c_sd <= 0 or len(top_trans) >= 10:
                break
            rs_src = int(row_sums[src])
            top_trans.append(
                {
                    "src_prototype": src,
                    "dst_prototype": dst,
                    "count": c_sd,
                    "cond_prob": float(c_sd) / float(max(1, rs_src)),
                }
            )
    else:
        self_rate = 0.0
        mean_trans_ent = 0.0
        top_trans = []

    # Per-team match-level (z_sym) Markov transition summary for interpretable B3
    eligible_teams = sorted(
        (
            tid
            for tid, mcnt in team_match_counts.items()
            if mcnt >= 2 and team_trans_counts[tid].sum() > 0
        ),
        key=lambda tid: (-team_match_counts[tid], tid),
    )
    team_self_rates: list[float] = []
    team_flat_dists: list[NDArray[np.float64]] = []
    top_team_rows: list[dict[str, object]] = []
    for tid in eligible_teams:
        mat = team_trans_counts[tid]
        t_tot = int(mat.sum())
        t_self = float(np.trace(mat)) / float(t_tot)
        team_self_rates.append(t_self)
        team_flat_dists.append(mat.ravel().astype(np.float64) / float(t_tot))
        if len(top_team_rows) < 10:
            off_t = mat.copy()
            np.fill_diagonal(off_t, 0)
            rs_t = mat.sum(axis=1)
            f_t = np.argsort(-off_t.ravel(), kind="mergesort")
            t_edges: list[dict[str, object]] = []
            for fi in f_t.tolist():
                src = int(fi) // n_proto
                dst = int(fi) % n_proto
                c_sd = int(off_t[src, dst])
                if c_sd <= 0 or len(t_edges) >= 3:
                    break
                t_edges.append(
                    {
                        "src_prototype": src,
                        "dst_prototype": dst,
                        "count": c_sd,
                        "cond_prob": float(c_sd) / float(max(1, int(rs_t[src]))),
                    }
                )
            top_team_rows.append(
                {
                    "team_id": int(tid),
                    "num_matches": int(team_match_counts[tid]),
                    "num_transitions": t_tot,
                    "self_transition_rate": t_self,
                    "top_transitions": t_edges,
                }
            )

    pairwise_js: list[float] = []
    n_el = len(team_flat_dists)
    for i in range(n_el):
        for j in range(i + 1, n_el):
            pairwise_js.append(_js_divergence(team_flat_dists[i], team_flat_dists[j]))

    return {
        "num_windows": n_win,
        "num_non_neutral_windows": len(non_neutral_idx),
        "num_prototypes": n_proto,
        "tau_t": float(tau_t),
        "mask_event_tags": bool(mask_event_tags),
        "dino_center_l2_norm": center_l2_norm,
        "dino_center_max_abs": center_max_abs,
        "active_prototypes_gt_0_1pct": active_gt_01,
        "marginal_entropy_nats": soft_ent,
        "effective_prototypes_exp_h": eff_soft,
        "hard_marginal_entropy_nats": hard_ent,
        "hard_effective_prototypes_exp_h": eff_hard,
        "archetype_purity": archetype_purity,
        "archetype_nmi": archetype_nmi,
        "top_prototypes": top_profiles,
        "markov_transition_summary": {
            "transition_level": "match_level_z_sym",
            "expected_step_s": expected_step_s,
            "num_transitions": total_trans,
            "num_contiguous_transitions": total_trans,
            "num_skipped_gap_transitions": num_skipped_gap_transitions,
            "self_transition_rate": self_rate,
            "mean_transition_entropy_nats": mean_trans_ent,
            "top_transitions": top_trans,
            "num_teams": len(eligible_teams),
            "mean_team_self_transition_rate": (
                float(np.mean(team_self_rates)) if team_self_rates else 0.0
            ),
            "mean_pairwise_js_divergence": (float(np.mean(pairwise_js)) if pairwise_js else 0.0),
            "top_teams": top_team_rows,
        },
    }


def build_v4_b4_multiscale(feats: V4WindowFeatures) -> NDArray[np.float32]:
    """Causal multi-scale B4 vector [z_full, seq_mean, seq_max, seq_delta, f_sym, f_diff]."""
    return np.concatenate(
        [
            feats.z_full,
            feats.seq_full_mean,
            feats.seq_full_max,
            feats.seq_full_delta,
            feats.f_sym_last,
            feats.f_diff_last,
        ],
        axis=1,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Supervised E2E Identifiability Control & SSL Fine-Tuning (v4)
# ---------------------------------------------------------------------------
def load_v4_backbone_from_ssl_checkpoint(
    net: SupervisedE2EModelV4,
    checkpoint_path: Path,
    device: torch.device,
) -> int:
    """Strictly load frame_encoder.* and segment_encoder.* weights from a MOBA2VecV4 checkpoint.

    Validates exact 1-to-1 key match and tensor shape parity on every backbone parameter/buffer
    and fails loudly on any missing key, unexpected backbone key, or shape mismatch.
    """
    resolved = checkpoint_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"SSL init checkpoint not found: {resolved}")
    ckpt_state = load_file(str(resolved), device=str(device))

    prefixes = ("frame_encoder.", "segment_encoder.")
    ckpt_backbone = {k: v for k, v in ckpt_state.items() if k.startswith(prefixes)}
    model_state = net.state_dict()
    expected_backbone = {k: v for k, v in model_state.items() if k.startswith(prefixes)}

    missing = sorted(set(expected_backbone.keys()) - set(ckpt_backbone.keys()))
    unexpected = sorted(set(ckpt_backbone.keys()) - set(expected_backbone.keys()))
    if missing or unexpected:
        raise RuntimeError(
            f"Strict backbone key mismatch loading {resolved}: "
            f"missing={missing[:10]} (total {len(missing)}), "
            f"unexpected={unexpected[:10]} (total {len(unexpected)})"
        )

    for k, exp_t in expected_backbone.items():
        got_t = ckpt_backbone[k]
        if tuple(got_t.shape) != tuple(exp_t.shape):
            raise RuntimeError(
                f"Shape mismatch for backbone tensor {k!r}: "
                f"checkpoint={tuple(got_t.shape)} vs model={tuple(exp_t.shape)}"
            )

    frame_sd = {
        k.removeprefix("frame_encoder."): v
        for k, v in ckpt_backbone.items()
        if k.startswith("frame_encoder.")
    }
    seg_sd = {
        k.removeprefix("segment_encoder."): v
        for k, v in ckpt_backbone.items()
        if k.startswith("segment_encoder.")
    }
    net.frame_encoder.load_state_dict(frame_sd, strict=True)
    net.segment_encoder.load_state_dict(seg_sd, strict=True)
    return len(ckpt_backbone)


def freeze_v4_l0_except_entity_pma(net: SupervisedE2EModelV4) -> tuple[int, int]:
    """Freeze Level-0 frame_encoder params except entity_pma.*; return (frozen, trainable)."""
    n_frozen = 0
    n_trainable = 0
    for name, param in net.frame_encoder.named_parameters():
        if name.startswith("entity_pma."):
            param.requires_grad_(True)
            n_trainable += param.numel()
        else:
            param.requires_grad_(False)
            n_frozen += param.numel()
    return n_frozen, n_trainable


def set_frozen_l0_eval_mode(net: SupervisedE2EModelV4) -> None:
    """Disable Dropout on frozen L0 submodules while keeping trainable entity_pma in train mode."""
    net.frame_encoder.eval()
    net.frame_encoder.entity_pma.train()
    for module in net.frame_encoder.modules():
        if module is net.frame_encoder:
            continue
        params = list(module.parameters())
        if params and any(p.requires_grad for p in params):
            module.train()


def build_v4_finetune_param_groups(
    net: SupervisedE2EModelV4,
    *,
    base_lr: float,
    weight_decay: float,
    l0_lr_mult: float = 0.1,
    l1_lr_mult: float = 0.33,
    head_lr_mult: float = 1.0,
) -> list[dict[str, object]]:
    """Build AdamW parameter groups with layer-wise LR multipliers (L0 / L1 / Head) & WD split."""
    no_decay_names = ("bias", "norm", "emb", "prototype", "seed", "quer", "mask_token")
    buckets: dict[tuple[str, bool], list[nn.Parameter]] = defaultdict(list)
    tier_mults = {
        "l0": float(l0_lr_mult),
        "l1": float(l1_lr_mult),
        "head": float(head_lr_mult),
    }

    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("frame_encoder."):
            tier = "l0"
        elif name.startswith("segment_encoder."):
            tier = "l1"
        else:
            tier = "head"
        lname = name.lower()
        is_no_decay = param.ndim <= 1 or any(tok in lname for tok in no_decay_names)
        buckets[(tier, is_no_decay)].append(param)

    groups: list[dict[str, object]] = []
    for tier in ("l0", "l1", "head"):
        mult = tier_mults[tier]
        for is_no_decay in (False, True):
            params = buckets.get((tier, is_no_decay))
            if not params:
                continue
            groups.append(
                {
                    "params": params,
                    "lr": float(base_lr) * mult,
                    "lr_mult": mult,
                    "weight_decay": 0.0 if is_no_decay else float(weight_decay),
                    "group_name": f"{tier}_{'no_decay' if is_no_decay else 'decay'}",
                }
            )
    return groups


@final
class _SupervisedWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """Causal window dataset with exact Z_2 (T_swap) augmentation for B4a, B4b, and B4c."""

    def __init__(
        self,
        store: ShardedMatchStore,
        items: Sequence[tuple[int, int]],
        y_bin: NDArray[np.float32],  # (N, C)
        y_cont: NDArray[np.float32] | None = None,  # (N,)
        *,
        window_s: int = DEFAULT_WINDOW_S,
        augment_t_swap: bool = True,
        force_t_swap: bool | None = None,
    ) -> None:
        self.base = IndexedWindowDataset(store, items, window_s=window_s)
        self.y_bin = np.asarray(y_bin, dtype=np.float32)
        self.y_cont = np.asarray(y_cont, dtype=np.float32) if y_cont is not None else None
        self.augment_t_swap = bool(augment_t_swap)
        self.force_t_swap = force_t_swap
        self._b4b_swap_perm: tuple[int, ...] = b4b_objective_t_swap_indices()

    def __len__(self) -> int:
        return len(self.base)

    @override
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        out = self.base[idx]
        yb = self.y_bin[idx].copy()
        yc = float(self.y_cont[idx]) if self.y_cont is not None else None

        if self.force_t_swap is not None:
            do_swap = bool(self.force_t_swap)
        else:
            do_swap = self.augment_t_swap and bool(float(torch.rand(1).item()) < 0.5)

        if do_swap:
            h_sw, m_sw, e_sw, g_sw = apply_t_swap_window(
                out["hero_x"].numpy(),
                out["map_x"].numpy(),
                out["edges_cl"].numpy(),
                out["global_x"].numpy(),
            )
            out["hero_x"] = torch.from_numpy(np.ascontiguousarray(h_sw, dtype=np.float32))
            out["map_x"] = torch.from_numpy(np.ascontiguousarray(m_sw, dtype=np.float32))
            out["edges_cl"] = torch.from_numpy(np.ascontiguousarray(e_sw, dtype=np.float32))
            out["global_x"] = torch.from_numpy(np.ascontiguousarray(g_sw, dtype=np.float32))

            if yb.shape[0] == 1 and yc is None:
                yb = 1.0 - yb
            elif yb.shape[0] == len(B4B_OBJECTIVE_NAMES):
                yb = yb[list(self._b4b_swap_perm)]
                if yc is not None:
                    yc = -yc
            else:
                raise ValueError(
                    f"Unsupported target layout for T_swap augmentation: "
                    f"y_bin shape={yb.shape}, has_y_cont={yc is not None}"
                )

        out["y_bin"] = torch.from_numpy(np.ascontiguousarray(yb, dtype=np.float32))
        if yc is not None:
            out["y_cont"] = torch.tensor(yc, dtype=torch.float32)
        return out


def train_eval_supervised_e2e_v4(
    cfg: MOBA2VecV4Config,
    store: ShardedMatchStore,
    train_items: Sequence[tuple[int, int]],
    y_bin_train: NDArray[np.int64],  # (N,) or (N, C)
    train_series: Sequence[str],
    tune_items: Sequence[tuple[int, int]],
    y_bin_tune: NDArray[np.int64],
    eval_items: Sequence[tuple[int, int]],
    y_bin_eval: NDArray[np.int64],
    eval_series: Sequence[str],
    *,
    y_cont_train: NDArray[np.floating] | None = None,
    y_cont_tune: NDArray[np.floating] | None = None,
    y_cont_eval: NDArray[np.floating] | None = None,
    tune_series: Sequence[str] | None = None,
    label_fraction: float = 1.0,
    window_s: int = DEFAULT_WINDOW_S,
    epochs: int = 12,
    patience: int = 3,
    batch_size: int = 64,
    lr_grid: Sequence[float] = (3e-5, 1e-4, 3e-4),
    weight_decay: float = 0.05,
    nw_loss_weight: float = 0.25,
    augment_t_swap: bool = True,
    backbone_dropout: float = 0.1,
    warmup_epochs: int = 1,
    init_checkpoint_path: Path | None = None,
    l0_lr_mult: float = 0.1,
    l1_lr_mult: float = 0.33,
    head_lr_mult: float = 1.0,
    freeze_l0_except_entity_pma: bool = False,
    num_workers: int = 0,
    use_amp_bf16: bool = True,
    grad_checkpointing: bool = True,
    device: torch.device,
    seed: int = 0,
    bootstrap_resamples: int = 2000,
    out_preds: dict[str, NDArray[np.float64]] | None = None,
) -> dict[str, object]:
    """Train SupervisedE2EModelV4 (from scratch or SSL fine-tuning) on causal B4a/b/c windows.

    Model selection & early stopping run strictly on train_tune; evaluation strictly on eval.
    When ``init_checkpoint_path`` is provided, loads ``frame_encoder.*`` and ``segment_encoder.*``
    strictly from the SSL ``.safetensors`` checkpoint and applies layer-wise LR decay
    (``l0_lr_mult / l1_lr_mult / head_lr_mult``).
    """
    is_multitask = y_cont_train is not None and y_cont_tune is not None and y_cont_eval is not None
    y_tr_2d = y_bin_train[:, None] if y_bin_train.ndim == 1 else y_bin_train
    y_tu_2d = y_bin_tune[:, None] if y_bin_tune.ndim == 1 else y_bin_tune
    y_ev_2d = y_bin_eval[:, None] if y_bin_eval.ndim == 1 else y_bin_eval
    num_targets = int(y_tr_2d.shape[1])

    mask = series_subsample_mask(train_series, label_fraction, seed)
    tr_idx = np.flatnonzero(mask)
    sub_train_items = [train_items[i] for i in tr_idx.tolist()]
    sub_y_bin = y_tr_2d[tr_idx].astype(np.float32)

    if tune_series is not None and label_fraction < 0.999:
        tu_min = 2 if len(set(tune_series)) >= 2 else 1
        tu_mask = series_subsample_mask(tune_series, label_fraction, seed + 1009, min_series=tu_min)
        tu_idx = np.flatnonzero(tu_mask)
        sub_tune_items = [tune_items[i] for i in tu_idx.tolist()]
        sub_y_tu_bin = y_tu_2d[tu_idx].astype(np.float32)
    else:
        tu_idx = np.arange(len(tune_items), dtype=np.int64)
        sub_tune_items = list(tune_items)
        sub_y_tu_bin = y_tu_2d.astype(np.float32)

    nw_mean = 0.0
    nw_std = 1.0
    sub_y_cont: NDArray[np.float32] | None = None
    tu_y_cont: NDArray[np.float32] | None = None
    if is_multitask:
        assert y_cont_train is not None and y_cont_tune is not None
        raw_tr_c = np.asarray(y_cont_train, dtype=np.float64)[tr_idx]
        raw_tu_c = np.asarray(y_cont_tune, dtype=np.float64)[tu_idx]
        if augment_t_swap:
            # Under exact symmetric T_swap augmentation, the augmented distribution [y, -y]
            # has exact mean 0.0 and std sqrt(mean(y^2)), making y_cont -> -y_cont exact.
            nw_mean = 0.0
            nw_std = max(1e-6, float(np.sqrt(np.mean(raw_tr_c**2))))
        else:
            nw_mean = float(np.mean(raw_tr_c))
            nw_std = max(1e-6, float(np.std(raw_tr_c)))
        sub_y_cont = ((raw_tr_c - nw_mean) / nw_std).astype(np.float32)
        tu_y_cont = ((raw_tu_c - nw_mean) / nw_std).astype(np.float32)

    eff_cfg = replace(cfg, dropout=float(backbone_dropout))

    tr_ds = _SupervisedWindowDataset(
        store,
        sub_train_items,
        sub_y_bin,
        sub_y_cont,
        window_s=window_s,
        augment_t_swap=augment_t_swap,
    )
    tu_ds = _SupervisedWindowDataset(
        store,
        sub_tune_items,
        sub_y_tu_bin,
        tu_y_cont,
        window_s=window_s,
        augment_t_swap=False,
    )
    ev_ds = _SupervisedWindowDataset(
        store,
        eval_items,
        y_ev_2d.astype(np.float32),
        None,
        window_s=window_s,
        augment_t_swap=False,
    )

    tr_gen = torch.Generator()
    tr_gen.manual_seed(seed)
    tr_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        tr_ds,
        batch_size=min(batch_size, max(1, len(tr_ds))),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        generator=tr_gen,
    )
    tu_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        tu_ds,
        batch_size=min(batch_size, max(1, len(tu_ds))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
    )
    ev_loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        ev_ds,
        batch_size=min(batch_size, max(1, len(ev_ds))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
    )

    bce_fn = nn.BCEWithLogitsLoss()
    huber_fn = nn.SmoothL1Loss(beta=1.0)
    use_llrd = init_checkpoint_path is not None
    eff_l0_mult = float(l0_lr_mult) if use_llrd else 1.0
    eff_l1_mult = float(l1_lr_mult) if use_llrd else 1.0
    eff_head_mult = float(head_lr_mult) if use_llrd else 1.0

    steps_per_epoch = max(1, len(tr_loader))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(0, int(warmup_epochs) * steps_per_epoch)

    best_tune_loss = float("inf")
    best_lr = float(lr_grid[0])
    best_epoch = 1
    best_state: dict[str, torch.Tensor] | None = None

    for lr_i, lr in enumerate(lr_grid):
        seed_everything(seed + lr_i * 31, deterministic_algorithms=False)
        net = SupervisedE2EModelV4(
            eff_cfg,
            num_binary_targets=num_targets,
            predict_continuous=is_multitask,
        ).to(device)
        if init_checkpoint_path is not None:
            load_v4_backbone_from_ssl_checkpoint(net, init_checkpoint_path, device)
        if freeze_l0_except_entity_pma:
            freeze_v4_l0_except_entity_pma(net)
            net.set_grad_checkpointing(False)
        else:
            net.set_grad_checkpointing(grad_checkpointing)

        pgroups = build_v4_finetune_param_groups(
            net,
            base_lr=float(lr),
            weight_decay=weight_decay,
            l0_lr_mult=eff_l0_mult,
            l1_lr_mult=eff_l1_mult,
            head_lr_mult=eff_head_mult,
        )
        opt = torch.optim.AdamW(pgroups, lr=float(lr), betas=(0.9, 0.95))

        cfg_best_loss = float("inf")
        cfg_best_ep = 1
        cfg_best_state: dict[str, torch.Tensor] | None = None
        stale = 0
        global_step = 0

        for ep in range(epochs):
            net.train()
            if freeze_l0_except_entity_pma:
                set_frozen_l0_eval_mode(net)
            for batch in tr_loader:
                step_lr = _cosine_lr(global_step, total_steps, warmup_steps, float(lr))
                for pg in opt.param_groups:
                    pg["lr"] = step_lr * float(cast(float, pg["lr_mult"]))

                hx = batch["hero_x"].to(device, non_blocking=True)
                mx = batch["map_x"].to(device, non_blocking=True)
                mk = batch["map_mask"].to(device, non_blocking=True)
                ex = batch["edges_cl"].to(device, non_blocking=True)
                gx = batch["global_x"].to(device, non_blocking=True)
                yb = batch["y_bin"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with _autocast_ctx(device, use_amp_bf16):
                    logits, reg_out = net(hx, mx, mk, ex, gx)
                    loss = bce_fn(logits.float(), yb.float())
                    if is_multitask and reg_out is not None:
                        yc = batch["y_cont"].to(device, non_blocking=True)
                        loss = loss + nw_loss_weight * huber_fn(reg_out.float(), yc.float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in net.parameters() if p.requires_grad], 1.0
                )
                opt.step()
                global_step += 1

            net.eval()
            tu_loss_sum = 0.0
            tu_count = 0
            with torch.inference_mode():
                for batch in tu_loader:
                    hx = batch["hero_x"].to(device, non_blocking=True)
                    mx = batch["map_x"].to(device, non_blocking=True)
                    mk = batch["map_mask"].to(device, non_blocking=True)
                    ex = batch["edges_cl"].to(device, non_blocking=True)
                    gx = batch["global_x"].to(device, non_blocking=True)
                    yb = batch["y_bin"].to(device, non_blocking=True)
                    with _autocast_ctx(device, use_amp_bf16):
                        logits, reg_out = net(hx, mx, mk, ex, gx)
                        bloss = bce_fn(logits.float(), yb.float())
                        if is_multitask and reg_out is not None:
                            yc = batch["y_cont"].to(device, non_blocking=True)
                            bloss = bloss + nw_loss_weight * huber_fn(reg_out.float(), yc.float())
                    bsz_b = int(hx.shape[0])
                    tu_loss_sum += float(bloss.item()) * float(bsz_b)
                    tu_count += bsz_b
            tu_loss = tu_loss_sum / float(max(1, tu_count))

            if tu_loss < cfg_best_loss - 1e-5:
                cfg_best_loss = tu_loss
                cfg_best_ep = ep + 1
                cfg_best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if cfg_best_loss < best_tune_loss and cfg_best_state is not None:
            best_tune_loss = cfg_best_loss
            best_lr = float(lr)
            best_epoch = cfg_best_ep
            best_state = cfg_best_state

    assert best_state is not None
    final_net = SupervisedE2EModelV4(
        eff_cfg,
        num_binary_targets=num_targets,
        predict_continuous=is_multitask,
    ).to(device)
    final_net.load_state_dict(best_state)
    final_net.eval()

    ev_prob_chunks: list[NDArray[np.float64]] = []
    ev_reg_chunks: list[NDArray[np.float64]] = []
    with torch.inference_mode():
        for batch in ev_loader:
            hx = batch["hero_x"].to(device, non_blocking=True)
            mx = batch["map_x"].to(device, non_blocking=True)
            mk = batch["map_mask"].to(device, non_blocking=True)
            ex = batch["edges_cl"].to(device, non_blocking=True)
            gx = batch["global_x"].to(device, non_blocking=True)
            with _autocast_ctx(device, use_amp_bf16):
                logits, reg_out = final_net(hx, mx, mk, ex, gx)
            ev_prob_chunks.append(torch.sigmoid(logits.float()).cpu().numpy().astype(np.float64))
            if is_multitask and reg_out is not None:
                ev_reg_chunks.append(
                    (reg_out.float().cpu().numpy().astype(np.float64) * nw_std) + nw_mean
                )

    meta_out: dict[str, object] = {
        "label_fraction": label_fraction,
        "n_train": int(len(sub_train_items)),
        "n_tune": int(len(sub_tune_items)),
        "best_lr": best_lr,
        "best_epoch": best_epoch,
        "tune_loss": best_tune_loss,
        "augment_t_swap": bool(augment_t_swap),
        "backbone_dropout": float(backbone_dropout),
        "warmup_epochs": int(warmup_epochs),
        "freeze_l0_except_entity_pma": bool(freeze_l0_except_entity_pma),
    }
    if init_checkpoint_path is not None:
        meta_out["init_checkpoint"] = str(init_checkpoint_path.expanduser().resolve())
        meta_out["l0_lr_mult"] = eff_l0_mult
        meta_out["l1_lr_mult"] = eff_l1_mult
        meta_out["head_lr_mult"] = eff_head_mult

    ev_probs = np.concatenate(ev_prob_chunks, axis=0)
    if is_multitask:
        assert y_cont_eval is not None
        ev_nw_pred = np.concatenate(ev_reg_chunks, axis=0)
        if out_preds is not None:
            out_preds["eval_obj_probs"] = ev_probs
            out_preds["eval_nw_pred"] = ev_nw_pred
        b4b_metrics = compute_b4b_metrics_with_ci(
            y_ev_2d.astype(np.int64),
            ev_probs,
            y_cont_eval,
            ev_nw_pred,
            eval_series,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        return {**meta_out, **b4b_metrics}

    ev_p1 = ev_probs[:, 0]
    y_ev1 = y_ev_2d[:, 0].astype(np.int64)
    if out_preds is not None:
        out_preds["eval_probs"] = ev_p1
    metrics = binary_prob_metrics(y_ev1, ev_p1)
    brier_ci = cluster_bootstrap_ci(
        ((ev_p1 - y_ev1.astype(np.float64)) ** 2).tolist(),
        eval_series,
        num_resamples=bootstrap_resamples,
        seed=seed,
    )
    return {
        **meta_out,
        "n_eval": int(y_ev1.size),
        **metrics,
        "brier_ci95": [brier_ci.ci_low, brier_ci.ci_high],
    }
