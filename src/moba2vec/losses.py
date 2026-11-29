"""Self-supervised losses for MOBA2Vec: ST-JEPA, Tactical InfoNCE, VICReg, and EMA."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_contiguous_block_mask(
    batch_size: int,
    seq_len: int,
    *,
    mask_ratio: float = 0.45,
    num_blocks: int = 2,
    suffix_prob: float = 0.30,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Sample boolean block mask (B, L) where True marks masked target positions."""
    if seq_len < 3:
        raise ValueError(f"seq_len must be >= 3 for block masking, got {seq_len}")
    target_masked = max(1, min(seq_len - 1, int(round(seq_len * mask_ratio))))
    block_len = max(1, target_masked // max(1, num_blocks))

    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
    for b in range(batch_size):
        if torch.rand(1).item() < suffix_prob:
            # Force short-horizon forecasting by masking the final contiguous suffix
            mask[b, seq_len - target_masked :] = True
        else:
            for _ in range(num_blocks):
                max_start = max(1, seq_len - block_len)
                start = int(torch.randint(0, max_start, (1,)).item())
                mask[b, start : start + block_len] = True
            # Guarantee at least 1 visible token and 1 masked token
            if mask[b].all():
                mask[b, 0] = False
            if not mask[b].any():
                mask[b, seq_len - 1] = True
    return mask


def st_jepa_loss(
    pred_seq: torch.Tensor,
    target_seq: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Normalized latent L2 prediction loss over masked positions (Assran et al., CVPR 2023)."""
    pred_norm = F.normalize(pred_seq.float(), dim=-1)
    tgt_norm = F.normalize(target_seq.detach().float(), dim=-1)
    sq_err = (pred_norm - tgt_norm).pow(2).sum(dim=-1)  # (B, L)
    mask_f = mask.to(sq_err.dtype)
    return (sq_err * mask_f).sum() / mask_f.sum().clamp(min=1.0)


def tactical_infonce_loss(
    q1: torch.Tensor,
    q2: torch.Tensor,
    match_ids: torch.Tensor,
    start_frames: torch.Tensor,
    *,
    temperature: float = 0.07,
    false_neg_gap_s: int = 60,
) -> torch.Tensor:
    """Symmetric NT-Xent with in-match hard negatives and temporal false-negative masking.

    Segments from the same match separated by < false_neg_gap_s are masked out of
    the negative denominator to prevent pushing overlapping moments apart, while
    distant segments from the same match act as hard negatives.
    """
    bsz = q1.shape[0]
    if bsz < 2:
        return q1.sum() * 0.0

    z1 = F.normalize(q1.float(), dim=-1)
    z2 = F.normalize(q2.float(), dim=-1)
    logits_12 = torch.matmul(z1, z2.T) / temperature  # (B, B)
    logits_21 = logits_12.T

    # Build false-negative mask: same match, temporal distance < false_neg_gap_s, off-diagonal
    same_match = match_ids[:, None] == match_ids[None, :]
    close_time = (start_frames[:, None] - start_frames[None, :]).abs() < false_neg_gap_s
    eye = torch.eye(bsz, dtype=torch.bool, device=q1.device)
    false_neg = same_match & close_time & (~eye)

    logits_12 = logits_12.masked_fill(false_neg, -1e9)
    logits_21 = logits_21.masked_fill(false_neg, -1e9)

    labels = torch.arange(bsz, device=q1.device, dtype=torch.long)
    loss_12 = F.cross_entropy(logits_12, labels)
    loss_21 = F.cross_entropy(logits_21, labels)
    return 0.5 * (loss_12 + loss_21)


def vicreg_var_cov_loss(
    z: torch.Tensor,
    *,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Variance + off-diagonal covariance regularization (Bardes et al., ICLR 2022)."""
    zf = z.float()
    bsz, dim = zf.shape
    if bsz < 2:
        return zf.sum() * 0.0

    std = torch.sqrt(zf.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(gamma - std).mean()

    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(bsz - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(dim)
    return var_loss + cov_loss


@torch.no_grad()
def update_ema_parameters(
    online: nn.Module,
    target: nn.Module,
    momentum: float,
) -> None:
    """Update target encoder parameters by exponential moving average (no gradients)."""
    for p_on, p_tgt in zip(online.parameters(), target.parameters(), strict=True):
        p_tgt.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)
