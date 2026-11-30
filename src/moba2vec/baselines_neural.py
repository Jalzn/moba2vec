"""Stage 1A neural baseline: Flat Non-Hierarchical ST-MAE (fixed pid order, MSE reconstruction)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final, override

import torch
import torch.nn as nn

from moba2vec.losses import sample_contiguous_block_mask
from moba2vec.model import RoPETransformerBlock
from moba2vec.schema import EDGE_CL_DIM, GLOBAL_DIM, HERO_DIM, MAP_TOKEN_DIM, NUM_HEROES

FLAT_INPUT_DIM: int = NUM_HEROES * HERO_DIM + GLOBAL_DIM + MAP_TOKEN_DIM
FLAT_EDGE_DIM: int = NUM_HEROES * NUM_HEROES * EDGE_CL_DIM


@dataclass(frozen=True)
class FlatSTMAEConfig:
    """Hyperparameters for Flat Non-Hierarchical ST-MAE (~19M params in Base)."""

    d_model: int = 512
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.0
    include_edges_cl: bool = False

    @property
    def input_dim(self) -> int:
        return FLAT_INPUT_DIM + (FLAT_EDGE_DIM if self.include_edges_cl else 0)

    @classmethod
    def tiny(cls) -> FlatSTMAEConfig:
        return cls(d_model=64, num_layers=2, num_heads=4, dropout=0.0)


@final
class FlatSTMAE(nn.Module):
    """Flat baseline: concatenates pid 0..9 in fixed order without S_5xS_5 or hierarchy."""

    def __init__(self, cfg: FlatSTMAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.input_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                RoPETransformerBlock(cfg.d_model, cfg.num_heads, cfg.dropout)
                for _ in range(cfg.num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.decoder = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, in_dim),
        )

    @staticmethod
    def flatten_frame_inputs(
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        global_x: torch.Tensor,
        edges_cl: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Flatten (B, W, 10, 64) + mean map (B, W, 12) + global (B, W, 24) [+ edges (400)]."""
        bsz, win_s = hero_x.shape[0], hero_x.shape[1]
        h_flat = hero_x.reshape(bsz, win_s, NUM_HEROES * HERO_DIM)
        m_w = map_mask.to(map_x.dtype).unsqueeze(-1)
        m_mean = (map_x * m_w).sum(dim=2) / m_w.sum(dim=2).clamp(min=1.0)
        parts = [h_flat, m_mean, global_x]
        if edges_cl is not None:
            parts.append(edges_cl.reshape(bsz, win_s, FLAT_EDGE_DIM))
        return torch.cat(parts, dim=-1)

    def encode_sequence(
        self,
        flat_x: torch.Tensor,
        *,
        causal: bool = False,
        block_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.in_proj(flat_x)
        if block_mask is not None:
            m_tok = self.mask_token.expand(flat_x.shape[0], flat_x.shape[1], -1)
            h = torch.where(block_mask.unsqueeze(-1), m_tok, h)
        for blk in self.blocks:
            h = blk(h, is_causal=causal)
        return self.out_norm(h)

    def encode_window(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
        *,
        causal: bool = False,
    ) -> torch.Tensor:
        """Return window embedding (B, d_model): last token if causal else mean pool."""
        e_arg = edges_cl if self.cfg.include_edges_cl else None
        flat = self.flatten_frame_inputs(hero_x, map_x, map_mask, global_x, e_arg)
        seq = self.encode_sequence(flat, causal=causal)
        return seq[:, -1, :] if causal else seq.mean(dim=1)

    @override
    def forward(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
        *,
        mask_ratio: float = 0.45,
        suffix_prob: float = 0.30,
        causal_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mse_loss_on_masked_frames, pooled_embedding_for_diagnostics)."""
        e_arg = edges_cl if self.cfg.include_edges_cl else None
        flat = self.flatten_frame_inputs(hero_x, map_x, map_mask, global_x, e_arg)
        bsz, win_s, _ = flat.shape
        use_causal = (
            self.training and causal_prob > 0.0 and float(torch.rand(1).item()) < causal_prob
        )
        if use_causal:
            # Causal next-frame prediction loss aligned with strict causal B4 evaluation
            seq = self.encode_sequence(flat, causal=True, block_mask=None)
            recon = self.decoder(seq[:, :-1, :])
            loss = (recon.float() - flat[:, 1:, :].float()).pow(2).mean()
            return loss, seq[:, -1, :]

        mask = sample_contiguous_block_mask(
            bsz, win_s, mask_ratio=mask_ratio, suffix_prob=suffix_prob, device=flat.device
        )
        seq = self.encode_sequence(flat, causal=False, block_mask=mask)
        recon = self.decoder(seq)
        sq_err = (recon.float() - flat.float()).pow(2).mean(dim=-1)  # (B, W)
        mask_f = mask.to(sq_err.dtype)
        loss = (sq_err * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        return loss, seq.mean(dim=1)
