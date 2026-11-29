"""Hierarchical MOBA2Vec architecture in pure PyTorch.

Level 0: Exact S_5 x S_5 permutation-invariant & Z_2 (T_180) equivariant FrameEncoder.
Level 1: RoPE Temporal Transformer SegmentEncoder (bidirectional or strictly causal).
Level 2: MatchEncoder with dual time encoding and Multi-Query Attention Pooling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import final, override

import torch
import torch.nn as nn
import torch.nn.functional as F

from moba2vec.schema import (
    EDGE_CL_DIM,
    GLOBAL_DIM,
    GLOBAL_SIGN_FLIP_INDICES,
    GLOBAL_SWAP_PAIRS,
    HERO_DIM,
    HERO_INDEX,
    HERO_SIGN_FLIP_INDICES,
    MAP_INDEX,
    MAP_TOKEN_DIM,
)

# Precomputed index lists for exact team-relative canonicalization
_GLOBAL_PAIR_FLAT: frozenset[int] = frozenset(idx for pair in GLOBAL_SWAP_PAIRS for idx in pair)
_GLOBAL_INV_INDICES: tuple[int, ...] = tuple(
    i for i in range(GLOBAL_DIM) if i not in GLOBAL_SIGN_FLIP_INDICES and i not in _GLOBAL_PAIR_FLAT
)
_MAP_INV_INDICES: tuple[int, ...] = tuple(
    i
    for i in range(MAP_TOKEN_DIM)
    if i
    not in (
        MAP_INDEX["side"],
        MAP_INDEX["pos_x"],
        MAP_INDEX["pos_y"],
        MAP_INDEX["wave_balance_signed"],
    )
)


@dataclass(frozen=True)
class MOBA2VecConfig:
    """Architecture hyperparameters for MOBA2Vec (Base ~23.5M params)."""

    # Level 0 — Frame Encoder
    d_frame: int = 256
    l0_layers: int = 3
    l0_heads: int = 8
    # Level 1 — Segment Encoder
    d_seg: int = 384
    l1_layers: int = 4
    l1_heads: int = 8
    predictor_layers: int = 2
    proj_dim: int = 256
    # Level 2 — Match Encoder
    d_match: int = 384
    l2_layers: int = 4
    l2_heads: int = 8
    match_queries: int = 4
    # Regularization & optional Hero-Aware ablation / auxiliary state reconstruction
    dropout: float = 0.0
    hero_aware: bool = False
    hero_vocab_size: int = 200
    hero_dropout_p: float = 0.5
    use_state_recon: bool = False

    @classmethod
    def tiny(cls) -> MOBA2VecConfig:
        """Compact configuration for fast CPU unit tests."""
        return cls(
            d_frame=64,
            l0_layers=2,
            l0_heads=4,
            d_seg=96,
            l1_layers=2,
            l1_heads=4,
            predictor_layers=1,
            proj_dim=64,
            d_match=96,
            l2_layers=2,
            l2_heads=4,
            match_queries=2,
            dropout=0.0,
        )


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Positional Embeddings to tensor of shape (B, H, T, Dh)."""
    seq_len = x.shape[2]
    head_dim = x.shape[3]
    half = head_dim // 2
    device = x.device
    dtype = x.dtype

    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half))
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos().to(dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype)[None, None, :, :]

    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if head_dim > 2 * half:
        return torch.cat([rot, x[..., 2 * half :]], dim=-1)
    return rot


@final
class SwiGLUFFN(nn.Module):
    """Pre-LN SwiGLU feed-forward block."""

    def __init__(self, dim: int, hidden_mult: float = 2.667, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(round(dim * hidden_mult / 8.0)) * 8
        self.norm = nn.LayerNorm(dim)
        self.w_gate_up = nn.Linear(dim, 2 * hidden)
        self.w_down = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        return x + self.drop(self.w_down(F.silu(gate) * up))


@final
class _HeroRelationalBlock(nn.Module):
    """One Level-0 block: Edge-Biased Hero-Hero Self-Attention + Hero<-Map Cross-Attention."""

    def __init__(self, dim: int, num_heads: int, edge_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Hero-Hero edge-biased self-attention
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, num_heads * 2),
            nn.SiLU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        self.edge_val = nn.Linear(edge_dim, dim)
        self.proj1 = nn.Linear(dim, dim)

        # Hero <- Map cross-attention with relative geometric bias
        self.norm2_q = nn.LayerNorm(dim)
        self.norm2_kv = nn.LayerNorm(dim)
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(dim, 2 * dim)
        self.map_rel_bias = nn.Sequential(
            nn.Linear(5, num_heads * 2),
            nn.SiLU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        self.proj2 = nn.Linear(dim, dim)

        self.ffn = SwiGLUFFN(dim, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    @override
    def forward(
        self,
        h: torch.Tensor,
        edge_feat: torch.Tensor,
        map_tokens: torch.Tensor,
        map_rel: torch.Tensor,
        map_mask: torch.Tensor,
    ) -> torch.Tensor:
        # h: (N, 10, D), edge_feat: (N, 10, 10, E)
        n_batch, n_heroes, dim = h.shape
        hd = self.head_dim
        nh = self.num_heads

        # 1. Edge-biased hero-hero self-attention
        h_norm = self.norm1(h)
        q, k, v = self.qkv(h_norm).chunk(3, dim=-1)
        q = q.view(n_batch, n_heroes, nh, hd).transpose(1, 2)  # (N, H, 10, Dh)
        k = k.view(n_batch, n_heroes, nh, hd).transpose(1, 2)
        v = v.view(n_batch, n_heroes, nh, hd).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(hd))  # (N, H, 10, 10)
        bias = self.edge_bias(edge_feat).permute(0, 3, 1, 2)  # (N, H, 10, 10)
        attn = F.softmax(logits + bias, dim=-1)
        attn = self.drop(attn)

        ev = self.edge_val(edge_feat).view(n_batch, n_heroes, n_heroes, nh, hd)
        ev = ev.permute(0, 3, 1, 2, 4)  # (N, H, 10, 10, Dh)
        out_v = torch.matmul(attn, v) + torch.matmul(attn.unsqueeze(-2), ev).squeeze(-2)
        out1 = out_v.transpose(1, 2).contiguous().view(n_batch, n_heroes, dim)
        h = h + self.drop(self.proj1(out1))

        # 2. Hero <- Map cross-attention (masked gracefully if a frame has 0 active map tokens)
        n_map = map_tokens.shape[1]
        has_any_map = map_mask.any(dim=-1, keepdim=True)  # (N, 1)
        q2 = self.cross_q(self.norm2_q(h)).view(n_batch, n_heroes, nh, hd).transpose(1, 2)
        kv2 = self.cross_kv(self.norm2_kv(map_tokens))
        k2, v2 = kv2.chunk(2, dim=-1)
        k2 = k2.view(n_batch, n_map, nh, hd).transpose(1, 2)
        v2 = v2.view(n_batch, n_map, nh, hd).transpose(1, 2)

        c_logits = torch.matmul(q2, k2.transpose(-2, -1)) / math.sqrt(float(hd))
        c_bias = self.map_rel_bias(map_rel).permute(0, 3, 1, 2)  # (N, H, 10, K)
        c_logits = c_logits + c_bias
        # Prevent all -inf rows when map_mask is entirely False
        safe_mask = map_mask.clone()
        safe_mask[~has_any_map.squeeze(-1), 0] = True
        c_logits = c_logits.masked_fill(~safe_mask[:, None, None, :], -1e4)
        c_attn = self.drop(F.softmax(c_logits, dim=-1))
        out2 = torch.matmul(c_attn, v2).transpose(1, 2).contiguous().view(n_batch, n_heroes, dim)
        out2 = out2 * has_any_map.to(out2.dtype).unsqueeze(-1)
        h = h + self.drop(self.proj2(out2))

        # 3. FFN
        return self.ffn(h)


@final
class _DualTeamPMA(nn.Module):
    """Permutation-invariant Pooling by Multihead Attention shared across Radiant & Dire."""

    def __init__(self, dim: int, num_heads: int, num_seeds: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.seeds = nn.Parameter(torch.randn(1, num_seeds, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(num_seeds * dim, dim)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 5, D)
        n_batch, n_tok, dim = x.shape
        nh = self.num_heads
        hd = self.head_dim
        s_len = self.seeds.shape[1]

        q = self.q_proj(self.seeds.expand(n_batch, -1, -1))
        k, v = self.kv_proj(self.norm(x)).chunk(2, dim=-1)
        q = q.view(n_batch, s_len, nh, hd).transpose(1, 2)
        k = k.view(n_batch, n_tok, nh, hd).transpose(1, 2)
        v = v.view(n_batch, n_tok, nh, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(n_batch, s_len * dim)
        return self.out_proj(out)


@final
class FrameEncoder(nn.Module):
    """Level 0: S_5 x S_5 invariant & Z_2 (T_180) equivariant 1 Hz frame encoder.

    By canonicalizing signed coordinates and global context into each hero's own
    team reference frame (s_i = -1 for Radiant, +1 for Dire), the pooled team
    vectors satisfy:
        r_R(T_swap(X)) == r_D(X)   and   r_D(T_swap(X)) == r_R(X),
    so:
        f_sym(T_swap(X))  == +f_sym(X)
        f_diff(T_swap(X)) == -f_diff(X)
    exactly by algebraic construction.
    """

    def __init__(self, cfg: MOBA2VecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_frame

        # Team-relative hero input = HERO_DIM + GLOBAL_DIM (reordered own/enemy)
        self.hero_in = nn.Sequential(
            nn.Linear(HERO_DIM + GLOBAL_DIM, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Side-invariant map token input = inv cols + (abs_side, radius, river_abs, wbal_abs)
        self.map_in = nn.Sequential(
            nn.Linear(len(_MAP_INV_INDICES) + 4, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Optional Hero-Aware FiLM conditioning (Ablation 3)
        self.hero_film: nn.Embedding | None = (
            nn.Embedding(cfg.hero_vocab_size, 2 * d) if cfg.hero_aware else None
        )

        # Geometric edge dim (5) + combat-log edge dim (4) = 9
        edge_dim = 5 + EDGE_CL_DIM
        self.blocks = nn.ModuleList(
            [
                _HeroRelationalBlock(d, cfg.l0_heads, edge_dim, cfg.dropout)
                for _ in range(cfg.l0_layers)
            ]
        )
        self.team_pma = _DualTeamPMA(d, cfg.l0_heads, num_seeds=2)

        # Separate unbiased projections for exact symmetric & antisymmetric readouts
        self.sym_norm = nn.LayerNorm(d)
        # Merge [f_sym, f_diff, map_sym, g_inv] into frame representation f_t
        self.g_inv_proj = nn.Linear(len(_GLOBAL_INV_INDICES) + len(GLOBAL_SWAP_PAIRS), d // 2)
        self.frame_out = nn.Sequential(
            nn.Linear(d + d + d + (d // 2), d),
            nn.LayerNorm(d),
        )

        # Register team signs [-1,-1,-1,-1,-1, +1,+1,+1,+1,+1]
        side_signs = torch.tensor([-1.0] * 5 + [1.0] * 5, dtype=torch.float32)
        self.register_buffer("side_signs", side_signs, persistent=False)

    def _signs(self, dtype: torch.dtype) -> torch.Tensor:
        return self.get_buffer("side_signs").to(dtype=dtype)

    def _canonicalize_hero_and_global(
        self, hero_x: torch.Tensor, global_x: torch.Tensor
    ) -> torch.Tensor:
        """Transform hero and global features into each hero's own-team reference frame."""
        # hero_x: (N, 10, 64), global_x: (N, 24)
        n_batch = hero_x.shape[0]
        signs = self._signs(hero_x.dtype)  # (10,)

        h_can = hero_x.clone()
        flip_idx = list(HERO_SIGN_FLIP_INDICES)
        h_can[:, :, flip_idx] = h_can[:, :, flip_idx] * signs[None, :, None]

        # Build hero-relative global context: (N, 10, GLOBAL_DIM)
        g_inv = global_x[:, list(_GLOBAL_INV_INDICES)].unsqueeze(1).expand(n_batch, 10, -1)
        g_signed = global_x[:, list(GLOBAL_SIGN_FLIP_INDICES)].unsqueeze(1) * (
            -signs[None, :, None]
        )
        # For each (R, D) swap pair: Radiant gets (R, D), Dire gets (D, R)
        pair_chunks: list[torch.Tensor] = []
        for idx_r, idx_d in GLOBAL_SWAP_PAIRS:
            gr = global_x[:, idx_r : idx_r + 1]  # (N, 1)
            gd = global_x[:, idx_d : idx_d + 1]  # (N, 1)
            own_r = torch.cat([gr, gd], dim=-1).unsqueeze(1).expand(n_batch, 5, 2)
            own_d = torch.cat([gd, gr], dim=-1).unsqueeze(1).expand(n_batch, 5, 2)
            pair_chunks.append(torch.cat([own_r, own_d], dim=1))

        g_hero = torch.cat([g_inv, g_signed, *pair_chunks], dim=-1)
        return torch.cat([h_can, g_hero], dim=-1)

    def _build_hero_edges(self, hero_x: torch.Tensor, edges_cl: torch.Tensor) -> torch.Tensor:
        """Compute T_180-invariant geometric hero-hero edges on-the-fly and concat edges_cl."""
        pos = hero_x[:, :, [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]]  # (N, 10, 2)
        vel = hero_x[:, :, [HERO_INDEX["vel_x"], HERO_INDEX["vel_y"]]]  # (N, 10, 2)
        delta = pos.unsqueeze(1) - pos.unsqueeze(2)  # (N, 10, 10, 2): pos_j - pos_i
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True)  # (N, 10, 10, 1)
        rbf1 = torch.exp(-dist / 0.12)
        rbf2 = torch.exp(-dist / 0.35)

        v_norm = torch.linalg.norm(vel, dim=-1, keepdim=True).unsqueeze(2).clamp(min=1e-4)
        d_norm = dist.clamp(min=1e-4)
        cos_align = (vel.unsqueeze(2) * delta).sum(dim=-1, keepdim=True) / (v_norm * d_norm)

        signs = self._signs(hero_x.dtype)
        same_team = (signs[:, None] * signs[None, :] > 0.0).to(hero_x.dtype)
        same_team = same_team[None, :, :, None].expand(hero_x.shape[0], 10, 10, 1)

        return torch.cat([same_team, dist, rbf1, rbf2, cos_align, edges_cl], dim=-1)

    def _build_map_features(
        self, hero_x: torch.Tensor, map_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build side-invariant map tokens and hero-relative map edge features."""
        # Map invariant features: (N, K, len(_MAP_INV_INDICES) + 4)
        inv_cols = map_x[:, :, list(_MAP_INV_INDICES)]
        abs_side = map_x[:, :, MAP_INDEX["side"] : MAP_INDEX["side"] + 1].abs()
        m_pos = map_x[:, :, [MAP_INDEX["pos_x"], MAP_INDEX["pos_y"]]]
        m_rad = torch.linalg.norm(m_pos, dim=-1, keepdim=True)
        m_river_abs = (m_pos[..., 0:1] + m_pos[..., 1:2]).abs() / math.sqrt(2.0)
        m_wbal_abs = map_x[
            :, :, MAP_INDEX["wave_balance_signed"] : MAP_INDEX["wave_balance_signed"] + 1
        ].abs()
        map_feat = torch.cat([inv_cols, abs_side, m_rad, m_river_abs, m_wbal_abs], dim=-1)

        # Hero-to-Map relative features (N, 10, K, 5) — exact T_180 invariant per hero
        signs = self._signs(hero_x.dtype)  # (10,)
        h_pos = hero_x[:, :, [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]]  # (N, 10, 2)
        dist = torch.linalg.norm(m_pos.unsqueeze(1) - h_pos.unsqueeze(2), dim=-1, keepdim=True)
        rbf = torch.exp(-dist / 0.20)
        rel_side = (
            signs[None, :, None, None]
            * map_x[:, None, :, MAP_INDEX["side"] : MAP_INDEX["side"] + 1]
        )
        rel_dot = (h_pos.unsqueeze(2) * m_pos.unsqueeze(1)).sum(dim=-1, keepdim=True)
        rel_wbal = (
            signs[None, :, None, None]
            * map_x[
                :, None, :, MAP_INDEX["wave_balance_signed"] : MAP_INDEX["wave_balance_signed"] + 1
            ]
        )
        map_rel = torch.cat([dist, rbf, rel_side, rel_dot, rel_wbal], dim=-1)
        return map_feat, map_rel

    def forward_decomposed(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
        hero_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (f_frame, f_sym, f_diff) for flattened frame batch (N, ...)."""
        h_in = self._canonicalize_hero_and_global(hero_x, global_x)
        h = self.hero_in(h_in)  # (N, 10, D)

        if self.hero_film is not None and hero_ids is not None:
            film = self.hero_film(hero_ids.clamp(0, self.cfg.hero_vocab_size - 1))
            gamma, beta = film.chunk(2, dim=-1)
            if self.training and self.cfg.hero_dropout_p > 0.0:
                keep = (
                    torch.rand((hero_x.shape[0], 10, 1), device=hero_x.device)
                    >= self.cfg.hero_dropout_p
                ).to(h.dtype)
                gamma = gamma * keep
                beta = beta * keep
            h = (1.0 + gamma) * h + beta

        edge_feat = self._build_hero_edges(hero_x, edges_cl)
        map_feat, map_rel = self._build_map_features(hero_x, map_x)
        m_tok = self.map_in(map_feat)  # (N, K, D)

        for blk in self.blocks:
            h = blk(h, edge_feat, m_tok, map_rel, map_mask)

        r_rad = self.team_pma(h[:, :5, :])  # (N, D)
        r_dir = self.team_pma(h[:, 5:, :])  # (N, D)

        f_sym = self.sym_norm(0.5 * (r_rad + r_dir))
        # Exact antisymmetry: f_diff(-x) == -f_diff(x) (no bias in normalization)
        raw_diff = r_rad - r_dir
        f_diff = raw_diff / (raw_diff.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-5)

        # Side-invariant map mean pooling + side-invariant global summary
        m_weight = map_mask.to(m_tok.dtype).unsqueeze(-1)
        r_map = (m_tok * m_weight).sum(dim=1) / m_weight.sum(dim=1).clamp(min=1.0)
        g_inv_parts = [global_x[:, list(_GLOBAL_INV_INDICES)]]
        for idx_r, idx_d in GLOBAL_SWAP_PAIRS:
            g_inv_parts.append(
                0.5 * (global_x[:, idx_r : idx_r + 1] + global_x[:, idx_d : idx_d + 1])
            )
        g_sym = self.g_inv_proj(torch.cat(g_inv_parts, dim=-1))

        f_frame = self.frame_out(torch.cat([f_sym, f_diff, r_map, g_sym], dim=-1))
        return f_frame, f_sym, f_diff

    @override
    def forward(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
        hero_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        f_frame, _, _ = self.forward_decomposed(
            hero_x, map_x, map_mask, edges_cl, global_x, hero_ids=hero_ids
        )
        return f_frame


@final
class RoPETransformerBlock(nn.Module):
    """Pre-LN Transformer block with RoPE and PyTorch native SDPA."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.ffn = SwiGLUFFN(dim, dropout=dropout)

    @override
    def forward(
        self,
        x: torch.Tensor,
        *,
        is_causal: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        nh = self.num_heads
        hd = self.head_dim

        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = _apply_rope(q.view(bsz, seq_len, nh, hd).transpose(1, 2))
        k = _apply_rope(k.view(bsz, seq_len, nh, hd).transpose(1, 2))
        v = v.view(bsz, seq_len, nh, hd).transpose(1, 2)

        attn_mask: torch.Tensor | None = None
        if key_padding_mask is not None:
            # key_padding_mask: True where valid, False where padded
            attn_mask = key_padding_mask[:, None, None, :]
            if is_causal:
                causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device).tril()
                attn_mask = attn_mask & causal[None, None, :, :]
                is_causal = False

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.drop.p if self.training else 0.0,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.drop(self.proj(out))
        return self.ffn(x)


@final
class SegmentEncoder(nn.Module):
    """Level 1: 1D ConvStem + RoPE Temporal Transformer + Attentive Pooling."""

    def __init__(self, cfg: MOBA2VecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.d_frame, cfg.d_seg)
        self.conv = nn.Conv1d(cfg.d_seg, cfg.d_seg, kernel_size=3, padding=0)
        self.conv_norm = nn.LayerNorm(cfg.d_seg)
        self.blocks = nn.ModuleList(
            [
                RoPETransformerBlock(cfg.d_seg, cfg.l1_heads, cfg.dropout)
                for _ in range(cfg.l1_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(cfg.d_seg)

        # Attentive pooling to segment Play Embedding z_k
        self.pool_w = nn.Linear(cfg.d_seg, cfg.d_seg // 2)
        self.pool_q = nn.Linear(cfg.d_seg // 2, 1, bias=False)

    def encode_sequence(
        self,
        frames: torch.Tensor,
        *,
        causal: bool = False,
        visible_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode (B, W, d_frame) -> (B, W, d_seg) preserving strict causality if causal=True."""
        x = self.in_proj(frames)
        # Conv1d residual: left-only padding for causal mode, symmetric padding otherwise
        x_t = x.transpose(1, 2)
        if causal:
            c_out = self.conv(F.pad(x_t, (2, 0))).transpose(1, 2)
        else:
            c_out = self.conv(F.pad(x_t, (1, 1))).transpose(1, 2)
        x = self.conv_norm(x + F.silu(c_out))

        for blk in self.blocks:
            x = blk(x, is_causal=causal, key_padding_mask=visible_mask)
        return self.out_norm(x)

    def pool_segment(
        self, seq: torch.Tensor, *, visible_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Pool (B, W, d_seg) -> (B, d_seg) via attentive pooling."""
        scores = self.pool_q(torch.tanh(self.pool_w(seq))).squeeze(-1)  # (B, W)
        if visible_mask is not None:
            scores = scores.masked_fill(~visible_mask, -1e4)
        weights = F.softmax(scores, dim=-1)
        return torch.sum(seq * weights.unsqueeze(-1), dim=1)

    @override
    def forward(
        self,
        frames: torch.Tensor,
        *,
        causal: bool = False,
        visible_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.encode_sequence(frames, causal=causal, visible_mask=visible_mask)
        z_k = seq[:, -1, :] if causal else self.pool_segment(seq, visible_mask=visible_mask)
        return z_k, seq


@final
class LatentJEPAPredictor(nn.Module):
    """Lightweight Transformer predictor for ST-JEPA masked latent forecasting."""

    def __init__(self, dim: int, num_layers: int = 2, num_heads: int = 4) -> None:
        super().__init__()
        pred_dim = dim // 2
        self.in_proj = nn.Linear(dim, pred_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [RoPETransformerBlock(pred_dim, num_heads, dropout=0.0) for _ in range(num_layers)]
        )
        self.out_proj = nn.Sequential(nn.LayerNorm(pred_dim), nn.Linear(pred_dim, dim))

    @override
    def forward(self, context_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Predict masked positions (mask=True) from visible context tokens (mask=False)."""
        bsz, seq_len, _ = context_seq.shape
        h = self.in_proj(context_seq)
        m_tok = self.mask_token.expand(bsz, seq_len, -1)
        h = torch.where(mask.unsqueeze(-1), m_tok, h)
        for blk in self.blocks:
            h = blk(h, is_causal=False)
        return self.out_proj(h)


@final
class MatchEncoder(nn.Module):
    """Level 2: Match Transformer with dual time encoding and Multi-Query Pooling (Q=4)."""

    def __init__(self, cfg: MOBA2VecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_match
        self.in_proj = nn.Linear(cfg.d_seg, d)
        # Dual time encoding: 4 Fourier features (abs time) + 1 relative progress t_k / T
        self.time_mlp = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(
            [RoPETransformerBlock(d, cfg.l2_heads, cfg.dropout) for _ in range(cfg.l2_layers)]
        )
        self.out_norm = nn.LayerNorm(d)

        # Multi-Query Attention Pooling (Q=4)
        self.queries = nn.Parameter(torch.randn(1, cfg.match_queries, d) * 0.02)
        self.q_proj = nn.Linear(d, d)
        self.kv_proj = nn.Linear(d, 2 * d)
        self.out_proj = nn.Sequential(
            nn.Linear(cfg.match_queries * d, d),
            nn.LayerNorm(d),
        )
        self.predictor = LatentJEPAPredictor(d, num_layers=cfg.predictor_layers, num_heads=4)
        self.proj_head = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, cfg.proj_dim),
        )

    def _encode_time(self, seg_times_s: torch.Tensor, durations_s: torch.Tensor) -> torch.Tensor:
        # seg_times_s: (B, M), durations_s: (B,)
        t_norm = seg_times_s / 1800.0
        rel = seg_times_s / durations_s.unsqueeze(1).clamp(min=1.0)
        feats = torch.stack(
            [
                torch.sin(math.pi * t_norm),
                torch.cos(math.pi * t_norm),
                torch.sin(2.0 * math.pi * t_norm),
                torch.cos(2.0 * math.pi * t_norm),
                rel.clamp(0.0, 1.5),
            ],
            dim=-1,
        )
        return self.time_mlp(feats)

    @override
    def forward(
        self,
        seg_embs: torch.Tensor,
        seg_times_s: torch.Tensor,
        durations_s: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (match_emb Z_m, contextualized_traj Z_tilde, attention_saliency beta_bar)."""
        bsz = seg_embs.shape[0]
        d = self.cfg.d_match
        x = self.in_proj(seg_embs) + self._encode_time(seg_times_s, durations_s)
        for blk in self.blocks:
            x = blk(x, is_causal=False, key_padding_mask=valid_mask)
        traj = self.out_norm(x)  # (B, M, D)

        q = self.q_proj(self.queries.expand(bsz, -1, -1))  # (B, Q, D)
        k, v = self.kv_proj(traj).chunk(2, dim=-1)  # (B, M, D)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(d))  # (B, Q, M)
        logits = logits.masked_fill(~valid_mask[:, None, :], -1e4)
        attn = F.softmax(logits, dim=-1)  # (B, Q, M)
        pooled = torch.matmul(attn, v).reshape(bsz, self.cfg.match_queries * d)
        z_match = self.out_proj(pooled)
        saliency = attn.mean(dim=1)  # (B, M)
        return z_match, traj, saliency


@final
class MOBA2VecStage1(nn.Module):
    """Combined Level-0 + Level-1 SSL backbone with ST-JEPA predictor and InfoNCE projector."""

    def __init__(self, cfg: MOBA2VecConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.frame_encoder = FrameEncoder(cfg)
        self.segment_encoder = SegmentEncoder(cfg)
        self.jepa_predictor = LatentJEPAPredictor(
            cfg.d_seg, num_layers=cfg.predictor_layers, num_heads=4
        )
        self.proj_head = nn.Sequential(
            nn.Linear(cfg.d_seg, cfg.d_seg),
            nn.LayerNorm(cfg.d_seg),
            nn.SiLU(),
            nn.Linear(cfg.d_seg, cfg.proj_dim),
        )
        # Optional S_5 x S_5-invariant state & dynamics reconstruction head (157d)
        self.state_recon_head: nn.Module | None = (
            nn.Sequential(
                nn.LayerNorm(cfg.d_seg),
                nn.Linear(cfg.d_seg, GLOBAL_DIM + 2 * HERO_DIM + 5),
            )
            if cfg.use_state_recon
            else None
        )

    @staticmethod
    def build_state_recon_target(
        hero_x: torch.Tensor,
        map_mask: torch.Tensor,
        global_x: torch.Tensor,
    ) -> torch.Tensor:
        """Build S_5 x S_5-invariant per-frame state target (B, W, 157)."""
        rad_mean = hero_x[:, :, :5, :].mean(dim=2)
        dir_mean = hero_x[:, :, 5:, :].mean(dim=2)
        pos_idx = [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]
        rad_std = hero_x[:, :, :5, pos_idx].std(dim=2, unbiased=False)
        dir_std = hero_x[:, :, 5:, pos_idx].std(dim=2, unbiased=False)
        map_frac = map_mask.to(hero_x.dtype).mean(dim=2, keepdim=True)
        return torch.cat([global_x, rad_mean, dir_mean, rad_std, dir_std, map_frac], dim=-1)

    def encode_frames(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
        hero_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode (B, W, ...) windows into (B, W, d_frame)."""
        bsz, win_s = hero_x.shape[0], hero_x.shape[1]
        n = bsz * win_s
        h_ids = hero_ids.reshape(n, 10) if hero_ids is not None else None
        frames = self.frame_encoder(
            hero_x.reshape(n, 10, HERO_DIM),
            map_x.reshape(n, map_x.shape[2], MAP_TOKEN_DIM),
            map_mask.reshape(n, map_mask.shape[2]),
            edges_cl.reshape(n, 10, 10, EDGE_CL_DIM),
            global_x.reshape(n, GLOBAL_DIM),
            hero_ids=h_ids,
        )
        return frames.reshape(bsz, win_s, self.cfg.d_frame)

    @override
    def forward(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
        *,
        causal: bool = False,
        visible_mask: torch.Tensor | None = None,
        hero_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (play_emb z_k, projected q_k, temporal_seq U_k)."""
        frames = self.encode_frames(hero_x, map_x, map_mask, edges_cl, global_x, hero_ids=hero_ids)
        z_k, seq = self.segment_encoder(frames, causal=causal, visible_mask=visible_mask)
        q_k = self.proj_head(z_k)
        return z_k, q_k, seq


def count_parameters(module: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
