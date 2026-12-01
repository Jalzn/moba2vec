"""Stage 3 MOBA2Vec v4: End-to-End Exact (S_5 x S_5) x| Z_2 Equivariant Architecture.

Guarantees by algebraic construction (verified to < 1e-5 in fp32 in CI):
- Exact S_5 x S_5 permutation invariance on all frame and segment representations.
- Exact end-to-end Z_2 (T_180) equivariance all the way through Level-1 to final z_s:
      z_sym(T_swap(X))  == +z_sym(X)   (both causal=False and causal=True)
      z_diff(T_swap(X)) == -z_diff(X)  (both causal=False and causal=True)
      r_own(T_swap(X))  ==  r_dir(X)   (pure own-team frame summary for B3)
- Exact online causality (== 0.0 future leakage) when causal=True.
- Exact zero Conv1d boundary leakage (== 0.0) when visible_mask masks frames in ST-JEPA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast, final, override

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from moba2vec.model import RoPETransformerBlock, SwiGLUFFN
from moba2vec.schema import (
    EDGE_CL_DIM,
    GLOBAL_DIM_V2,
    GLOBAL_INDEX,
    GLOBAL_SIGN_FLIP_INDICES,
    GLOBAL_SIGN_FLIP_INDICES_V2,
    GLOBAL_SWAP_PAIRS,
    GLOBAL_SWAP_PAIRS_V2,
    HERO_DIM_V2,
    HERO_INDEX,
    HERO_INDEX_V2,
    HERO_SIGN_FLIP_INDICES,
    HERO_SIGN_FLIP_INDICES_V2,
    MAP_DIM_V2,
    MAP_INDEX,
    MAP_SIGN_FLIP_INDICES,
    MAP_SIGN_FLIP_INDICES_V2,
    MAP_TOKEN_TYPES,
    MAP_TYPE_INDEX,
    MAX_MAP_TOKENS_V2,
    SCHEMA_VERSION_V2,
    get_schema_dims,
    infer_schema_version,
)

# Key hero channels for S_5 x S_5-invariant order-statistic state reconstruction (v1 & v2).
_RECON_HERO_NAMES_V1: tuple[str, ...] = (
    "hp_frac",
    "mana_frac",
    "dist_enemy_base",
    "cl_dmg_dealt_heroes",
    "cl_dmg_taken_heroes",
    "cc_stun",
    "is_alive",
    "asinh_net_worth",
    "buyback_ready",
    "is_teleport_jump",
)
_RECON_HERO_NAMES_V2: tuple[str, ...] = _RECON_HERO_NAMES_V1 + (
    "buyback_affordable",
    "mod_teleporting",
)
_RECON_HERO_IDX_V1: tuple[int, ...] = tuple(HERO_INDEX[n] for n in _RECON_HERO_NAMES_V1)
_RECON_HERO_IDX_V2: tuple[int, ...] = tuple(HERO_INDEX_V2[n] for n in _RECON_HERO_NAMES_V2)

_WAVE_TOP_ID: int = MAP_TYPE_INDEX["wave_top"]
_WAVE_MID_ID: int = MAP_TYPE_INDEX["wave_mid"]
_WAVE_BOT_ID: int = MAP_TYPE_INDEX["wave_bot"]
_NUM_MAP_TYPES: int = len(MAP_TOKEN_TYPES)
_MAP_TYPED_RECON_DIM: int = 14
_FUTURE_EXTRA_DIM: int = 4


def get_v4_recon_dim(schema_version: int) -> int:
    """Return exact dimensionality of build_v4_state_recon_target for schema v1 or v2."""
    _, _, global_dim, _ = get_schema_dims(schema_version)
    n_hero_key = (
        len(_RECON_HERO_IDX_V2) if schema_version == SCHEMA_VERSION_V2 else len(_RECON_HERO_IDX_V1)
    )
    # global_dim + 2 teams * (3 order stats [mean,min,max] * n_hero_key + 4 xy mean/std) + 14 map
    return global_dim + 2 * (3 * n_hero_key + 4) + _MAP_TYPED_RECON_DIM


@dataclass(frozen=True)
class MOBA2VecV4Config:
    """Architecture hyperparameters for Stage 3 MOBA2Vec v4 (Schema v2 defaults)."""

    # Input tensor schema (defaults to Schema v2: 80/16/32/80)
    hero_dim: int = HERO_DIM_V2
    map_dim: int = MAP_DIM_V2
    global_dim: int = GLOBAL_DIM_V2
    max_map_tokens: int = MAX_MAP_TOKENS_V2
    # Level 0 — Equivariant Relational Frame Encoder
    d_frame: int = 256
    l0_layers: int = 3
    # Level 1 — End-to-End Z_2-Equivariant Segment Encoder
    d_seg_sym: int = 256
    d_seg_diff: int = 256
    l1_layers: int = 4
    num_heads: int = 8
    # SSL Heads
    predictor_layers: int = 2
    predictor_heads: int = 4
    n_prototypes: int = 256
    proto_hidden_dim: int = 512
    proto_bottleneck_dim: int = 128
    horizons_s: tuple[int, ...] = (10, 30, 60)
    recon_dim: int | None = None
    dropout: float = 0.0
    grad_checkpointing: bool = False

    @property
    def d_seg(self) -> int:
        return self.d_seg_sym + self.d_seg_diff

    @property
    def schema_version(self) -> int:
        return infer_schema_version(self.hero_dim, self.map_dim, self.global_dim)

    @property
    def effective_recon_dim(self) -> int:
        if self.recon_dim is not None:
            return self.recon_dim
        return get_v4_recon_dim(self.schema_version)

    @property
    def future_delta_dim(self) -> int:
        return self.global_dim + _FUTURE_EXTRA_DIM

    @classmethod
    def tiny(cls, *, schema_version: int = SCHEMA_VERSION_V2) -> MOBA2VecV4Config:
        """Compact configuration for fast CPU unit tests."""
        h_dim, m_dim, g_dim, m_toks = get_schema_dims(schema_version)
        return cls(
            hero_dim=h_dim,
            map_dim=m_dim,
            global_dim=g_dim,
            max_map_tokens=m_toks,
            d_frame=64,
            l0_layers=2,
            d_seg_sym=48,
            d_seg_diff=48,
            l1_layers=2,
            num_heads=4,
            predictor_layers=1,
            predictor_heads=4,
            n_prototypes=32,
            proto_hidden_dim=64,
            proto_bottleneck_dim=32,
            horizons_s=(10, 30, 60),
            dropout=0.0,
        )


@final
class RMSNorm(nn.Module):
    """Shift-free soft-floored RMSNorm preserving exact odd parity: RMSNorm(-x) == -RMSNorm(x).

    Using denominator (rms + floor) with floor=1.0 acts as identity for small odd signals,
    caps large signals smoothly at O(1), preserves lead magnitude through Level-1, and
    prevents 1e-7 fp32 rounding residuals on symmetric frames from amplifying across layers.
    """

    def __init__(self, dim: int, eps: float = 1e-6, floor: float = 1.0) -> None:
        super().__init__()
        self.eps = float(eps)
        self.floor = float(floor)
        self.weight = nn.Parameter(torch.ones(dim))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f / (rms + self.floor)).to(dtype=x.dtype) * self.weight


def _apply_rope_v4(x: torch.Tensor) -> torch.Tensor:
    """Apply bias-free linear Rotary Positional Embeddings to (B, H, T, Dh)."""
    seq_len = x.shape[2]
    head_dim = x.shape[3]
    half = head_dim // 2
    device = x.device
    dtype = x.dtype

    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half))
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype)[None, None, :, :]

    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if head_dim > 2 * half:
        return torch.cat([rot, x[..., 2 * half :]], dim=-1)
    return rot


@final
class _DualTeamPMAV4(nn.Module):
    """Exact S_5-invariant Pooling by Multihead Attention shared across Radiant & Dire."""

    def __init__(self, dim: int, num_heads: int, num_seeds: int = 4) -> None:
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
class _BidirectionalRelationalBlockV4(nn.Module):
    """One Level-0 v4 block: Hero<->Hero, Hero<-Map (logit+val), and Z_2-exact Map<-Hero."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        hero_edge_dim: int,
        map_rel_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 1. Edge-biased Hero <-> Hero self-attention (memory-efficient linear edge value)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.edge_bias = nn.Sequential(
            nn.Linear(hero_edge_dim, num_heads * 2),
            nn.SiLU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        self.edge_val = nn.Linear(hero_edge_dim, dim, bias=False)
        self.proj1 = nn.Linear(dim, dim)

        # 2. Hero <- Map cross-attention (both logit bias AND value-side map_rel_val)
        self.norm2_q = nn.LayerNorm(dim)
        self.norm2_kv = nn.LayerNorm(dim)
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(dim, 2 * dim)
        self.map_rel_bias = nn.Sequential(
            nn.Linear(map_rel_dim, num_heads * 2),
            nn.SiLU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        self.map_rel_val = nn.Linear(map_rel_dim, dim, bias=False)
        self.proj2 = nn.Linear(dim, dim)

        # 3. Map <- Hero reverse cross-attention (map tokens see all 10 heroes with own/enemy sign)
        rev_edge_dim = map_rel_dim + 1  # +1 for is_hero_own_team (+1 own, -1 enemy)
        self.norm3_q = nn.LayerNorm(dim)
        self.norm3_kv = nn.LayerNorm(dim)
        self.rev_q = nn.Linear(dim, dim)
        self.rev_kv = nn.Linear(dim, 2 * dim)
        self.rev_rel_bias = nn.Sequential(
            nn.Linear(rev_edge_dim, num_heads * 2),
            nn.SiLU(),
            nn.Linear(num_heads * 2, num_heads),
        )
        self.rev_rel_val = nn.Linear(rev_edge_dim, dim, bias=False)
        self.proj3 = nn.Linear(dim, dim)
        self.map_ffn = SwiGLUFFN(dim, hidden_mult=2.0, dropout=dropout)

        # 4. Hero FFN
        self.hero_ffn = SwiGLUFFN(dim, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def _hero_from_map_team(
        self,
        h_team: torch.Tensor,  # (N, 5, D)
        m_team: torch.Tensor,  # (N, K, D)
        rel_team: torch.Tensor,  # (N, 5, K, R)
        safe_mask: torch.Tensor,  # (N, K)
        has_any_map: torch.Tensor,  # (N, 1)
    ) -> torch.Tensor:
        n_batch, n_h, dim = h_team.shape
        n_map = m_team.shape[1]
        nh = self.num_heads
        hd = self.head_dim

        q2 = self.cross_q(self.norm2_q(h_team)).view(n_batch, n_h, nh, hd).transpose(1, 2)
        k2, v2 = self.cross_kv(self.norm2_kv(m_team)).chunk(2, dim=-1)
        k2 = k2.view(n_batch, n_map, nh, hd).transpose(1, 2)
        v2 = v2.view(n_batch, n_map, nh, hd).transpose(1, 2)

        c_logits = torch.matmul(q2, k2.transpose(-2, -1)) / math.sqrt(float(hd))
        c_bias = self.map_rel_bias(rel_team).permute(0, 3, 1, 2)  # (N, H, 5, K)
        c_logits = (c_logits + c_bias).masked_fill(~safe_mask[:, None, None, :], -1e4)
        c_attn = self.drop(F.softmax(c_logits, dim=-1))

        # Exact linear value injection without materializing (N, H, 5, K, Dh):
        # sum_k attn[i,k] * (rel[i,k] @ W_h) == (sum_k attn[i,k] * rel[i,k]) @ W_h
        c_dtype = c_attn.dtype
        w_rel = self.map_rel_val.weight.to(dtype=c_dtype).view(nh, hd, -1)  # (H, Dh, R)
        rel_weighted = torch.einsum(
            "nhik,nikr->nhir", c_attn, rel_team.to(dtype=c_dtype)
        )  # (N, H, 5, R)
        val_rel = torch.einsum("nhir,hdr->nhid", rel_weighted, w_rel)  # (N, H, 5, Dh)

        out = (torch.matmul(c_attn, v2.to(dtype=c_dtype)) + val_rel).transpose(1, 2).contiguous()
        out = out.view(n_batch, n_h, dim) * has_any_map.to(dtype=c_dtype).unsqueeze(-1)
        return self.drop(self.proj2(out))

    def _map_from_hero_perspective(
        self,
        m_team: torch.Tensor,  # (N, K, D)
        k_all: torch.Tensor,  # (N, H, 10, Dh)
        v_all: torch.Tensor,  # (N, H, 10, Dh)
        rev_rel: torch.Tensor,  # (N, K, 10, R+1)
        map_mask_f: torch.Tensor,  # (N, K, 1)
    ) -> torch.Tensor:
        n_batch, n_map, dim = m_team.shape
        nh = self.num_heads
        hd = self.head_dim

        q3 = self.rev_q(self.norm3_q(m_team)).view(n_batch, n_map, nh, hd).transpose(1, 2)
        r_logits = torch.matmul(q3, k_all.transpose(-2, -1)) / math.sqrt(float(hd))  # (N,H,K,10)
        r_bias = self.rev_rel_bias(rev_rel).permute(0, 3, 1, 2)  # (N, H, K, 10)
        r_attn = self.drop(F.softmax(r_logits + r_bias, dim=-1))

        r_dtype = r_attn.dtype
        w_rev = self.rev_rel_val.weight.to(dtype=r_dtype).view(nh, hd, -1)  # (H, Dh, R+1)
        rel_w = torch.einsum("nhkj,nkjr->nhkr", r_attn, rev_rel.to(dtype=r_dtype))
        val_rel = torch.einsum("nhkr,hdr->nhkd", rel_w, w_rev)

        out = (torch.matmul(r_attn, v_all.to(dtype=r_dtype)) + val_rel).transpose(1, 2).contiguous()
        out = out.view(n_batch, n_map, dim)
        m_updated = m_team + self.drop(self.proj3(out))
        m_updated = self.map_ffn(m_updated)
        return m_updated * map_mask_f.to(dtype=m_updated.dtype)

    @override
    def forward(
        self,
        h: torch.Tensor,  # (N, 10, D)
        edge_feat: torch.Tensor,  # (N, 10, 10, E)
        m_rad: torch.Tensor,  # (N, K, D)
        m_dir: torch.Tensor,  # (N, K, D)
        map_rel: torch.Tensor,  # (N, 10, K, R)
        map_mask: torch.Tensor,  # (N, K) bool
        hero_own_rad: torch.Tensor,  # (1, 1, 10, 1): +1 for 0..4, -1 for 5..9
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_batch, n_heroes, dim = h.shape
        nh = self.num_heads
        hd = self.head_dim

        # 1. Edge-biased Hero <-> Hero self-attention
        h_norm = self.norm1(h)
        q, k, v = self.qkv(h_norm).chunk(3, dim=-1)
        q = q.view(n_batch, n_heroes, nh, hd).transpose(1, 2)
        k = k.view(n_batch, n_heroes, nh, hd).transpose(1, 2)
        v = v.view(n_batch, n_heroes, nh, hd).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(hd))
        bias = self.edge_bias(edge_feat).permute(0, 3, 1, 2)
        attn = self.drop(F.softmax(logits + bias, dim=-1))

        a_dtype = attn.dtype
        w_ev = self.edge_val.weight.to(dtype=a_dtype).view(nh, hd, -1)  # (H, Dh, E)
        ev_weighted = torch.einsum("nhij,nije->nhie", attn, edge_feat.to(dtype=a_dtype))
        val_ev = torch.einsum("nhie,hde->nhid", ev_weighted, w_ev)
        out1 = (torch.matmul(attn, v.to(dtype=a_dtype)) + val_ev).transpose(1, 2).contiguous()
        h = h + self.drop(self.proj1(out1.view(n_batch, n_heroes, dim)))

        # 2. Hero <- Map cross-attention (team-paired map perspectives preserve exact Z_2)
        has_any_map = map_mask.any(dim=-1, keepdim=True)  # (N, 1)
        safe_mask = map_mask.clone()
        safe_mask[~has_any_map.squeeze(-1), 0] = True

        dh_rad = self._hero_from_map_team(
            h[:, :5, :], m_rad, map_rel[:, :5, :, :], safe_mask, has_any_map
        )
        dh_dir = self._hero_from_map_team(
            h[:, 5:, :], m_dir, map_rel[:, 5:, :, :], safe_mask, has_any_map
        )
        h = h + torch.cat([dh_rad, dh_dir], dim=1)

        # 3. Map <- Hero reverse cross-attention (exact Z_2 & S_5 x S_5)
        n_map = m_rad.shape[1]
        k_all, v_all = self.rev_kv(self.norm3_kv(h)).chunk(2, dim=-1)
        k_all = k_all.view(n_batch, n_heroes, nh, hd).transpose(1, 2)
        v_all = v_all.view(n_batch, n_heroes, nh, hd).transpose(1, 2)

        rel_kh = map_rel.transpose(1, 2)  # (N, K, 10, R)
        own_r = hero_own_rad.to(dtype=h.dtype).expand(n_batch, n_map, 10, 1)
        rev_rel_rad = torch.cat([rel_kh, own_r], dim=-1)
        rev_rel_dir = torch.cat([rel_kh, -own_r], dim=-1)
        map_mask_f = map_mask.to(dtype=h.dtype).unsqueeze(-1)

        m_rad = self._map_from_hero_perspective(m_rad, k_all, v_all, rev_rel_rad, map_mask_f)
        m_dir = self._map_from_hero_perspective(m_dir, k_all, v_all, rev_rel_dir, map_mask_f)

        # 4. Hero FFN
        h = self.hero_ffn(h)
        return h, m_rad, m_dir


@final
class _CategoryEntityPMA(nn.Module):
    """Category-Aware Entity-PMA over 4 groups: Objectives, Structures, Waves, Vision/Runes."""

    def __init__(self, dim: int, num_heads: int, num_groups: int = 4) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_groups = num_groups

        self.queries = nn.Parameter(torch.randn(1, num_groups, dim) * 0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(num_groups * dim, dim)

    @override
    def forward(self, m_tok: torch.Tensor, group_masks: torch.Tensor) -> torch.Tensor:
        """Pool m_tok (N, K, D) using category masks (N, 4, K) -> (N, D)."""
        n_batch, n_map, dim = m_tok.shape
        nh = self.num_heads
        hd = self.head_dim
        ng = self.num_groups

        q = self.q_proj(self.q_norm(self.queries.expand(n_batch, -1, -1)))
        k, v = self.kv_proj(self.kv_norm(m_tok)).chunk(2, dim=-1)
        q = q.view(n_batch, ng, nh, hd).transpose(1, 2)  # (N, H, 4, Dh)
        k = k.view(n_batch, n_map, nh, hd).transpose(1, 2)  # (N, H, K, Dh)
        v = v.view(n_batch, n_map, nh, hd).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(hd))  # (N, H, 4, K)
        has_group = group_masks.any(dim=-1, keepdim=True)  # (N, 4, 1)
        safe_mask = group_masks.clone()
        safe_mask[~has_group.squeeze(-1), 0] = True
        logits = logits.masked_fill(~safe_mask[:, None, :, :], -1e4)
        attn = F.softmax(logits, dim=-1)
        pooled = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n_batch, ng, dim)
        pooled = pooled * has_group.to(dtype=m_tok.dtype)
        return self.out_proj(pooled.reshape(n_batch, ng * dim))


@final
class FrameEncoderV4(nn.Module):
    """Level 0 v4: Exact S_5 x S_5 invariant & Z_2 equivariant bidirectional frame encoder.

    Outputs:
        f_sym:  (N, d_frame) strictly EVEN  (f_sym(T_swap(X))  == +f_sym(X))
        f_diff: (N, d_frame) strictly ODD   (f_diff(T_swap(X)) == -f_diff(X))
        r_own:  (N, d_frame) pure Radiant team state (r_own(T_swap(X)) == r_dir(X))
    """

    def __init__(self, cfg: MOBA2VecV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.grad_checkpointing: bool = cfg.grad_checkpointing
        d = cfg.d_frame
        is_v2 = cfg.schema_version == SCHEMA_VERSION_V2

        self._hero_sign_flip: tuple[int, ...] = (
            HERO_SIGN_FLIP_INDICES_V2 if is_v2 else HERO_SIGN_FLIP_INDICES
        )
        self._map_sign_flip: tuple[int, ...] = (
            MAP_SIGN_FLIP_INDICES_V2 if is_v2 else MAP_SIGN_FLIP_INDICES
        )
        self._global_sign_flip: tuple[int, ...] = (
            GLOBAL_SIGN_FLIP_INDICES_V2 if is_v2 else GLOBAL_SIGN_FLIP_INDICES
        )
        self._global_swap_pairs: tuple[tuple[int, int], ...] = (
            GLOBAL_SWAP_PAIRS_V2 if is_v2 else GLOBAL_SWAP_PAIRS
        )
        pair_flat = frozenset(idx for pair in self._global_swap_pairs for idx in pair)
        self._global_inv_idx: tuple[int, ...] = tuple(
            i
            for i in range(cfg.global_dim)
            if i not in self._global_sign_flip and i not in pair_flat
        )
        map_excluded = frozenset(self._map_sign_flip) | {MAP_INDEX["type_id_norm"]}
        self._map_inv_idx: tuple[int, ...] = tuple(
            i for i in range(cfg.map_dim) if i not in map_excluded
        )

        # Team-relative hero + global input
        self.hero_in = nn.Sequential(
            nn.Linear(cfg.hero_dim + cfg.global_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Learned map entity type embedding (side-lane wave_top/wave_bot merged for exact Z_2)
        self.map_type_emb = nn.Embedding(_NUM_MAP_TYPES, d)
        # Perspective-canonical map continuous features:
        # inv_cols + len(map_sign_flip) canonical signed cols + 5 invariant geo norms
        map_cont_dim = len(self._map_inv_idx) + len(self._map_sign_flip) + 5
        self.map_in = nn.Sequential(
            nn.Linear(map_cont_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Fine-grained hero-hero geometric edges (8) + combat-log edges (4) = 12
        hero_edge_dim = 8 + EDGE_CL_DIM
        # Hero-to-Map relative features: [dist, rbf_08, rbf_25, rel_side, rel_dot, rel_wbal] = 6
        map_rel_dim = 6
        self.blocks = nn.ModuleList(
            [
                _BidirectionalRelationalBlockV4(
                    d,
                    cfg.num_heads,
                    hero_edge_dim=hero_edge_dim,
                    map_rel_dim=map_rel_dim,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.l0_layers)
            ]
        )

        # 4-seed Dual-Team PMA + FFN -> pure own-team vectors (r_rad, r_dir)
        self.team_pma = _DualTeamPMAV4(d, cfg.num_heads, num_seeds=4)
        self.team_ffn = SwiGLUFFN(d, hidden_mult=2.0, dropout=cfg.dropout)

        # Category-Aware Directional Entity-PMA (Objectives, Structures, Waves, Vision/Runes)
        self.entity_pma = _CategoryEntityPMA(d, cfg.num_heads, num_groups=4)

        # Direct global even & odd (bias-free) projections
        g_even_dim = len(self._global_inv_idx) + len(self._global_swap_pairs)
        g_odd_dim = len(self._global_sign_flip) + len(self._global_swap_pairs)
        self.g_sym_proj = nn.Sequential(
            nn.Linear(g_even_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.g_diff_proj = nn.Linear(g_odd_dim, d, bias=False)

        # Combine into exact EVEN (f_sym) and ODD (f_diff) frame streams
        # Even: [0.5*(r_rad+r_dir), r_map_sym, g_sym, log1p(diff_rms)] -> 3*d + 1
        self.sym_out = nn.Sequential(
            nn.Linear(3 * d + 1, d),
            nn.LayerNorm(d),
        )
        # Odd: [f_diff_hero, r_map_diff, g_diff] -> 3*d, strictly bias-free!
        self.diff_out = nn.Linear(3 * d, d, bias=False)

        side_signs = torch.tensor([-1.0] * 5 + [1.0] * 5, dtype=torch.float32)
        self.register_buffer("side_signs", side_signs, persistent=False)
        hero_own_rad = torch.tensor([1.0] * 5 + [-1.0] * 5, dtype=torch.float32).view(1, 1, 10, 1)
        self.register_buffer("hero_own_rad", hero_own_rad, persistent=False)

    def _signs(self, dtype: torch.dtype) -> torch.Tensor:
        return self.get_buffer("side_signs").to(dtype=dtype)

    def _canonicalize_hero_and_global(
        self, hero_x: torch.Tensor, global_x: torch.Tensor
    ) -> torch.Tensor:
        n_batch = hero_x.shape[0]
        signs = self._signs(hero_x.dtype)

        h_can = hero_x.clone()
        flip_idx = list(self._hero_sign_flip)
        h_can[:, :, flip_idx] = h_can[:, :, flip_idx] * signs[None, :, None]

        g_inv = global_x[:, list(self._global_inv_idx)].unsqueeze(1).expand(n_batch, 10, -1)
        g_signed = global_x[:, list(self._global_sign_flip)].unsqueeze(1) * (-signs[None, :, None])
        pair_chunks: list[torch.Tensor] = []
        for idx_r, idx_d in self._global_swap_pairs:
            gr = global_x[:, idx_r : idx_r + 1]
            gd = global_x[:, idx_d : idx_d + 1]
            own_r = torch.cat([gr, gd], dim=-1).unsqueeze(1).expand(n_batch, 5, 2)
            own_d = torch.cat([gd, gr], dim=-1).unsqueeze(1).expand(n_batch, 5, 2)
            pair_chunks.append(torch.cat([own_r, own_d], dim=1))

        g_hero = torch.cat([g_inv, g_signed, *pair_chunks], dim=-1)
        return torch.cat([h_can, g_hero], dim=-1)

    def _build_hero_edges(self, hero_x: torch.Tensor, edges_cl: torch.Tensor) -> torch.Tensor:
        pos = hero_x[:, :, [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]]  # (N, 10, 2)
        vel = hero_x[:, :, [HERO_INDEX["vel_x"], HERO_INDEX["vel_y"]]]  # (N, 10, 2)
        delta = pos.unsqueeze(1) - pos.unsqueeze(2)  # (N, 10, 10, 2): p_j - p_i
        dist = torch.linalg.norm(delta, dim=-1, keepdim=True)
        rbf_04 = torch.exp(-dist / 0.04)
        rbf_12 = torch.exp(-dist / 0.12)
        rbf_35 = torch.exp(-dist / 0.35)

        v_norm = torch.linalg.norm(vel, dim=-1, keepdim=True).unsqueeze(2).clamp(min=1e-4)
        d_norm = dist.clamp(min=1e-4)
        cos_align = (vel.unsqueeze(2) * delta).sum(dim=-1, keepdim=True) / (v_norm * d_norm)

        hp = hero_x[:, :, HERO_INDEX["hp_frac"] : HERO_INDEX["hp_frac"] + 1]  # (N, 10, 1)
        hp_diff = hp.unsqueeze(1) - hp.unsqueeze(2)  # hp_j - hp_i
        alive_j = (
            hero_x[:, :, HERO_INDEX["is_alive"] : HERO_INDEX["is_alive"] + 1]
            .unsqueeze(1)
            .expand(-1, 10, 10, 1)
        )

        signs = self._signs(hero_x.dtype)
        same_team = (signs[:, None] * signs[None, :] > 0.0).to(hero_x.dtype)
        same_team = same_team[None, :, :, None].expand(hero_x.shape[0], 10, 10, 1)

        return torch.cat(
            [same_team, dist, rbf_04, rbf_12, rbf_35, cos_align, hp_diff, alive_j, edges_cl],
            dim=-1,
        )

    def _build_map_inputs(
        self, hero_x: torch.Tensor, map_x: torch.Tensor, map_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build (m_rad, m_dir, map_rel, group_masks) preserving exact Z_2 symmetry."""
        # Canonicalize map token type IDs: map wave_bot (9) -> wave_top (7) (shared side-lane wave)
        raw_tid = torch.round(
            map_x[:, :, MAP_INDEX["type_id_norm"]] * float(_NUM_MAP_TYPES - 1)
        ).long()
        raw_tid = raw_tid.clamp(0, _NUM_MAP_TYPES - 1)
        canon_tid = torch.where(
            raw_tid == _WAVE_BOT_ID,
            torch.full_like(raw_tid, _WAVE_TOP_ID),
            raw_tid,
        )
        type_emb = self.map_type_emb(canon_tid)

        inv_cols = map_x[:, :, list(self._map_inv_idx)]
        signed_cols = map_x[:, :, list(self._map_sign_flip)]
        abs_side = map_x[:, :, MAP_INDEX["side"] : MAP_INDEX["side"] + 1].abs()
        m_pos = map_x[:, :, [MAP_INDEX["pos_x"], MAP_INDEX["pos_y"]]]
        m_rad_norm = torch.linalg.norm(m_pos, dim=-1, keepdim=True)
        m_river_abs = (m_pos[..., 0:1] + m_pos[..., 1:2]).abs() / math.sqrt(2.0)
        m_lane_abs = (m_pos[..., 0:1] - m_pos[..., 1:2]).abs() / math.sqrt(2.0)
        m_wbal_abs = map_x[
            :, :, MAP_INDEX["wave_balance_signed"] : MAP_INDEX["wave_balance_signed"] + 1
        ].abs()
        geo_inv = torch.cat([abs_side, m_rad_norm, m_river_abs, m_lane_abs, m_wbal_abs], dim=-1)

        # Radiant perspective (s = -1) vs Dire perspective (s = +1):
        # Under T_swap, signed_cols flip sign => in_rad(T_swap(X)) == in_dir(X) identically!
        in_rad = torch.cat([inv_cols, -signed_cols, geo_inv], dim=-1)
        in_dir = torch.cat([inv_cols, signed_cols, geo_inv], dim=-1)
        m_rad_base = self.map_in(in_rad)
        m_dir_base = self.map_in(in_dir)
        t_emb = type_emb.to(dtype=m_rad_base.dtype)
        mask_f = map_mask.to(dtype=m_rad_base.dtype).unsqueeze(-1)
        m_rad = (m_rad_base + t_emb) * mask_f
        m_dir = (m_dir_base + t_emb) * mask_f

        # Hero-to-Map relative features (N, 10, K, 6) — exact T_swap invariant per hero
        signs = self._signs(hero_x.dtype)
        h_pos = hero_x[:, :, [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]]
        dist = torch.linalg.norm(m_pos.unsqueeze(1) - h_pos.unsqueeze(2), dim=-1, keepdim=True)
        rbf_08 = torch.exp(-dist / 0.08)
        rbf_25 = torch.exp(-dist / 0.25)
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
        map_rel = torch.cat([dist, rbf_08, rbf_25, rel_side, rel_dot, rel_wbal], dim=-1)

        # 4 Z_2-invariant category masks: Objectives, Structures, Lane Waves, Vision/Runes/Centroids
        g_obj = map_mask & (map_x[:, :, MAP_INDEX["is_roshan"]] > 0.5)
        g_struct = map_mask & (map_x[:, :, MAP_INDEX["is_building"]] > 0.5)
        g_wave = map_mask & (map_x[:, :, MAP_INDEX["is_wave"]] > 0.5)
        g_other = map_mask & (~(g_obj | g_struct | g_wave))
        group_masks = torch.stack([g_obj, g_struct, g_wave, g_other], dim=1)  # (N, 4, K)

        return m_rad, m_dir, map_rel, group_masks

    def forward_with_teams(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (f_sym, f_diff, r_rad, r_dir) for flattened frame batch (N, ...)."""
        h = self.hero_in(self._canonicalize_hero_and_global(hero_x, global_x))
        edge_feat = self._build_hero_edges(hero_x, edges_cl)
        m_rad, m_dir, map_rel, group_masks = self._build_map_inputs(hero_x, map_x, map_mask)
        hero_own_rad = self.get_buffer("hero_own_rad")

        for blk in self.blocks:
            if self.training and self.grad_checkpointing:
                h, m_rad, m_dir = cast(
                    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                    checkpoint(
                        blk,
                        h,
                        edge_feat,
                        m_rad,
                        m_dir,
                        map_rel,
                        map_mask,
                        hero_own_rad,
                        use_reentrant=False,
                    ),
                )
            else:
                h, m_rad, m_dir = blk(h, edge_feat, m_rad, m_dir, map_rel, map_mask, hero_own_rad)

        r_rad = self.team_ffn(self.team_pma(h[:, :5, :]))
        r_dir = self.team_ffn(self.team_pma(h[:, 5:, :]))

        # Category-aware directional Entity-PMA
        r_map_rad = self.entity_pma(m_rad, group_masks)
        r_map_dir = self.entity_pma(m_dir, group_masks)
        r_map_sym = 0.5 * (r_map_rad + r_map_dir)
        r_map_diff = 0.5 * (r_map_rad - r_map_dir)

        # Magnitude-preserving hero diff + log1p(diff_rms) in even stream
        # Adding 1e-8 inside sqrt prevents 0 * inf = NaN gradients on exact symmetric frames.
        raw_diff = r_rad - r_dir
        diff_rms = (raw_diff.pow(2).mean(dim=-1, keepdim=True) + 1e-8).sqrt()
        f_diff_hero = raw_diff / (diff_rms + 1.0)
        log_diff_rms = torch.log1p(diff_rms)

        # Direct even & odd global residual projections
        g_even_parts = [global_x[:, list(self._global_inv_idx)]]
        g_odd_parts = [global_x[:, list(self._global_sign_flip)]]
        for idx_r, idx_d in self._global_swap_pairs:
            gr = global_x[:, idx_r : idx_r + 1]
            gd = global_x[:, idx_d : idx_d + 1]
            g_even_parts.append(0.5 * (gr + gd))
            g_odd_parts.append(gr - gd)
        g_sym = self.g_sym_proj(torch.cat(g_even_parts, dim=-1))
        g_diff = self.g_diff_proj(torch.cat(g_odd_parts, dim=-1))

        f_sym = self.sym_out(
            torch.cat([0.5 * (r_rad + r_dir), r_map_sym, g_sym, log_diff_rms], dim=-1)
        )
        f_diff = self.diff_out(torch.cat([f_diff_hero, r_map_diff, g_diff], dim=-1))
        return f_sym, f_diff, r_rad, r_dir

    def forward_decomposed(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (f_sym, f_diff, r_own) where r_own == r_rad (pure own-team representation)."""
        f_sym, f_diff, r_rad, _ = self.forward_with_teams(
            hero_x, map_x, map_mask, edges_cl, global_x
        )
        return f_sym, f_diff, r_rad

    @override
    def forward(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_decomposed(hero_x, map_x, map_mask, edges_cl, global_x)


@final
class EquivariantRoPEBlock(nn.Module):
    """Exact Z_2-Equivariant RoPE Transformer block over irreducible (u_sym, u_diff) streams."""

    def __init__(
        self,
        d_sym: int,
        d_diff: int,
        num_heads: int,
        *,
        hidden_mult: float = 2.667,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_sym % num_heads != 0 or d_diff % num_heads != 0:
            raise ValueError(
                f"d_sym ({d_sym}) and d_diff ({d_diff}) must divide num_heads ({num_heads})"
            )
        self.d_sym = d_sym
        self.d_diff = d_diff
        self.num_heads = num_heads
        self.hd_sym = d_sym // num_heads
        self.hd_diff = d_diff // num_heads

        # Attention norms & projections (strictly bias=False on odd path!)
        self.norm1_sym = nn.LayerNorm(d_sym)
        self.norm1_diff = RMSNorm(d_diff)
        self.qkv_sym = nn.Linear(d_sym, 3 * d_sym, bias=True)
        self.qkv_diff = nn.Linear(d_diff, 3 * d_diff, bias=False)
        self.proj_sym = nn.Linear(d_sym, d_sym, bias=True)
        self.proj_diff = nn.Linear(d_diff, d_diff, bias=False)

        # Equivariant Cross-Coupled FFN
        self.norm2_sym = nn.LayerNorm(d_sym)
        self.norm2_diff = RMSNorm(d_diff)
        h_sym = max(8, int(round(d_sym * hidden_mult / 8.0)) * 8)
        h_diff = max(8, int(round(d_diff * hidden_mult / 8.0)) * 8)

        # Even branch: SwiGLU(u_sym) + W_even_from_odd_sq(u_diff * u_diff)
        self.w_gate_up_sym = nn.Linear(d_sym, 2 * h_sym, bias=True)
        self.w_down_sym = nn.Linear(h_sym, d_sym, bias=True)
        self.w_even_from_odd_sq = nn.Linear(d_diff, d_sym, bias=True)

        # Odd branch: W_odd_out(silu(W_even_gate(u_sym)) * W_odd_in(u_diff)) (bias=False on odd!)
        self.w_even_gate = nn.Linear(d_sym, h_diff, bias=True)
        self.w_odd_in = nn.Linear(d_diff, h_diff, bias=False)
        self.w_odd_out = nn.Linear(h_diff, d_diff, bias=False)

        self.drop = nn.Dropout(dropout)

    @override
    def forward(
        self,
        u_sym: torch.Tensor,
        u_diff: torch.Tensor,
        *,
        is_causal: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = u_sym.shape
        nh = self.num_heads

        # 1. Z_2-invariant attention over even + odd RoPE queries/keys
        q_s, k_s, v_s = self.qkv_sym(self.norm1_sym(u_sym)).chunk(3, dim=-1)
        q_d, k_d, v_d = self.qkv_diff(self.norm1_diff(u_diff)).chunk(3, dim=-1)

        q_s = _apply_rope_v4(q_s.view(bsz, seq_len, nh, self.hd_sym).transpose(1, 2))
        k_s = _apply_rope_v4(k_s.view(bsz, seq_len, nh, self.hd_sym).transpose(1, 2))
        v_s = v_s.view(bsz, seq_len, nh, self.hd_sym).transpose(1, 2)

        q_d = _apply_rope_v4(q_d.view(bsz, seq_len, nh, self.hd_diff).transpose(1, 2))
        k_d = _apply_rope_v4(k_d.view(bsz, seq_len, nh, self.hd_diff).transpose(1, 2))
        v_d = v_d.view(bsz, seq_len, nh, self.hd_diff).transpose(1, 2)

        scale = math.sqrt(float(self.hd_sym + self.hd_diff))
        # (-q_d)(-k_d)^T == +q_d k_d^T => logits are strictly EVEN!
        logits = (
            torch.matmul(q_s, k_s.transpose(-2, -1)) + torch.matmul(q_d, k_d.transpose(-2, -1))
        ) / scale

        if is_causal:
            causal_mask = torch.ones(
                (seq_len, seq_len), dtype=torch.bool, device=u_sym.device
            ).tril()
            if key_padding_mask is not None:
                allow = causal_mask[None, None, :, :] & key_padding_mask[:, None, None, :]
            else:
                allow = causal_mask[None, None, :, :].expand(bsz, 1, seq_len, seq_len)
            logits = logits.masked_fill(~allow, -1e4)
        elif key_padding_mask is not None:
            logits = logits.masked_fill(~key_padding_mask[:, None, None, :], -1e4)

        attn = self.drop(F.softmax(logits, dim=-1))
        out_s = torch.matmul(attn, v_s).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_sym)
        out_d = torch.matmul(attn, v_d).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_diff)

        u_sym = u_sym + self.drop(self.proj_sym(out_s))
        u_diff = u_diff + self.drop(self.proj_diff(out_d))

        # 2. Equivariant Cross-Coupled FFN
        ns = self.norm2_sym(u_sym)
        nd = self.norm2_diff(u_diff)

        gate_s, up_s = self.w_gate_up_sym(ns).chunk(2, dim=-1)
        du_sym = self.w_down_sym(F.silu(gate_s) * up_s) + self.w_even_from_odd_sq(nd * nd)

        du_diff = self.w_odd_out(F.silu(self.w_even_gate(ns)) * self.w_odd_in(nd))

        u_sym = u_sym + self.drop(du_sym)
        u_diff = u_diff + self.drop(du_diff)
        return u_sym, u_diff


@final
class EquivariantSegmentEncoderV4(nn.Module):
    """Level 1 v4: End-to-End Z_2-Equivariant ConvStem + RoPE Transformer + Invariant PMA.

    Fixes both v3 Conv1d issues:
    1. Dedicated causal (pad=(2,0)) vs bidirectional (pad=(1,1)) Conv1d stems (odd stem bias=False).
    2. Zeroes masked positions BEFORE Conv1d whenever visible_mask is passed (0.0 boundary leak).
    """

    def __init__(self, cfg: MOBA2VecV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        d_s = cfg.d_seg_sym
        d_d = cfg.d_seg_diff

        self.in_sym = nn.Linear(cfg.d_frame, d_s, bias=True)
        self.in_diff = nn.Linear(cfg.d_frame, d_d, bias=False)

        # Dedicated causal vs bidirectional Conv1d stems
        self.conv_sym_bidir = nn.Conv1d(d_s, d_s, kernel_size=3, padding=0, bias=True)
        self.conv_sym_causal = nn.Conv1d(d_s, d_s, kernel_size=3, padding=0, bias=True)
        self.conv_diff_bidir = nn.Conv1d(d_d, d_d, kernel_size=3, padding=0, bias=False)
        self.conv_diff_causal = nn.Conv1d(d_d, d_d, kernel_size=3, padding=0, bias=False)
        self.conv_norm_sym = nn.LayerNorm(d_s)
        self.conv_norm_diff = RMSNorm(d_d)

        self.blocks = nn.ModuleList(
            [
                EquivariantRoPEBlock(d_s, d_d, cfg.num_heads, dropout=cfg.dropout)
                for _ in range(cfg.l1_layers)
            ]
        )
        self.out_norm_sym = nn.LayerNorm(d_s)
        self.out_norm_diff = RMSNorm(d_d)

        # Multi-Query Invariant PMA (Q=4) driven strictly by EVEN key features [u_sym, |u_diff|]
        self.pool_queries_count = 4
        d_pool = d_s
        self.pool_queries = nn.Parameter(torch.randn(1, self.pool_queries_count, d_pool) * 0.02)
        self.pool_k_proj = nn.Linear(d_s + d_d, d_pool, bias=True)
        self.pool_out_sym = nn.Linear(self.pool_queries_count * d_s, d_s, bias=True)
        self.pool_out_diff = nn.Linear(self.pool_queries_count * d_d, d_d, bias=False)

    def encode_sequence(
        self,
        f_sym: torch.Tensor,
        f_diff: torch.Tensor,
        *,
        causal: bool = False,
        visible_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode (B, W, d_frame) streams -> (u_sym, u_diff) with exact causality & zero leak."""
        u_s = self.in_sym(f_sym)
        u_d = self.in_diff(f_diff)

        # Zero masked positions BEFORE Conv1d so masked frames can never leak into neighbors!
        if visible_mask is not None:
            vm = visible_mask.unsqueeze(-1).to(dtype=u_s.dtype)
            u_s = u_s * vm
            u_d = u_d * vm

        if causal:
            c_s = self.conv_sym_causal(F.pad(u_s.transpose(1, 2), (2, 0))).transpose(1, 2)
            c_d = self.conv_diff_causal(F.pad(u_d.transpose(1, 2), (2, 0))).transpose(1, 2)
        else:
            c_s = self.conv_sym_bidir(F.pad(u_s.transpose(1, 2), (1, 1))).transpose(1, 2)
            c_d = self.conv_diff_bidir(F.pad(u_d.transpose(1, 2), (1, 1))).transpose(1, 2)

        # tanh is strictly odd: tanh(-x) == -tanh(x)
        u_s = self.conv_norm_sym(u_s + F.silu(c_s))
        u_d = self.conv_norm_diff(u_d + torch.tanh(c_d))

        if visible_mask is not None:
            vm = visible_mask.unsqueeze(-1).to(dtype=u_s.dtype)
            u_s = u_s * vm
            u_d = u_d * vm

        for blk in self.blocks:
            u_s, u_d = blk(u_s, u_d, is_causal=causal, key_padding_mask=visible_mask)

        u_s = self.out_norm_sym(u_s)
        u_d = self.out_norm_diff(u_d)
        if visible_mask is not None:
            vm = visible_mask.unsqueeze(-1).to(dtype=u_s.dtype)
            u_s = u_s * vm
            u_d = u_d * vm
        return u_s, u_d

    def pool_segment(
        self,
        u_sym: torch.Tensor,
        u_diff: torch.Tensor,
        *,
        visible_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Multi-Query Invariant PMA (Q=4) preserving exact even/odd parity."""
        bsz = u_sym.shape[0]
        k_even = self.pool_k_proj(torch.cat([u_sym, u_diff.abs()], dim=-1))  # (B, W, Dp) EVEN
        q = self.pool_queries.expand(bsz, -1, -1)  # (B, Q, Dp)
        logits = torch.matmul(q, k_even.transpose(-2, -1)) / math.sqrt(float(q.shape[-1]))
        if visible_mask is not None:
            logits = logits.masked_fill(~visible_mask[:, None, :], -1e4)
        weights = F.softmax(logits, dim=-1)  # (B, Q, W) strictly EVEN

        p_s = torch.matmul(weights, u_sym).reshape(
            bsz, self.pool_queries_count * self.cfg.d_seg_sym
        )
        p_d = torch.matmul(weights, u_diff).reshape(
            bsz, self.pool_queries_count * self.cfg.d_seg_diff
        )
        return self.pool_out_sym(p_s), self.pool_out_diff(p_d)

    @override
    def forward(
        self,
        f_sym: torch.Tensor,
        f_diff: torch.Tensor,
        *,
        causal: bool = False,
        visible_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (z_sym, z_diff, u_sym_seq, u_diff_seq)."""
        u_s, u_d = self.encode_sequence(f_sym, f_diff, causal=causal, visible_mask=visible_mask)
        if causal:
            z_s = u_s[:, -1, :]
            z_d = u_d[:, -1, :]
        else:
            z_s, z_d = self.pool_segment(u_s, u_d, visible_mask=visible_mask)
        return z_s, z_d, u_s, u_d


# ---------------------------------------------------------------------------
# SSL Heads & Self-Supervised Target Builders
# ---------------------------------------------------------------------------
@final
class CrossWindowJEPAPredictorV4(nn.Module):
    """Horizon-conditioned predictor mapping causal z_ctx -> (z_sym, z_diff) at t + Delta."""

    def __init__(self, cfg: MOBA2VecV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_seg
        self.horizon_emb = nn.Embedding(len(cfg.horizons_s), d)
        self.in_norm = nn.LayerNorm(d)
        self.block1 = SwiGLUFFN(d, hidden_mult=2.0, dropout=cfg.dropout)
        self.block2 = SwiGLUFFN(d, hidden_mult=2.0, dropout=cfg.dropout)
        self.out_norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, d)

    @override
    def forward(
        self, z_ctx: torch.Tensor, horizon_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict (pred_sym, pred_diff) for z_ctx (..., d_seg) and horizon_idx (...)."""
        h = self.in_norm(z_ctx) + self.horizon_emb(horizon_idx)
        h = self.block1(h)
        h = self.block2(h)
        out = self.out_proj(self.out_norm(h))
        pred_sym = out[..., : self.cfg.d_seg_sym]
        pred_diff = out[..., self.cfg.d_seg_sym :]
        return pred_sym, pred_diff


@final
class WithinWindowJEPAPredictorV4(nn.Module):
    """Masked-frame ST-JEPA predictor over concatenated (u_sym, u_diff) sequences."""

    def __init__(self, cfg: MOBA2VecV4Config) -> None:
        super().__init__()
        dim = cfg.d_seg
        pred_dim = max(
            cfg.predictor_heads * 8, (dim // 2 // cfg.predictor_heads) * cfg.predictor_heads
        )
        self.in_proj = nn.Linear(dim, pred_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                RoPETransformerBlock(pred_dim, cfg.predictor_heads, dropout=0.0)
                for _ in range(cfg.predictor_layers)
            ]
        )
        self.out_proj = nn.Sequential(nn.LayerNorm(pred_dim), nn.Linear(pred_dim, dim))

    @override
    def forward(self, context_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = context_seq.shape
        h = self.in_proj(context_seq)
        m_tok = self.mask_token.expand(bsz, seq_len, -1)
        h = torch.where(mask.unsqueeze(-1), m_tok, h)
        for blk in self.blocks:
            h = blk(h, is_causal=False)
        return self.out_proj(h)


@final
class StateReconHeadV4(nn.Module):
    """S_5 x S_5-invariant order-statistic & typed-map frame reconstruction head."""

    def __init__(self, d_seg: int, recon_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_seg),
            nn.Linear(d_seg, d_seg // 2),
            nn.SiLU(),
            nn.Linear(d_seg // 2, recon_dim),
        )

    @override
    def forward(self, pred_seq: torch.Tensor) -> torch.Tensor:
        return self.net(pred_seq)


def build_v4_state_recon_target(
    hero_x: torch.Tensor,
    map_x: torch.Tensor,
    map_mask: torch.Tensor,
    global_x: torch.Tensor,
) -> torch.Tensor:
    """Build exact S_5 x S_5-invariant per-frame state reconstruction target (B, W, D_recon).

    Combines:
      1. global_x (24d v1 / 32d v2)
      2. Per-team [mean, min, max] over key hero channels + [mean, std] of (pos_x, pos_y)
      3. Typed map summaries (14d): Rad/Dir building HP & counts, Roshan HP/alive,
         3-lane wave balances, Rad/Dir ward counts, and active map fraction.
    """
    is_v2 = int(hero_x.shape[-1]) == HERO_DIM_V2
    key_idx = list(_RECON_HERO_IDX_V2 if is_v2 else _RECON_HERO_IDX_V1)
    pos_idx = [HERO_INDEX["pos_x"], HERO_INDEX["pos_y"]]

    hx = hero_x.float()
    mx = map_x.float()
    mk = map_mask.bool()
    gx = global_x.float()

    # Team order statistics (mean, min, max) + spatial dispersion (mean, std)
    rad_k = hx[:, :, :5, key_idx]
    dir_k = hx[:, :, 5:, key_idx]
    rad_stats = torch.cat(
        [
            rad_k.mean(dim=2),
            rad_k.min(dim=2).values,
            rad_k.max(dim=2).values,
            hx[:, :, :5, pos_idx].mean(dim=2),
            hx[:, :, :5, pos_idx].std(dim=2, unbiased=False),
        ],
        dim=-1,
    )
    dir_stats = torch.cat(
        [
            dir_k.mean(dim=2),
            dir_k.min(dim=2).values,
            dir_k.max(dim=2).values,
            hx[:, :, 5:, pos_idx].mean(dim=2),
            hx[:, :, 5:, pos_idx].std(dim=2, unbiased=False),
        ],
        dim=-1,
    )

    # Typed map summaries (14d)
    hp = mx[:, :, :, MAP_INDEX["hp_or_density"]]
    side = mx[:, :, :, MAP_INDEX["side"]]
    is_bldg = mk & (mx[:, :, :, MAP_INDEX["is_building"]] > 0.5)
    is_rosh = mk & (mx[:, :, :, MAP_INDEX["is_roshan"]] > 0.5)
    is_ward = mk & (mx[:, :, :, MAP_INDEX["is_ward"]] > 0.5)
    is_wave = mk & (mx[:, :, :, MAP_INDEX["is_wave"]] > 0.5)
    raw_tid = torch.round(mx[:, :, :, MAP_INDEX["type_id_norm"]] * float(_NUM_MAP_TYPES - 1)).long()

    def _masked_mean_min_cnt(
        mask_t: torch.Tensor, vals: torch.Tensor, scale: float
    ) -> torch.Tensor:
        cnt = mask_t.float().sum(dim=-1, keepdim=True)
        has = cnt > 0.5
        mean_v = (vals * mask_t.float()).sum(dim=-1, keepdim=True) / cnt.clamp(min=1.0)
        min_v = (
            torch.where(mask_t, vals, torch.full_like(vals, 1e4)).min(dim=-1, keepdim=True).values
        )
        min_v = torch.where(has, min_v, torch.zeros_like(min_v))
        return torch.cat([mean_v, min_v, cnt / scale], dim=-1)

    rad_bldg = _masked_mean_min_cnt(is_bldg & (side < -0.5), hp, 18.0)
    dir_bldg = _masked_mean_min_cnt(is_bldg & (side > 0.5), hp, 18.0)

    rosh_cnt = is_rosh.float().sum(dim=-1, keepdim=True)
    rosh_hp = (hp * is_rosh.float()).sum(dim=-1, keepdim=True) / rosh_cnt.clamp(min=1.0)
    rosh_alive = (rosh_cnt > 0.5).float()

    wbal = mx[:, :, :, MAP_INDEX["wave_balance_signed"]]
    lane_wbal: list[torch.Tensor] = []
    for tid_lane in (_WAVE_TOP_ID, _WAVE_MID_ID, _WAVE_BOT_ID):
        lm = is_wave & (raw_tid == tid_lane)
        lcnt = lm.float().sum(dim=-1, keepdim=True)
        lmean = (wbal * lm.float()).sum(dim=-1, keepdim=True) / lcnt.clamp(min=1.0)
        lane_wbal.append(lmean)

    rad_wards = (is_ward & (side < -0.5)).float().sum(dim=-1, keepdim=True) / 10.0
    dir_wards = (is_ward & (side > 0.5)).float().sum(dim=-1, keepdim=True) / 10.0
    map_frac = mk.float().mean(dim=-1, keepdim=True)

    map_summary = torch.cat(
        [rad_bldg, dir_bldg, rosh_hp, rosh_alive, *lane_wbal, rad_wards, dir_wards, map_frac],
        dim=-1,
    )
    return torch.cat([gx, rad_stats, dir_stats, map_summary], dim=-1)


@final
class FutureDeltaHeadV4(nn.Module):
    """Self-supervised horizon-conditioned head predicting Delta-global + future raw events."""

    def __init__(self, cfg: MOBA2VecV4Config) -> None:
        super().__init__()
        d = cfg.d_seg
        self.horizon_emb = nn.Embedding(len(cfg.horizons_s), d)
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, cfg.future_delta_dim),
        )

    @override
    def forward(self, z_ctx: torch.Tensor, horizon_idx: torch.Tensor) -> torch.Tensor:
        return self.net(z_ctx + self.horizon_emb(horizon_idx))


def build_v4_future_delta_target(
    ctx_global_last: torch.Tensor,  # (B, G)
    fut_hero_x: torch.Tensor,  # (B, H, W, 10, H_dim)
    fut_global_x: torch.Tensor,  # (B, H, W, G)
) -> torch.Tensor:
    """Build 100% self-supervised future delta targets (B, H, G + 4) strictly from raw frames."""
    ctx_g = ctx_global_last.float().unsqueeze(1)  # (B, 1, G)
    fut_g = fut_global_x.float()  # (B, H, W, G)
    # Use the start of each disjoint future window as global(t + Delta)
    delta_g = fut_g[:, :, 0, :] - ctx_g  # (B, H, G)

    rosh_ctx = ctx_g[:, :, GLOBAL_INDEX["roshan_alive"]]
    rosh_fut_min = fut_g[:, :, :, GLOBAL_INDEX["roshan_alive"]].min(dim=-1).values
    rosh_fell = ((rosh_ctx > 0.5) & (rosh_fut_min < 0.5)).float().unsqueeze(-1)

    tw_delta = delta_g[:, :, GLOBAL_INDEX["diff_towers_alive"]]
    rad_tw_gain = F.relu(tw_delta).unsqueeze(-1)
    dir_tw_gain = F.relu(-tw_delta).unsqueeze(-1)

    deaths_sum = fut_hero_x[:, :, :, :, HERO_INDEX["cl_deaths_1s"]].float().sum(dim=(-1, -2))
    combat_deaths = torch.asinh(deaths_sum).unsqueeze(-1)

    return torch.cat([delta_g, rosh_fell, rad_tw_gain, dir_tw_gain, combat_deaths], dim=-1)


@final
class DINOPrototypeHeadV4(nn.Module):
    """DINO-style 2-layer MLP + L2-norm + weight-normalized prototypes on side-invariant z_sym."""

    def __init__(
        self,
        in_dim: int,
        *,
        hidden_dim: int = 512,
        bottleneck_dim: int = 128,
        n_prototypes: int = 256,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, bottleneck_dim) * 0.02)
        self.register_buffer("center", torch.zeros(1, n_prototypes), persistent=True)

    @torch.no_grad()
    def update_center(self, teacher_logits: torch.Tensor, momentum: float = 0.9) -> None:
        """EMA update of teacher centering buffer (prevents single-prototype collapse)."""
        batch_center = teacher_logits.detach().float().mean(dim=0, keepdim=True)
        buf = self.get_buffer("center")
        buf.mul_(momentum).add_(batch_center.to(buf.dtype), alpha=1.0 - momentum)

    @override
    def forward(self, z_sym: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.mlp(z_sym), dim=-1, eps=1e-6)
        w = F.normalize(self.prototypes, dim=-1, eps=1e-6)
        return torch.matmul(h, w.T)


@final
class MOBA2VecV4(nn.Module):
    """Combined Stage 3 MOBA2Vec v4 backbone with exact Z_2 equivariance and SSL heads."""

    def __init__(self, cfg: MOBA2VecV4Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.frame_encoder = FrameEncoderV4(cfg)
        self.segment_encoder = EquivariantSegmentEncoderV4(cfg)
        self.cw_jepa_predictor = CrossWindowJEPAPredictorV4(cfg)
        self.ww_jepa_predictor = WithinWindowJEPAPredictorV4(cfg)
        self.state_recon_head = StateReconHeadV4(cfg.d_seg, cfg.effective_recon_dim)
        self.future_delta_head = FutureDeltaHeadV4(cfg)
        self.dino_head = DINOPrototypeHeadV4(
            cfg.d_seg_sym,
            hidden_dim=cfg.proto_hidden_dim,
            bottleneck_dim=cfg.proto_bottleneck_dim,
            n_prototypes=cfg.n_prototypes,
        )

    def set_grad_checkpointing(self, enabled: bool) -> None:
        """Enable or disable activation checkpointing across Level-0 FrameEncoderV4 blocks."""
        self.frame_encoder.grad_checkpointing = bool(enabled)

    def encode_frames(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode (B, W, ...) windows -> (f_sym, f_diff, r_rad, r_dir) of shape (B, W, d_frame)."""
        bsz, win_s = hero_x.shape[0], hero_x.shape[1]
        n = bsz * win_s
        f_sym, f_diff, r_rad, r_dir = self.frame_encoder.forward_with_teams(
            hero_x.reshape(n, 10, self.cfg.hero_dim),
            map_x.reshape(n, map_x.shape[2], self.cfg.map_dim),
            map_mask.reshape(n, map_mask.shape[2]),
            edges_cl.reshape(n, 10, 10, EDGE_CL_DIM),
            global_x.reshape(n, self.cfg.global_dim),
        )
        d = self.cfg.d_frame
        return (
            f_sym.reshape(bsz, win_s, d),
            f_diff.reshape(bsz, win_s, d),
            r_rad.reshape(bsz, win_s, d),
            r_dir.reshape(bsz, win_s, d),
        )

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
    ) -> dict[str, torch.Tensor]:
        """Encode windows end-to-end returning exact decomposed equivariant representations."""
        f_sym, f_diff, r_rad, r_dir = self.encode_frames(
            hero_x, map_x, map_mask, edges_cl, global_x
        )
        z_sym, z_diff, u_sym, u_diff = self.segment_encoder(
            f_sym, f_diff, causal=causal, visible_mask=visible_mask
        )
        z_full = torch.cat([z_sym, z_diff], dim=-1)
        seq_full = torch.cat([u_sym, u_diff], dim=-1)
        return {
            "z_sym": z_sym,
            "z_diff": z_diff,
            "z_full": z_full,
            "u_sym": u_sym,
            "u_diff": u_diff,
            "seq_full": seq_full,
            "f_sym": f_sym,
            "f_diff": f_diff,
            "r_own": r_rad,
            "r_dir": r_dir,
        }


@final
class SupervisedE2EModelV4(nn.Module):
    """Supervised E2E identifiability control wrapping exact FrameEncoderV4 + EquivariantSegV4."""

    def __init__(
        self,
        cfg: MOBA2VecV4Config,
        *,
        num_binary_targets: int = 1,
        predict_continuous: bool = False,
        head_dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_binary_targets = num_binary_targets
        self.predict_continuous = predict_continuous
        self.frame_encoder = FrameEncoderV4(cfg)
        self.segment_encoder = EquivariantSegmentEncoderV4(cfg)
        self.head_norm = nn.LayerNorm(cfg.d_seg)
        self.head_drop = nn.Dropout(head_dropout)
        self.cls_head = nn.Linear(cfg.d_seg, num_binary_targets)
        self.reg_head: nn.Linear | None = nn.Linear(cfg.d_seg, 1) if predict_continuous else None

    def set_grad_checkpointing(self, enabled: bool) -> None:
        """Enable or disable activation checkpointing across Level-0 FrameEncoderV4 blocks."""
        self.frame_encoder.grad_checkpointing = bool(enabled)

    @override
    def forward(
        self,
        hero_x: torch.Tensor,
        map_x: torch.Tensor,
        map_mask: torch.Tensor,
        edges_cl: torch.Tensor,
        global_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Strictly causal forward pass returning (logits, optional continuous prediction)."""
        bsz, win_s = hero_x.shape[0], hero_x.shape[1]
        n = bsz * win_s
        f_sym, f_diff, _, _ = self.frame_encoder.forward_with_teams(
            hero_x.reshape(n, 10, self.cfg.hero_dim),
            map_x.reshape(n, map_x.shape[2], self.cfg.map_dim),
            map_mask.reshape(n, map_mask.shape[2]),
            edges_cl.reshape(n, 10, 10, EDGE_CL_DIM),
            global_x.reshape(n, self.cfg.global_dim),
        )
        d = self.cfg.d_frame
        z_sym, z_diff, _, _ = self.segment_encoder(
            f_sym.reshape(bsz, win_s, d),
            f_diff.reshape(bsz, win_s, d),
            causal=True,
        )
        z = self.head_drop(self.head_norm(torch.cat([z_sym, z_diff], dim=-1)))
        logits = self.cls_head(z)
        reg_out = self.reg_head(z).squeeze(-1) if self.reg_head is not None else None
        return logits, reg_out
