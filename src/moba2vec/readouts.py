"""Wave 1 zero-retrain readout, post-processing, causal probe, and B3 style utilities.

All transformations (whitening, confounder projection, VLAD/transition codebooks,
scalers, and probe hyperparameters) fit strictly on training data and never peek at
validation or held-out splits.
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, final, override

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from moba2vec.archetypes import ARCHETYPE_NAMES, B4B_OBJECTIVE_NAMES, ArchetypeWindow
from moba2vec.dataset import ModalityMode, ShardedMatchStore, apply_ablation_and_masks
from moba2vec.determinism import seed_everything
from moba2vec.metrics import (
    BootstrapCI,
    average_precision_from_relevances,
    binary_prob_metrics,
    cluster_bootstrap_ci,
    compute_linear_cka,
    recall_at_k,
    reciprocal_rank,
)
from moba2vec.model import MOBA2VecStage1, SwiGLUFFN
from moba2vec.probes import series_subsample_mask
from moba2vec.retrieval import MatchStyleRecord
from moba2vec.schema import (
    DEFAULT_WINDOW_S,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    HERO_DIM,
    MAP_TOKEN_DIM,
    apply_event_tag_mask_window,
    apply_t_swap_window,
)

L2_C_GRID_EXPANDED: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)
RIDGE_ALPHA_GRID_EXPANDED: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)

WhiteningMode = Literal["none", "center", "abtt", "soft_whiten"]


# ---------------------------------------------------------------------------
# Shared numeric helpers
# ---------------------------------------------------------------------------
def l2_normalize_rows(x: NDArray[np.floating], eps: float = 1e-12) -> NDArray[np.float32]:
    """Safely L2-normalize rows of a 2D array (or a 1D vector) without producing NaNs."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    out = np.where(norms > eps, arr / np.maximum(norms, eps), 0.0)
    return out.astype(np.float32)


def _autocast_ctx(
    device: torch.device, use_amp_bf16: bool
) -> contextlib.AbstractContextManager[object]:
    if device.type == "cuda" and use_amp_bf16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _build_hero_id_tensor(
    store: ShardedMatchStore,
    match_ids_flat: Sequence[int],
    win_s: int,
    device: torch.device,
    *,
    apply_t_swap: bool = False,
) -> torch.Tensor:
    rows: list[list[int]] = []
    for mid in match_ids_flat:
        h = list(store.match_info(mid)["hero_ids"][:10])
        if apply_t_swap:
            h = h[5:10] + h[:5]
        rows.append(h)
    t = torch.tensor(rows, dtype=torch.long, device=device)
    return t.unsqueeze(1).expand(-1, win_s, -1).contiguous()


# ---------------------------------------------------------------------------
# 1. Rich Frozen Feature Extraction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RichWindowFeatures:
    """Multi-scale frozen features extracted from MOBA2VecStage1 in one pass."""

    z_attn: NDArray[np.float32]  # (N, d_seg); equals u_last when causal=True
    u_last: NDArray[np.float32]  # (N, d_seg)
    seq_mean: NDArray[np.float32]  # (N, d_seg)
    seq_max: NDArray[np.float32]  # (N, d_seg)
    seq_delta: NDArray[np.float32]  # (N, d_seg) = u[-1] - u[0]
    f_frame_last: NDArray[np.float32]  # (N, d_frame)
    f_sym_last: NDArray[np.float32]  # (N, d_frame)
    f_diff_last: NDArray[np.float32]  # (N, d_frame)
    f_sym_mean: NDArray[np.float32]  # (N, d_frame)
    f_sym_max: NDArray[np.float32]  # (N, d_frame)
    q_proj: NDArray[np.float32]  # (N, d_proj)
    seq_u: NDArray[np.float16] | None = None  # (N, W, d_seg) when return_sequences=True
    frame_f: NDArray[np.float16] | None = None  # (N, W, d_frame) when return_sequences=True


@final
class _RichWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """Deterministic window reader supporting consistent T_swap + Event-Tag-Masking."""

    def __init__(
        self,
        store: ShardedMatchStore,
        items: Sequence[tuple[int, int]],
        *,
        window_s: int = DEFAULT_WINDOW_S,
        modality: ModalityMode = "full",
        drop_networth: bool = False,
        mask_event_tags: bool = False,
        apply_t_swap: bool = False,
        temporal_step_s: int = 1,
    ) -> None:
        self.store = store
        self.items = list(items)
        self.window_s = window_s
        self.modality: ModalityMode = modality
        self.drop_networth = drop_networth
        self.mask_event_tags = mask_event_tags
        self.apply_t_swap = apply_t_swap
        self.temporal_step_s = temporal_step_s

    def __len__(self) -> int:
        return len(self.items)

    @override
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        mid, start_f = self.items[idx]
        win = self.store.read_window(mid, start_f, self.window_s)
        win = apply_ablation_and_masks(
            win,
            modality=self.modality,
            drop_networth=self.drop_networth,
            event_tag_masked=False,
            temporal_step_s=self.temporal_step_s,
        )
        hero = win.hero_x
        m_x = win.map_x
        m_mask = win.map_mask
        edges = win.edges_cl
        glob = win.global_x

        # Apply T_swap BEFORE Event-Tag-Masking so every masked channel is strictly +0.0.
        if self.apply_t_swap:
            hero, m_x, edges, glob = apply_t_swap_window(hero, m_x, edges, glob)
        if self.mask_event_tags:
            hero, m_x, m_mask, edges, glob = apply_event_tag_mask_window(
                hero, m_x, m_mask, edges, glob
            )

        return {
            "hero_x": torch.from_numpy(np.ascontiguousarray(hero, dtype=np.float32)),
            "map_x": torch.from_numpy(np.ascontiguousarray(m_x, dtype=np.float32)),
            "map_mask": torch.from_numpy(np.ascontiguousarray(m_mask, dtype=np.bool_)),
            "edges_cl": torch.from_numpy(np.ascontiguousarray(edges, dtype=np.float32)),
            "global_x": torch.from_numpy(np.ascontiguousarray(glob, dtype=np.float32)),
            "match_id": torch.tensor(mid, dtype=torch.int64),
        }


def extract_rich_window_features(
    model: MOBA2VecStage1,
    store: ShardedMatchStore,
    items: Sequence[tuple[int, int]],
    *,
    window_s: int = DEFAULT_WINDOW_S,
    batch_size: int = 128,
    device: torch.device,
    causal: bool = False,
    mask_event_tags: bool = False,
    apply_t_swap: bool = False,
    return_sequences: bool = False,
    z_only: bool = False,
    modality: ModalityMode = "full",
    drop_networth: bool = False,
    temporal_step_s: int = 1,
    num_workers: int = 0,
    use_amp_bf16: bool = True,
) -> RichWindowFeatures:
    """Extract rich multi-scale features from a frozen MOBA2VecStage1 in inference_mode.

    When causal=True, every Level-1 state uses strictly causal convolution and attention
    so frames t' > t_query never influence outputs at t_query.
    When z_only=True, only z_attn is allocated and populated (minimizing memory for B3).
    """
    n_items = len(items)
    d_seg = model.cfg.d_seg
    d_frame = model.cfg.d_frame
    d_proj = model.cfg.proj_dim

    if n_items == 0:
        return RichWindowFeatures(
            z_attn=np.zeros((0, d_seg), dtype=np.float32),
            u_last=np.zeros((0, d_seg), dtype=np.float32),
            seq_mean=np.zeros((0, d_seg), dtype=np.float32),
            seq_max=np.zeros((0, d_seg), dtype=np.float32),
            seq_delta=np.zeros((0, d_seg), dtype=np.float32),
            f_frame_last=np.zeros((0, d_frame), dtype=np.float32),
            f_sym_last=np.zeros((0, d_frame), dtype=np.float32),
            f_diff_last=np.zeros((0, d_frame), dtype=np.float32),
            f_sym_mean=np.zeros((0, d_frame), dtype=np.float32),
            f_sym_max=np.zeros((0, d_frame), dtype=np.float32),
            q_proj=np.zeros((0, d_proj), dtype=np.float32),
            seq_u=np.zeros((0, window_s, d_seg), dtype=np.float16) if return_sequences else None,
            frame_f=(
                np.zeros((0, window_s, d_frame), dtype=np.float16) if return_sequences else None
            ),
        )

    ds = _RichWindowDataset(
        store,
        items,
        window_s=window_s,
        modality=modality,
        drop_networth=drop_networth,
        mask_event_tags=mask_event_tags,
        apply_t_swap=apply_t_swap,
        temporal_step_s=temporal_step_s,
    )
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    # Pre-allocate compact arrays to avoid doubling RAM during concatenation.
    z_attn_arr = np.empty((n_items, d_seg), dtype=np.float32)
    alloc_rich = not z_only
    u_last_arr = (
        np.empty((n_items, d_seg), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_seg), dtype=np.float32)
    )
    seq_mean_arr = (
        np.empty((n_items, d_seg), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_seg), dtype=np.float32)
    )
    seq_max_arr = (
        np.empty((n_items, d_seg), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_seg), dtype=np.float32)
    )
    seq_delta_arr = (
        np.empty((n_items, d_seg), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_seg), dtype=np.float32)
    )
    f_frame_last_arr = (
        np.empty((n_items, d_frame), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_frame), dtype=np.float32)
    )
    f_sym_last_arr = (
        np.empty((n_items, d_frame), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_frame), dtype=np.float32)
    )
    f_diff_last_arr = (
        np.empty((n_items, d_frame), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_frame), dtype=np.float32)
    )
    f_sym_mean_arr = (
        np.empty((n_items, d_frame), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_frame), dtype=np.float32)
    )
    f_sym_max_arr = (
        np.empty((n_items, d_frame), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_frame), dtype=np.float32)
    )
    q_proj_arr = (
        np.empty((n_items, d_proj), dtype=np.float32)
        if alloc_rich
        else np.zeros((0, d_proj), dtype=np.float32)
    )
    seq_u_arr = (
        np.empty((n_items, window_s, d_seg), dtype=np.float16)
        if (return_sequences and alloc_rich)
        else None
    )
    frame_f_arr = (
        np.empty((n_items, window_s, d_frame), dtype=np.float16)
        if (return_sequences and alloc_rich)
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
            bsz, win_len = hx.shape[0], hx.shape[1]
            n_flat = bsz * win_len

            h_ids = (
                _build_hero_id_tensor(
                    store,
                    batch["match_id"].tolist(),
                    win_len,
                    device,
                    apply_t_swap=apply_t_swap,
                )
                if model.cfg.hero_aware
                else None
            )

            end = cursor + bsz
            with _autocast_ctx(device, use_amp_bf16):
                h_ids_flat = h_ids.reshape(n_flat, 10) if h_ids is not None else None
                if z_only:
                    f_flat = model.frame_encoder(
                        hx.reshape(n_flat, 10, HERO_DIM),
                        mx.reshape(n_flat, mx.shape[2], MAP_TOKEN_DIM),
                        mk.reshape(n_flat, mk.shape[2]),
                        ex.reshape(n_flat, 10, 10, EDGE_CL_DIM),
                        gx.reshape(n_flat, GLOBAL_DIM),
                        hero_ids=h_ids_flat,
                    )
                    f_frame = f_flat.reshape(bsz, win_len, d_frame)
                    z_k, _ = model.segment_encoder(f_frame, causal=causal)
                    z_attn_arr[cursor:end] = z_k.float().cpu().numpy()
                    cursor = end
                    continue

                f_flat, f_sym_flat, f_diff_flat = model.frame_encoder.forward_decomposed(
                    hx.reshape(n_flat, 10, HERO_DIM),
                    mx.reshape(n_flat, mx.shape[2], MAP_TOKEN_DIM),
                    mk.reshape(n_flat, mk.shape[2]),
                    ex.reshape(n_flat, 10, 10, EDGE_CL_DIM),
                    gx.reshape(n_flat, GLOBAL_DIM),
                    hero_ids=h_ids_flat,
                )
                f_frame = f_flat.reshape(bsz, win_len, d_frame)
                f_sym = f_sym_flat.reshape(bsz, win_len, d_frame)
                f_diff = f_diff_flat.reshape(bsz, win_len, d_frame)

                seq = model.segment_encoder.encode_sequence(f_frame, causal=causal)
                z_k = seq[:, -1, :] if causal else model.segment_encoder.pool_segment(seq)
                q_k = model.proj_head(z_k)

            seq_f = seq.float()
            f_frame_f = f_frame.float()
            f_sym_f = f_sym.float()
            f_diff_f = f_diff.float()

            z_attn_arr[cursor:end] = z_k.float().cpu().numpy()
            u_last_arr[cursor:end] = seq_f[:, -1, :].cpu().numpy()
            seq_mean_arr[cursor:end] = seq_f.mean(dim=1).cpu().numpy()
            seq_max_arr[cursor:end] = seq_f.max(dim=1).values.cpu().numpy()
            seq_delta_arr[cursor:end] = (seq_f[:, -1, :] - seq_f[:, 0, :]).cpu().numpy()
            f_frame_last_arr[cursor:end] = f_frame_f[:, -1, :].cpu().numpy()
            f_sym_last_arr[cursor:end] = f_sym_f[:, -1, :].cpu().numpy()
            f_diff_last_arr[cursor:end] = f_diff_f[:, -1, :].cpu().numpy()
            f_sym_mean_arr[cursor:end] = f_sym_f.mean(dim=1).cpu().numpy()
            f_sym_max_arr[cursor:end] = f_sym_f.max(dim=1).values.cpu().numpy()
            q_proj_arr[cursor:end] = q_k.float().cpu().numpy()
            if seq_u_arr is not None and frame_f_arr is not None:
                seq_u_arr[cursor:end] = (
                    seq_f.clamp(-65500.0, 65500.0).to(torch.float16).cpu().numpy()
                )
                frame_f_arr[cursor:end] = (
                    f_frame_f.clamp(-65500.0, 65500.0).to(torch.float16).cpu().numpy()
                )
            cursor = end

    return RichWindowFeatures(
        z_attn=z_attn_arr,
        u_last=u_last_arr,
        seq_mean=seq_mean_arr,
        seq_max=seq_max_arr,
        seq_delta=seq_delta_arr,
        f_frame_last=f_frame_last_arr,
        f_sym_last=f_sym_last_arr,
        f_diff_last=f_diff_last_arr,
        f_sym_mean=f_sym_mean_arr,
        f_sym_max=f_sym_max_arr,
        q_proj=q_proj_arr,
        seq_u=seq_u_arr,
        frame_f=frame_f_arr,
    )


# ---------------------------------------------------------------------------
# 2. B1 Post-Processing & T_180-Symmetrized Retrieval
# ---------------------------------------------------------------------------
@final
class WhiteningTransform:
    """Train-fitted embedding post-processing (Centering, ABTT, Soft-Power Whitening).

    Safely handles rank-deficient, small-sample, or constant matrices without NaNs.
    """

    def __init__(
        self,
        mode: WhiteningMode = "soft_whiten",
        *,
        abtt_remove_top_r: int = 2,
        whiten_alpha: float = 0.5,
        eps: float = 1e-4,
        n_components: int | None = None,
        l2_normalize: bool = True,
    ) -> None:
        self.mode: WhiteningMode = mode
        self.abtt_remove_top_r = max(0, int(abtt_remove_top_r))
        self.whiten_alpha = float(whiten_alpha)
        self.eps = float(eps)
        self.n_components = n_components
        self.l2_normalize = l2_normalize

        self._mean: NDArray[np.float64] | None = None
        self._proj: NDArray[np.float64] | None = None  # (D, K) for soft_whiten
        self._top_pcs: NDArray[np.float64] | None = None  # (r, D) for abtt
        self._input_dim: int = 0

    def fit(self, x_train: NDArray[np.floating]) -> WhiteningTransform:
        """Fit statistics strictly on training embeddings (N_train, D)."""
        x = np.asarray(x_train, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 1:
            raise ValueError(f"Expected 2D non-empty matrix, got shape {x.shape}")
        n, d = x.shape
        self._input_dim = d
        self._mean = np.mean(x, axis=0, keepdims=True)
        self._proj = None
        self._top_pcs = None

        if self.mode in ("none", "center"):
            return self

        xc = x - self._mean
        if n < 2:
            return self

        # Use covariance eigendecomposition when N >= D (fast O(N D^2) + O(D^3)); SVD when N < D.
        if n >= d:
            cov = (xc.T @ xc) / float(max(1, n - 1))
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.maximum(eigvals[::-1], 0.0)
            vt = eigvecs[:, ::-1].T
            sigma = np.sqrt(eigvals)
        else:
            _, svals, vt = np.linalg.svd(xc, full_matrices=False)
            sigma = svals / math.sqrt(float(max(1, n - 1)))
        s_max = float(sigma[0]) if sigma.size > 0 else 0.0
        if s_max <= 1e-12:
            return self

        active_mask = sigma > max(1e-12, 1e-7 * s_max)
        active_rank = int(np.sum(active_mask))
        if active_rank == 0:
            return self

        if self.mode == "abtt":
            r = min(self.abtt_remove_top_r, active_rank)
            self._top_pcs = vt[:r].copy() if r > 0 else np.zeros((0, d), dtype=np.float64)
        elif self.mode == "soft_whiten":
            k = active_rank
            if self.n_components is not None:
                k = min(k, max(1, int(self.n_components)))
            scales = np.power(sigma[:k] + self.eps, -self.whiten_alpha)
            self._proj = (vt[:k].T * scales[None, :]).copy()  # (D, k)
        return self

    def transform(self, x: NDArray[np.floating]) -> NDArray[np.float32]:
        """Apply train-fitted transform to (N, D) embeddings."""
        if self._mean is None:
            raise RuntimeError("WhiteningTransform must be fitted before calling transform()")
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self._input_dim:
            raise ValueError(f"Expected shape (N, {self._input_dim}), got {arr.shape}")
        if arr.shape[0] == 0:
            out_dim = self._proj.shape[1] if self._proj is not None else self._input_dim
            return np.zeros((0, out_dim), dtype=np.float32)

        if self.mode == "none":
            out = arr
        elif self.mode == "center":
            out = arr - self._mean
        elif self.mode == "abtt":
            xc = arr - self._mean
            if self._top_pcs is not None and self._top_pcs.shape[0] > 0:
                out = xc - (xc @ self._top_pcs.T) @ self._top_pcs
            else:
                out = xc
        elif self.mode == "soft_whiten":
            xc = arr - self._mean
            if self._proj is not None:
                out = xc @ self._proj
            else:
                out = np.zeros_like(xc)
        else:
            out = arr

        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        if self.l2_normalize:
            return l2_normalize_rows(out)
        return out.astype(np.float32)

    def fit_transform(self, x_train: NDArray[np.floating]) -> NDArray[np.float32]:
        """Fit on x_train and transform x_train."""
        return self.fit(x_train).transform(x_train)


def build_multiscale_b1_embedding(
    feats: RichWindowFeatures,
    *,
    block_weights: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0),
) -> NDArray[np.float32]:
    """L2-normalize each block and concat [z_attn, seq_max, seq_mean, seq_delta, f_sym_mean]."""
    blocks = (
        feats.z_attn,
        feats.seq_max,
        feats.seq_mean,
        feats.seq_delta,
        feats.f_sym_mean,
    )
    parts = [
        l2_normalize_rows(blk) * float(w) for blk, w in zip(blocks, block_weights, strict=True)
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


def build_t_sym_embedding(
    emb: NDArray[np.floating],
    emb_swap: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Exact T_180-invariant embedding: normalize(T(z(X)) + T(z(T_swap(X))))."""
    a = np.asarray(emb, dtype=np.float32)
    b = np.asarray(emb_swap, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched shapes for T_sym: {a.shape} vs {b.shape}")
    return l2_normalize_rows(a + b)


def compute_mirror_max_similarity(
    q: torch.Tensor,
    q_swap: torch.Tensor,
    g: torch.Tensor,
    g_swap: torch.Tensor,
) -> torch.Tensor:
    """Exact Z_2 (T_180)-invariant mirror-max cosine similarity between L2-normalized batches.

    S(q, g) = max(0.5 * (cos(q, g) + cos(q_swap, g_swap)),
                  0.5 * (cos(q, g_swap) + cos(q_swap, g)))
    Reduces identically to max(cos(q, g), cos(q, g_swap)) for Z_2-equivariant encoders and
    is strictly invariant under both q -> T_swap(q) and g -> T_swap(g).
    """
    s_direct = 0.5 * (torch.matmul(q, g.T) + torch.matmul(q_swap, g_swap.T))
    s_mirror = 0.5 * (torch.matmul(q, g_swap.T) + torch.matmul(q_swap, g.T))
    return torch.maximum(s_direct, s_mirror)


def _evaluate_b1_core(
    embeddings: NDArray[np.floating],
    windows: Sequence[ArchetypeWindow],
    *,
    mode_name: str,
    swapped_embeddings: NDArray[np.floating] | None = None,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
    chunk_size: int = 128,
) -> dict[str, object]:
    """Evaluate B1 retrieval (standard cosine or T_180 mirror-max) with per-archetype breakdown."""
    n = len(windows)
    if embeddings.shape[0] != n or n == 0:
        raise ValueError("embeddings and windows must be non-empty and aligned")
    if swapped_embeddings is not None and swapped_embeddings.shape != embeddings.shape:
        raise ValueError("swapped_embeddings must match embeddings shape")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_t = F.normalize(torch.from_numpy(np.asarray(embeddings, dtype=np.float32)).to(device), dim=-1)
    q_sw_t = (
        F.normalize(
            torch.from_numpy(np.asarray(swapped_embeddings, dtype=np.float32)).to(device),
            dim=-1,
        )
        if swapped_embeddings is not None
        else None
    )

    series_vocab: dict[str, int] = {}
    series_ids_int: list[int] = []
    for w in windows:
        sid = series_vocab.get(w.series_group_id)
        if sid is None:
            sid = len(series_vocab)
            series_vocab[w.series_group_id] = sid
        series_ids_int.append(sid)

    match_t = torch.tensor([w.match_id for w in windows], dtype=torch.int64, device=device)
    series_t = torch.tensor(series_ids_int, dtype=torch.int64, device=device)
    arch_t = torch.tensor([w.archetype_id for w in windows], dtype=torch.int64, device=device)
    bucket_t = torch.tensor([w.outcome_bucket for w in windows], dtype=torch.int64, device=device)
    query_indices = [i for i, w in enumerate(windows) if w.archetype != "neutral"]

    r1_vals: list[float] = []
    r5_vals: list[float] = []
    r10_vals: list[float] = []
    r20_vals: list[float] = []
    ap_vals: list[float] = []
    mrr_vals: list[float] = []
    ndcg10_vals: list[float] = []
    q_series: list[str] = []

    per_arch_r5: dict[str, list[float]] = {a: [] for a in ARCHETYPE_NAMES if a != "neutral"}
    per_arch_ap: dict[str, list[float]] = {a: [] for a in ARCHETYPE_NAMES if a != "neutral"}

    ranks_t = torch.arange(1, n + 1, device=device, dtype=torch.float32).unsqueeze(0)
    k_top = min(10, n)
    discounts_t = 1.0 / torch.log2(torch.arange(2, k_top + 2, device=device, dtype=torch.float32))

    with torch.inference_mode():
        for c0 in range(0, len(query_indices), chunk_size):
            chunk_q = query_indices[c0 : c0 + chunk_size]
            cq = torch.tensor(chunk_q, dtype=torch.long, device=device)
            if q_sw_t is not None:
                sim_c = compute_mirror_max_similarity(q_t[cq], q_sw_t[cq], q_t, q_sw_t)
            else:
                sim_c = torch.matmul(q_t[cq], q_t.T)

            invalid = (match_t[cq, None] == match_t[None, :]) | (
                series_t[cq, None] == series_t[None, :]
            )
            sim_c.masked_fill_(invalid, -1e9)
            order_c = torch.argsort(sim_c, dim=1, descending=True, stable=True)

            ord_invalid = invalid.gather(1, order_c)
            sa_ord = (arch_t[order_c] == arch_t[cq, None]) & (~ord_invalid)
            sb_ord = (bucket_t[order_c] == bucket_t[cq, None]) & sa_ord
            pos_cnt = sa_ord.sum(dim=1)
            has_pos = pos_cnt > 0
            if not bool(has_pos.any().item()):
                continue

            first_rank = sa_ord.to(torch.int8).argmax(dim=1) + 1
            r1_c = (first_rank <= 1).float()
            r5_c = (first_rank <= 5).float()
            r10_c = (first_rank <= 10).float()
            r20_c = (first_rank <= 20).float()
            mrr_c = 1.0 / first_rank.float()

            sa_f = sa_ord.float()
            cum_hits = sa_f.cumsum(dim=1)
            ap_c = ((cum_hits / ranks_t) * sa_f).sum(dim=1) / pos_cnt.float().clamp(min=1.0)

            top_rel = sa_ord[:, :k_top].float() + sb_ord[:, :k_top].float()
            dcg_c = ((torch.pow(2.0, top_rel) - 1.0) * discounts_t[None, :]).sum(dim=1)

            n_two = sb_ord.sum(dim=1).cpu().tolist()
            n_one = (sa_ord & (~sb_ord)).sum(dim=1).cpu().tolist()
            n_val = (~ord_invalid).sum(dim=1).cpu().tolist()
            has_pos_l = has_pos.cpu().tolist()
            r1_l = r1_c.cpu().tolist()
            r5_l = r5_c.cpu().tolist()
            r10_l = r10_c.cpu().tolist()
            r20_l = r20_c.cpu().tolist()
            ap_l = ap_c.cpu().tolist()
            mrr_l = mrr_c.cpu().tolist()
            dcg_l = dcg_c.cpu().tolist()
            disc_l = discounts_t.cpu().tolist()

            for li, qi in enumerate(chunk_q):
                if not has_pos_l[li]:
                    continue
                ideal_len = min(k_top, int(n_val[li]))
                t2 = min(ideal_len, int(n_two[li]))
                t1 = max(0, min(ideal_len - t2, int(n_one[li])))
                idcg = sum(3.0 * disc_l[i] for i in range(t2)) + sum(
                    1.0 * disc_l[i] for i in range(t2, t2 + t1)
                )
                r5_v = float(r5_l[li])
                ap_v = float(ap_l[li])
                r1_vals.append(float(r1_l[li]))
                r5_vals.append(r5_v)
                r10_vals.append(float(r10_l[li]))
                r20_vals.append(float(r20_l[li]))
                ap_vals.append(ap_v)
                mrr_vals.append(float(mrr_l[li]))
                ndcg10_vals.append((float(dcg_l[li]) / idcg) if idcg > 0.0 else 0.0)
                q_series.append(windows[qi].series_group_id)

                aname = str(windows[qi].archetype)
                per_arch_r5[aname].append(r5_v)
                per_arch_ap[aname].append(ap_v)

    if not q_series:
        return {"mode": mode_name, "num_queries": 0, "per_archetype": {}}

    map_ci = cluster_bootstrap_ci(ap_vals, q_series, num_resamples=bootstrap_resamples, seed=seed)
    r5_ci = cluster_bootstrap_ci(r5_vals, q_series, num_resamples=bootstrap_resamples, seed=seed)
    ndcg_ci = cluster_bootstrap_ci(
        ndcg10_vals, q_series, num_resamples=bootstrap_resamples, seed=seed
    )

    per_arch_out: dict[str, dict[str, float]] = {}
    for aname in per_arch_r5:
        per_arch_out[aname] = {
            "num_queries": float(len(per_arch_r5[aname])),
            "recall_at_5": float(np.mean(per_arch_r5[aname])) if per_arch_r5[aname] else 0.0,
            "mAP": float(np.mean(per_arch_ap[aname])) if per_arch_ap[aname] else 0.0,
        }

    return {
        "mode": mode_name,
        "num_queries": len(q_series),
        "num_series": map_ci.n_series,
        "recall_at_1": float(np.mean(r1_vals)),
        "recall_at_5": r5_ci.mean,
        "recall_at_5_ci95": [r5_ci.ci_low, r5_ci.ci_high],
        "recall_at_10": float(np.mean(r10_vals)),
        "recall_at_20": float(np.mean(r20_vals)),
        "mAP": map_ci.mean,
        "mAP_ci95": [map_ci.ci_low, map_ci.ci_high],
        "mrr": float(np.mean(mrr_vals)),
        "ndcg_at_10": ndcg_ci.mean,
        "ndcg_at_10_ci95": [ndcg_ci.ci_low, ndcg_ci.ci_high],
        "per_archetype": per_arch_out,
    }


def evaluate_b1_retrieval_with_breakdown(
    embeddings: NDArray[np.floating],
    windows: Sequence[ArchetypeWindow],
    *,
    mode_name: str,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
    chunk_size: int = 128,
) -> dict[str, object]:
    """Evaluate standard cosine B1 retrieval with series-level CI and per-archetype metrics."""
    return _evaluate_b1_core(
        embeddings,
        windows,
        mode_name=mode_name,
        swapped_embeddings=None,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        chunk_size=chunk_size,
    )


def evaluate_b1_mirror_max_retrieval(
    embeddings: NDArray[np.floating],
    swapped_embeddings: NDArray[np.floating],
    windows: Sequence[ArchetypeWindow],
    *,
    mode_name: str,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
    chunk_size: int = 128,
) -> dict[str, object]:
    """Evaluate exact T_180 mirror-max B1 retrieval with series CI and per-archetype breakdown."""
    return _evaluate_b1_core(
        embeddings,
        windows,
        mode_name=mode_name,
        swapped_embeddings=swapped_embeddings,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        chunk_size=chunk_size,
    )


# ---------------------------------------------------------------------------
# 3. B4b Causal Multi-Scale Linear, ResMLP & Attentive Probes
# ---------------------------------------------------------------------------
def build_multiscale_b4_features(feats: RichWindowFeatures) -> NDArray[np.float32]:
    """Concatenate causal multi-scale features [u_last, mean, max, delta, f_last, f_diff]."""
    return np.concatenate(
        [
            feats.u_last,
            feats.seq_mean,
            feats.seq_max,
            feats.seq_delta,
            feats.f_frame_last,
            feats.f_diff_last,
        ],
        axis=1,
    ).astype(np.float32)


def _series_bootstrap_auprc_samples(
    y_true: NDArray[np.int64],
    y_prob: NDArray[np.float64],
    series_idx: NDArray[np.int64],
    series_weights: NDArray[np.float64],  # (B, n_series)
) -> NDArray[np.float64]:
    """Vectorized weighted AP across B series-level bootstrap draws (handles ties safely)."""
    n_draws = series_weights.shape[0]
    if y_true.size == 0 or int(np.sum(y_true)) == 0:
        return np.full((n_draws,), np.nan, dtype=np.float64)

    order = np.argsort(-y_prob, kind="mergesort")
    y_s = y_true[order].astype(np.float64)
    s_s = series_idx[order]
    p_s = y_prob[order]
    # Identify last index of each distinct score group for exact tied-score precision.
    is_group_end = np.empty(p_s.size, dtype=np.bool_)
    is_group_end[:-1] = p_s[:-1] != p_s[1:]
    is_group_end[-1] = True
    group_end_idx = np.flatnonzero(is_group_end)

    out = np.full((n_draws,), np.nan, dtype=np.float64)
    chunk = 200
    for b0 in range(0, n_draws, chunk):
        b1 = min(n_draws, b0 + chunk)
        w = series_weights[b0:b1, s_s]  # (C, N)
        tp = w * y_s[None, :]
        cum_w = np.cumsum(w, axis=1)[:, group_end_idx]
        cum_tp = np.cumsum(tp, axis=1)[:, group_end_idx]
        total_pos = cum_tp[:, -1]
        prev_tp = np.concatenate([np.zeros((b1 - b0, 1), dtype=np.float64), cum_tp[:, :-1]], axis=1)
        delta_tp = cum_tp - prev_tp
        prec = np.where(cum_w > 0.0, cum_tp / np.maximum(cum_w, 1e-12), 0.0)
        ap = np.where(
            total_pos > 0.0,
            np.sum(prec * delta_tp, axis=1) / np.maximum(total_pos, 1e-12),
            np.nan,
        )
        out[b0:b1] = ap
    return out


def _compute_b4b_metrics_with_ci(
    y_obj_eval: NDArray[np.int64],
    ev_probs: NDArray[np.float64],
    y_nw_eval: NDArray[np.floating],
    ev_nw_pred: NDArray[np.float64],
    eval_series: Sequence[str],
    *,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
    per_obj_extra: Sequence[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Compute B4b per-objective + macro AUPRC & delta-NW RMSE/R2 with series-level 95% CIs."""
    keys = sorted(set(eval_series))
    key_to_i = {k: i for i, k in enumerate(keys)}
    n_series = len(keys)
    series_idx = np.array([key_to_i[s] for s in eval_series], dtype=np.int64)

    # Pre-draw series multiplicities once so all 8 objectives share identical cluster draws.
    if n_series >= 2 and bootstrap_resamples > 0:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_series, size=(bootstrap_resamples, n_series))
        series_weights = np.zeros((bootstrap_resamples, n_series), dtype=np.float64)
        for b in range(bootstrap_resamples):
            series_weights[b] = np.bincount(draws[b], minlength=n_series)
    else:
        series_weights = np.ones((1, max(1, n_series)), dtype=np.float64)

    per_obj: dict[str, dict[str, object]] = {}
    auprcs: list[float] = []
    boot_obj_matrix: list[NDArray[np.float64]] = []

    for j, name in enumerate(B4B_OBJECTIVE_NAMES):
        yt = y_obj_eval[:, j].astype(np.int64)
        raw_p = ev_probs[:, j].astype(np.float64)
        yp = np.clip(raw_p, 1e-6, 1.0 - 1e-6)
        m = binary_prob_metrics(yt, raw_p)
        brier_ci = cluster_bootstrap_ci(
            ((yp - yt.astype(np.float64)) ** 2).tolist(),
            eval_series,
            num_resamples=bootstrap_resamples,
            seed=seed,
        )
        ap_point = float(m["auprc"])
        if n_series >= 2 and bootstrap_resamples > 0 and np.isfinite(ap_point):
            boot_aps = _series_bootstrap_auprc_samples(yt, raw_p, series_idx, series_weights)
            valid_aps = boot_aps[np.isfinite(boot_aps)]
            if valid_aps.size > 0:
                lo, hi = np.percentile(valid_aps, [2.5, 97.5]).tolist()
            else:
                lo, hi = ap_point, ap_point
            boot_obj_matrix.append(boot_aps)
        else:
            lo, hi = ap_point, ap_point

        entry: dict[str, object] = {
            **m,
            "brier_ci95": [brier_ci.ci_low, brier_ci.ci_high],
            "auprc_ci95": [float(lo), float(hi)],
        }
        if per_obj_extra is not None and j < len(per_obj_extra):
            entry.update(per_obj_extra[j])
        per_obj[name] = entry
        if np.isfinite(ap_point):
            auprcs.append(ap_point)

    macro_point = float(np.mean(auprcs)) if auprcs else float("nan")
    if boot_obj_matrix and np.isfinite(macro_point):
        stacked = np.stack(boot_obj_matrix, axis=0)  # (num_obj, B)
        # Nan-safe mean across objectives per bootstrap draw
        with np.errstate(invalid="ignore"):
            macro_draws = np.nanmean(stacked, axis=0)
        valid_m = macro_draws[np.isfinite(macro_draws)]
        if valid_m.size > 0:
            m_lo, m_hi = np.percentile(valid_m, [2.5, 97.5]).tolist()
        else:
            m_lo, m_hi = macro_point, macro_point
    else:
        m_lo, m_hi = macro_point, macro_point

    y_ev = np.asarray(y_nw_eval, dtype=np.float64)
    sq_err = (ev_nw_pred - y_ev) ** 2
    rmse = float(np.sqrt(np.mean(sq_err)))
    ss_tot = float(np.sum((y_ev - np.mean(y_ev)) ** 2))
    r2 = float(1.0 - np.sum(sq_err) / ss_tot) if ss_tot > 1e-12 else 0.0
    mse_ci = cluster_bootstrap_ci(
        sq_err.tolist(), eval_series, num_resamples=bootstrap_resamples, seed=seed
    )

    return {
        "n_eval": int(y_obj_eval.shape[0]),
        "num_eval_series": n_series,
        "macro_objective_auprc": macro_point,
        "macro_objective_auprc_ci95": [float(m_lo), float(m_hi)],
        "per_objective": per_obj,
        "delta_nw_rmse": rmse,
        "delta_nw_rmse_ci95": [
            float(np.sqrt(max(0.0, mse_ci.ci_low))),
            float(np.sqrt(max(0.0, mse_ci.ci_high))),
        ],
        "delta_nw_r2": r2,
    }


compute_b4b_metrics_with_ci = _compute_b4b_metrics_with_ci


def evaluate_b4b_multiscale_linear(
    x_train: NDArray[np.floating],
    y_obj_train: NDArray[np.int64],
    y_nw_train: NDArray[np.floating],
    train_series: Sequence[str],
    x_tune: NDArray[np.floating],
    y_obj_tune: NDArray[np.int64],
    y_nw_tune: NDArray[np.floating],
    x_eval: NDArray[np.floating],
    y_obj_eval: NDArray[np.int64],
    y_nw_eval: NDArray[np.floating],
    eval_series: Sequence[str],
    *,
    label_fraction: float = 1.0,
    c_grid: Sequence[float] = L2_C_GRID_EXPANDED,
    alpha_grid: Sequence[float] = RIDGE_ALPHA_GRID_EXPANDED,
    seed: int = 0,
    bootstrap_resamples: int = 2000,
    tune_series: Sequence[str] | None = None,
    out_preds: dict[str, NDArray[np.float64]] | None = None,
) -> dict[str, object]:
    """L2 LogisticRegression + Ridge with expanded grids, tuned strictly on train_tune."""
    mask = series_subsample_mask(train_series, label_fraction, seed)
    x_tr = np.asarray(x_train, dtype=np.float64)[mask]
    y_obj_tr = np.asarray(y_obj_train, dtype=np.int64)[mask]
    y_nw_tr = np.asarray(y_nw_train, dtype=np.float64)[mask]

    if tune_series is not None and label_fraction < 0.999:
        tu_min = 2 if len(set(tune_series)) >= 2 else 1
        tu_mask = series_subsample_mask(tune_series, label_fraction, seed + 1009, min_series=tu_min)
        x_tu = np.asarray(x_tune, dtype=np.float64)[tu_mask]
        y_obj_tu_eff = np.asarray(y_obj_tune, dtype=np.int64)[tu_mask]
        y_nw_tu_eff = np.asarray(y_nw_tune, dtype=np.float64)[tu_mask]
    else:
        x_tu = np.asarray(x_tune, dtype=np.float64)
        y_obj_tu_eff = np.asarray(y_obj_tune, dtype=np.int64)
        y_nw_tu_eff = np.asarray(y_nw_tune, dtype=np.float64)

    scaler = StandardScaler()
    x_tr_s = np.asarray(scaler.fit_transform(x_tr), dtype=np.float64)
    x_tu_s = np.asarray(scaler.transform(x_tu), dtype=np.float64)
    x_ev_s = np.asarray(scaler.transform(np.asarray(x_eval, dtype=np.float64)), dtype=np.float64)

    n_eval = x_ev_s.shape[0]
    n_obj = len(B4B_OBJECTIVE_NAMES)
    ev_probs = np.zeros((n_eval, n_obj), dtype=np.float64)
    extras: list[dict[str, object]] = []

    for j in range(n_obj):
        yt_j = y_obj_tr[:, j]
        yu_j = y_obj_tu_eff[:, j]
        if np.unique(yt_j).size < 2:
            ev_probs[:, j] = float(np.mean(yt_j)) if yt_j.size > 0 else 0.0
            extras.append({"skipped_single_class": True, "best_c": float("nan")})
            continue

        c_grid_sorted = sorted(float(c) for c in c_grid)
        best_c = c_grid_sorted[0]
        best_tu_nll = float("inf")
        best_clf: LogisticRegression | None = None
        clf = LogisticRegression(
            C=c_grid_sorted[0], max_iter=500, random_state=seed, warm_start=True
        )
        for c_val in c_grid_sorted:
            clf.set_params(C=c_val)
            clf.fit(x_tr_s, yt_j)
            tu_p = np.asarray(clf.predict_proba(x_tu_s)[:, 1], dtype=np.float64)
            tu_nll = binary_prob_metrics(yu_j, tu_p)["log_loss"]
            if tu_nll < best_tu_nll:
                best_tu_nll = tu_nll
                best_c = c_val
                best_clf = copy.deepcopy(clf)

        assert best_clf is not None
        ev_probs[:, j] = np.asarray(best_clf.predict_proba(x_ev_s)[:, 1], dtype=np.float64)
        extras.append({"best_c": best_c, "tune_log_loss": best_tu_nll})

    # Continuous Delta-NW_60s Ridge regression
    y_nw_tu = y_nw_tu_eff
    best_alpha = float(alpha_grid[0])
    best_mse = float("inf")
    best_reg: Ridge | None = None
    for alpha in alpha_grid:
        reg = Ridge(alpha=float(alpha))
        reg.fit(x_tr_s, y_nw_tr)
        tu_pred = np.asarray(reg.predict(x_tu_s), dtype=np.float64)
        mse = float(np.mean((tu_pred - y_nw_tu) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_reg = reg

    assert best_reg is not None
    ev_nw_pred = np.asarray(best_reg.predict(x_ev_s), dtype=np.float64)
    if out_preds is not None:
        out_preds["eval_obj_probs"] = ev_probs
        out_preds["eval_nw_pred"] = ev_nw_pred
    metrics = _compute_b4b_metrics_with_ci(
        y_obj_eval,
        ev_probs,
        y_nw_eval,
        ev_nw_pred,
        eval_series,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        per_obj_extra=extras,
    )
    return {
        "label_fraction": label_fraction,
        "n_train": int(x_tr.shape[0]),
        "n_tune": int(x_tu.shape[0]),
        "feature_dim": int(x_tr.shape[1]),
        "delta_nw_best_alpha": best_alpha,
        **metrics,
    }


@final
class ResMLPProbe(nn.Module):
    """2-layer Pre-LN SwiGLU Residual MLP over frozen multi-scale causal features."""

    def __init__(
        self,
        in_dim: int,
        *,
        hidden_dim: int = 256,
        num_objectives: int = 8,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = SwiGLUFFN(hidden_dim, hidden_mult=2.0, dropout=dropout)
        self.block2 = SwiGLUFFN(hidden_dim, hidden_mult=2.0, dropout=dropout)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.obj_head = nn.Linear(hidden_dim, num_objectives)
        self.nw_head = nn.Linear(hidden_dim, 1)

    @override
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.out_norm(h)
        return self.obj_head(h), self.nw_head(h).squeeze(-1)


def train_eval_b4b_resmlp_probe(
    x_train: NDArray[np.floating],
    y_obj_train: NDArray[np.int64],
    y_nw_train: NDArray[np.floating],
    train_series: Sequence[str],
    x_tune: NDArray[np.floating],
    y_obj_tune: NDArray[np.int64],
    y_nw_tune: NDArray[np.floating],
    x_eval: NDArray[np.floating],
    y_obj_eval: NDArray[np.int64],
    y_nw_eval: NDArray[np.floating],
    eval_series: Sequence[str],
    *,
    label_fraction: float = 1.0,
    device: torch.device,
    hidden_dim: int = 256,
    hp_grid: Sequence[tuple[float, float, float]] = (
        (1e-3, 1e-2, 0.25),
        (5e-4, 2e-2, 0.30),
        (1e-3, 5e-2, 0.35),
    ),
    epochs: int = 25,
    patience: int = 5,
    batch_size: int = 512,
    nw_loss_weight: float = 0.25,
    seed: int = 0,
    bootstrap_resamples: int = 2000,
    tune_series: Sequence[str] | None = None,
    out_preds: dict[str, NDArray[np.float64]] | None = None,
) -> dict[str, object]:
    """Train 2-layer SwiGLU ResMLP over frozen causal features with strict train_tune selection."""
    mask = series_subsample_mask(train_series, label_fraction, seed)
    x_tr_raw = np.asarray(x_train, dtype=np.float64)[mask]
    y_obj_tr = np.asarray(y_obj_train, dtype=np.float32)[mask]
    y_nw_tr_raw = np.asarray(y_nw_train, dtype=np.float64)[mask]

    if tune_series is not None and label_fraction < 0.999:
        tu_min = 2 if len(set(tune_series)) >= 2 else 1
        tu_mask = series_subsample_mask(tune_series, label_fraction, seed + 1009, min_series=tu_min)
        x_tu_raw = np.asarray(x_tune, dtype=np.float64)[tu_mask]
        y_obj_tu_raw = np.asarray(y_obj_tune, dtype=np.float32)[tu_mask]
        y_nw_tu_raw = np.asarray(y_nw_tune, dtype=np.float64)[tu_mask]
    else:
        x_tu_raw = np.asarray(x_tune, dtype=np.float64)
        y_obj_tu_raw = np.asarray(y_obj_tune, dtype=np.float32)
        y_nw_tu_raw = np.asarray(y_nw_tune, dtype=np.float64)

    scaler = StandardScaler()
    x_tr_s = np.asarray(scaler.fit_transform(x_tr_raw), dtype=np.float32)
    x_tu_s = np.asarray(scaler.transform(x_tu_raw), dtype=np.float32)
    x_ev_s = np.asarray(scaler.transform(np.asarray(x_eval, dtype=np.float64)), dtype=np.float32)

    nw_mean = float(np.mean(y_nw_tr_raw))
    nw_std = max(1e-6, float(np.std(y_nw_tr_raw)))
    y_nw_tr = ((y_nw_tr_raw - nw_mean) / nw_std).astype(np.float32)
    y_nw_tu = ((y_nw_tu_raw - nw_mean) / nw_std).astype(np.float32)
    y_obj_tu = y_obj_tu_raw

    bce_fn = nn.BCEWithLogitsLoss()
    huber_fn = nn.SmoothL1Loss(beta=1.0)
    n_tr = x_tr_s.shape[0]
    n_tu = x_tu_s.shape[0]
    n_ev = x_ev_s.shape[0]
    in_dim = x_tr_s.shape[1]

    best_tune_loss = float("inf")
    best_hp: dict[str, float | int] = {}
    best_state: dict[str, torch.Tensor] | None = None

    for cfg_idx, (lr, wd, drop) in enumerate(hp_grid):
        seed_everything(seed + cfg_idx * 17, deterministic_algorithms=False)
        probe = ResMLPProbe(
            in_dim,
            hidden_dim=hidden_dim,
            num_objectives=y_obj_tr.shape[1],
            dropout=drop,
        ).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        cfg_best_loss = float("inf")
        cfg_best_epoch = 0
        cfg_best_state: dict[str, torch.Tensor] | None = None
        stale = 0
        rng = np.random.default_rng(seed + cfg_idx * 31)

        for ep in range(epochs):
            probe.train()
            order = rng.permutation(n_tr)
            for i0 in range(0, n_tr, batch_size):
                idx = order[i0 : i0 + batch_size]
                xb = torch.from_numpy(x_tr_s[idx]).to(device, non_blocking=True)
                yob = torch.from_numpy(y_obj_tr[idx]).to(device, non_blocking=True)
                ynw = torch.from_numpy(y_nw_tr[idx]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits, nw_hat = probe(xb)
                loss = bce_fn(logits, yob) + nw_loss_weight * huber_fn(nw_hat, ynw)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                opt.step()
            sched.step()

            probe.eval()
            tu_loss_sum = 0.0
            with torch.inference_mode():
                for i0 in range(0, n_tu, batch_size):
                    xb = torch.from_numpy(x_tu_s[i0 : i0 + batch_size]).to(device)
                    yob = torch.from_numpy(y_obj_tu[i0 : i0 + batch_size]).to(device)
                    ynw = torch.from_numpy(y_nw_tu[i0 : i0 + batch_size]).to(device)
                    logits, nw_hat = probe(xb)
                    bloss = float(
                        (bce_fn(logits, yob) + nw_loss_weight * huber_fn(nw_hat, ynw)).item()
                    )
                    tu_loss_sum += bloss * float(xb.shape[0])
            tu_loss = tu_loss_sum / float(max(1, n_tu))

            if tu_loss < cfg_best_loss - 1e-5:
                cfg_best_loss = tu_loss
                cfg_best_epoch = ep + 1
                cfg_best_state = {
                    k: v.detach().cpu().clone() for k, v in probe.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        if cfg_best_loss < best_tune_loss and cfg_best_state is not None:
            best_tune_loss = cfg_best_loss
            best_state = cfg_best_state
            best_hp = {
                "lr": lr,
                "weight_decay": wd,
                "dropout": drop,
                "best_epoch": cfg_best_epoch,
                "tune_loss": cfg_best_loss,
            }

    assert best_state is not None
    final_probe = ResMLPProbe(
        in_dim,
        hidden_dim=hidden_dim,
        num_objectives=y_obj_tr.shape[1],
        dropout=float(best_hp["dropout"]),
    ).to(device)
    final_probe.load_state_dict(best_state)
    final_probe.eval()

    ev_prob_chunks: list[NDArray[np.float64]] = []
    ev_nw_chunks: list[NDArray[np.float64]] = []
    with torch.inference_mode():
        for i0 in range(0, n_ev, batch_size):
            xb = torch.from_numpy(x_ev_s[i0 : i0 + batch_size]).to(device)
            logits, nw_hat = final_probe(xb)
            ev_prob_chunks.append(torch.sigmoid(logits).cpu().numpy().astype(np.float64))
            ev_nw_chunks.append((nw_hat.cpu().numpy().astype(np.float64) * nw_std) + nw_mean)

    ev_probs = np.concatenate(ev_prob_chunks, axis=0)
    ev_nw_pred = np.concatenate(ev_nw_chunks, axis=0)
    if out_preds is not None:
        out_preds["eval_obj_probs"] = ev_probs
        out_preds["eval_nw_pred"] = ev_nw_pred
    metrics = _compute_b4b_metrics_with_ci(
        y_obj_eval,
        ev_probs,
        y_nw_eval,
        ev_nw_pred,
        eval_series,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    return {
        "label_fraction": label_fraction,
        "n_train": int(n_tr),
        "n_tune": int(n_tu),
        "hidden_dim": hidden_dim,
        "best_hp": best_hp,
        **metrics,
    }


@final
class AttentiveVAEPProbe(nn.Module):
    """Strictly causal multi-head cross-attention pooling probe over frozen (U_k, F_k) sequences."""

    def __init__(
        self,
        d_seg: int,
        d_frame: int,
        *,
        d_probe: int = 256,
        num_queries: int = 4,
        num_heads: int = 4,
        num_objectives: int = 8,
        max_window_s: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if d_probe % num_heads != 0:
            raise ValueError(f"d_probe ({d_probe}) must be divisible by num_heads ({num_heads})")
        self.d_seg = d_seg
        self.d_frame = d_frame
        self.d_probe = d_probe
        self.num_queries = num_queries
        self.num_heads = num_heads
        self.head_dim = d_probe // num_heads
        self.max_window_s = max_window_s

        self.in_norm = nn.LayerNorm(d_seg + d_frame)
        self.in_proj = nn.Linear(d_seg + d_frame, d_probe)
        self.lag_emb = nn.Embedding(max_window_s, d_probe)

        self.queries = nn.Parameter(torch.randn(1, num_queries, d_probe) * 0.02)
        self.q_norm = nn.LayerNorm(d_probe)
        self.kv_norm = nn.LayerNorm(d_probe)
        self.q_proj = nn.Linear(d_probe, d_probe)
        self.kv_proj = nn.Linear(d_probe, 2 * d_probe)
        self.attn_proj = nn.Linear(d_probe, d_probe)
        self.attn_drop_p = float(dropout)
        self.drop = nn.Dropout(dropout)

        fuse_in_dim = num_queries * d_probe + 2 * d_seg
        self.fuse_proj = nn.Sequential(
            nn.LayerNorm(fuse_in_dim),
            nn.Linear(fuse_in_dim, d_probe),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = SwiGLUFFN(d_probe, hidden_mult=2.0, dropout=dropout)
        self.res2 = SwiGLUFFN(d_probe, hidden_mult=2.0, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_probe)
        self.obj_head = nn.Linear(d_probe, num_objectives)
        self.nw_head = nn.Linear(d_probe, 1)

    @override
    def forward(
        self,
        seq_u: torch.Tensor,
        frame_f: torch.Tensor,
        *,
        query_step: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass strictly restricted to steps 0..query_step (default W-1)."""
        bsz, win_len, _ = seq_u.shape
        q_step = (win_len - 1) if query_step is None else int(query_step)
        if not (0 <= q_step < win_len):
            raise ValueError(f"query_step {q_step} out of range for window length {win_len}")

        # Slice strictly up to q_step so future tokens t' > q_step can never leak.
        u_vis = seq_u[:, : q_step + 1, :]
        f_vis = frame_f[:, : q_step + 1, :]
        vis_len = q_step + 1

        tokens = self.in_proj(self.in_norm(torch.cat([u_vis, f_vis], dim=-1)))
        lags = torch.arange(q_step, -1, -1, device=seq_u.device, dtype=torch.long).clamp(
            0, self.max_window_s - 1
        )
        tokens = tokens + self.lag_emb(lags)[None, :, :]

        q = self.q_proj(self.q_norm(self.queries.expand(bsz, -1, -1)))
        k, v = self.kv_proj(self.kv_norm(tokens)).chunk(2, dim=-1)

        nh = self.num_heads
        hd = self.head_dim
        q = q.view(bsz, self.num_queries, nh, hd).transpose(1, 2)
        k = k.view(bsz, vis_len, nh, hd).transpose(1, 2)
        v = v.view(bsz, vis_len, nh, hd).transpose(1, 2)

        pooled = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop_p if self.training else 0.0,
        )
        pooled = pooled.transpose(1, 2).contiguous().view(bsz, self.num_queries, self.d_probe)
        pooled = self.drop(self.attn_proj(pooled)).reshape(bsz, self.num_queries * self.d_probe)

        u_last = u_vis[:, -1, :]
        u_delta = u_last - u_vis[:, 0, :]
        h = self.fuse_proj(torch.cat([pooled, u_last, u_delta], dim=-1))
        h = self.res1(h)
        h = self.res2(h)
        h = self.out_norm(h)
        return self.obj_head(h), self.nw_head(h).squeeze(-1)


def train_eval_b4b_attentive_probe(
    seq_u_train: NDArray[np.floating],
    frame_f_train: NDArray[np.floating],
    y_obj_train: NDArray[np.int64],
    y_nw_train: NDArray[np.floating],
    train_series: Sequence[str],
    seq_u_tune: NDArray[np.floating],
    frame_f_tune: NDArray[np.floating],
    y_obj_tune: NDArray[np.int64],
    y_nw_tune: NDArray[np.floating],
    seq_u_eval: NDArray[np.floating],
    frame_f_eval: NDArray[np.floating],
    y_obj_eval: NDArray[np.int64],
    y_nw_eval: NDArray[np.floating],
    eval_series: Sequence[str],
    *,
    label_fraction: float = 1.0,
    device: torch.device,
    d_probe: int = 256,
    num_queries: int = 4,
    num_heads: int = 4,
    hp_grid: Sequence[tuple[float, float, float]] = (
        (1e-3, 1e-2, 0.20),
        (5e-4, 2e-2, 0.25),
        (1e-3, 5e-2, 0.30),
    ),
    epochs: int = 20,
    patience: int = 5,
    batch_size: int = 256,
    nw_loss_weight: float = 0.25,
    seed: int = 0,
    bootstrap_resamples: int = 2000,
    tune_series: Sequence[str] | None = None,
    out_preds: dict[str, NDArray[np.float64]] | None = None,
) -> dict[str, object]:
    """Train & evaluate strictly causal AttentiveVAEPProbe with mini-batch fp16->fp32 casting."""
    mask = series_subsample_mask(train_series, label_fraction, seed)
    tr_indices = np.flatnonzero(mask)
    y_obj_tr = np.asarray(y_obj_train, dtype=np.float32)[tr_indices]
    y_nw_tr_raw = np.asarray(y_nw_train, dtype=np.float64)[tr_indices]

    if tune_series is not None and label_fraction < 0.999:
        tu_min = 2 if len(set(tune_series)) >= 2 else 1
        tu_mask = series_subsample_mask(tune_series, label_fraction, seed + 1009, min_series=tu_min)
        tu_indices = np.flatnonzero(tu_mask)
        seq_u_tu_eff = seq_u_tune[tu_indices]
        frame_f_tu_eff = frame_f_tune[tu_indices]
        y_obj_tu = np.asarray(y_obj_tune, dtype=np.float32)[tu_indices]
        y_nw_tu_raw = np.asarray(y_nw_tune, dtype=np.float64)[tu_indices]
    else:
        seq_u_tu_eff = seq_u_tune
        frame_f_tu_eff = frame_f_tune
        y_obj_tu = np.asarray(y_obj_tune, dtype=np.float32)
        y_nw_tu_raw = np.asarray(y_nw_tune, dtype=np.float64)

    nw_mean = float(np.mean(y_nw_tr_raw))
    nw_std = max(1e-6, float(np.std(y_nw_tr_raw)))
    y_nw_tr = ((y_nw_tr_raw - nw_mean) / nw_std).astype(np.float32)
    y_nw_tu = ((y_nw_tu_raw - nw_mean) / nw_std).astype(np.float32)

    d_seg = int(seq_u_train.shape[2])
    d_frame = int(frame_f_train.shape[2])
    max_win = max(64, int(seq_u_train.shape[1]) + 4)
    n_tr = int(tr_indices.size)
    n_tu = int(seq_u_tu_eff.shape[0])
    n_ev = int(seq_u_eval.shape[0])

    bce_fn = nn.BCEWithLogitsLoss()
    huber_fn = nn.SmoothL1Loss(beta=1.0)

    best_tune_loss = float("inf")
    best_hp: dict[str, float | int] = {}
    best_state: dict[str, torch.Tensor] | None = None

    # On CUDA, preload fp16 train/tune sequences on GPU and cast to fp32 per mini-batch
    # to eliminate repeated CPU->GPU fp32 PCIe transfers; free deterministically in finally.
    preload_cuda = device.type == "cuda"
    u_tr_dev: torch.Tensor | None = None
    f_tr_dev: torch.Tensor | None = None
    y_obj_tr_dev: torch.Tensor | None = None
    y_nw_tr_dev: torch.Tensor | None = None
    u_tu_dev: torch.Tensor | None = None
    f_tu_dev: torch.Tensor | None = None
    y_obj_tu_dev: torch.Tensor | None = None
    y_nw_tu_dev: torch.Tensor | None = None

    try:
        if preload_cuda:
            u_tr_dev = torch.from_numpy(
                np.ascontiguousarray(seq_u_train[tr_indices], dtype=np.float16)
            ).to(device)
            f_tr_dev = torch.from_numpy(
                np.ascontiguousarray(frame_f_train[tr_indices], dtype=np.float16)
            ).to(device)
            y_obj_tr_dev = torch.from_numpy(y_obj_tr).to(device)
            y_nw_tr_dev = torch.from_numpy(y_nw_tr).to(device)
            u_tu_dev = torch.from_numpy(np.ascontiguousarray(seq_u_tu_eff, dtype=np.float16)).to(
                device
            )
            f_tu_dev = torch.from_numpy(np.ascontiguousarray(frame_f_tu_eff, dtype=np.float16)).to(
                device
            )
            y_obj_tu_dev = torch.from_numpy(y_obj_tu).to(device)
            y_nw_tu_dev = torch.from_numpy(y_nw_tu).to(device)

        for cfg_idx, (lr, wd, drop) in enumerate(hp_grid):
            seed_everything(seed + cfg_idx * 23, deterministic_algorithms=False)
            probe = AttentiveVAEPProbe(
                d_seg,
                d_frame,
                d_probe=d_probe,
                num_queries=num_queries,
                num_heads=num_heads,
                num_objectives=y_obj_tr.shape[1],
                max_window_s=max_win,
                dropout=drop,
            ).to(device)
            opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

            cfg_best_loss = float("inf")
            cfg_best_epoch = 0
            cfg_best_state: dict[str, torch.Tensor] | None = None
            stale = 0
            rng = np.random.default_rng(seed + cfg_idx * 41)

            for ep in range(epochs):
                probe.train()
                perm = rng.permutation(n_tr)
                for i0 in range(0, n_tr, batch_size):
                    local_idx = perm[i0 : i0 + batch_size]
                    if (
                        preload_cuda
                        and u_tr_dev is not None
                        and f_tr_dev is not None
                        and y_obj_tr_dev is not None
                        and y_nw_tr_dev is not None
                    ):
                        idx_t = torch.from_numpy(local_idx).to(device, dtype=torch.long)
                        ub = u_tr_dev.index_select(0, idx_t).float()
                        fb = f_tr_dev.index_select(0, idx_t).float()
                        yob = y_obj_tr_dev.index_select(0, idx_t)
                        ynw = y_nw_tr_dev.index_select(0, idx_t)
                    else:
                        src_idx = tr_indices[local_idx]
                        ub = (
                            torch.from_numpy(
                                np.ascontiguousarray(seq_u_train[src_idx], dtype=np.float16)
                            )
                            .to(device, non_blocking=True)
                            .float()
                        )
                        fb = (
                            torch.from_numpy(
                                np.ascontiguousarray(frame_f_train[src_idx], dtype=np.float16)
                            )
                            .to(device, non_blocking=True)
                            .float()
                        )
                        yob = torch.from_numpy(y_obj_tr[local_idx]).to(device, non_blocking=True)
                        ynw = torch.from_numpy(y_nw_tr[local_idx]).to(device, non_blocking=True)

                    opt.zero_grad(set_to_none=True)
                    logits, nw_hat = probe(ub, fb)
                    loss = bce_fn(logits, yob) + nw_loss_weight * huber_fn(nw_hat, ynw)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                    opt.step()
                sched.step()

                probe.eval()
                tu_loss_sum = 0.0
                with torch.inference_mode():
                    for i0 in range(0, n_tu, batch_size):
                        i1 = min(n_tu, i0 + batch_size)
                        if (
                            preload_cuda
                            and u_tu_dev is not None
                            and f_tu_dev is not None
                            and y_obj_tu_dev is not None
                            and y_nw_tu_dev is not None
                        ):
                            ub = u_tu_dev[i0:i1].float()
                            fb = f_tu_dev[i0:i1].float()
                            yob = y_obj_tu_dev[i0:i1]
                            ynw = y_nw_tu_dev[i0:i1]
                        else:
                            ub = (
                                torch.from_numpy(
                                    np.ascontiguousarray(seq_u_tu_eff[i0:i1], dtype=np.float16)
                                )
                                .to(device)
                                .float()
                            )
                            fb = (
                                torch.from_numpy(
                                    np.ascontiguousarray(frame_f_tu_eff[i0:i1], dtype=np.float16)
                                )
                                .to(device)
                                .float()
                            )
                            yob = torch.from_numpy(y_obj_tu[i0:i1]).to(device)
                            ynw = torch.from_numpy(y_nw_tu[i0:i1]).to(device)
                        logits, nw_hat = probe(ub, fb)
                        bloss = float(
                            (bce_fn(logits, yob) + nw_loss_weight * huber_fn(nw_hat, ynw)).item()
                        )
                        tu_loss_sum += bloss * float(ub.shape[0])
                tu_loss = tu_loss_sum / float(max(1, n_tu))

                if tu_loss < cfg_best_loss - 1e-5:
                    cfg_best_loss = tu_loss
                    cfg_best_epoch = ep + 1
                    cfg_best_state = {
                        k: v.detach().cpu().clone() for k, v in probe.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        break

            if cfg_best_loss < best_tune_loss and cfg_best_state is not None:
                best_tune_loss = cfg_best_loss
                best_state = cfg_best_state
                best_hp = {
                    "lr": lr,
                    "weight_decay": wd,
                    "dropout": drop,
                    "best_epoch": cfg_best_epoch,
                    "tune_loss": cfg_best_loss,
                }
    finally:
        del u_tr_dev, f_tr_dev, y_obj_tr_dev, y_nw_tr_dev
        del u_tu_dev, f_tu_dev, y_obj_tu_dev, y_nw_tu_dev
        if preload_cuda:
            torch.cuda.empty_cache()

    assert best_state is not None
    final_probe = AttentiveVAEPProbe(
        d_seg,
        d_frame,
        d_probe=d_probe,
        num_queries=num_queries,
        num_heads=num_heads,
        num_objectives=y_obj_tr.shape[1],
        max_window_s=max_win,
        dropout=float(best_hp["dropout"]),
    ).to(device)
    final_probe.load_state_dict(best_state)
    final_probe.eval()

    ev_prob_chunks: list[NDArray[np.float64]] = []
    ev_nw_chunks: list[NDArray[np.float64]] = []
    with torch.inference_mode():
        for i0 in range(0, n_ev, batch_size):
            i1 = min(n_ev, i0 + batch_size)
            ub = (
                torch.from_numpy(np.ascontiguousarray(seq_u_eval[i0:i1], dtype=np.float16))
                .to(device, non_blocking=True)
                .float()
            )
            fb = (
                torch.from_numpy(np.ascontiguousarray(frame_f_eval[i0:i1], dtype=np.float16))
                .to(device, non_blocking=True)
                .float()
            )
            logits, nw_hat = final_probe(ub, fb)
            ev_prob_chunks.append(torch.sigmoid(logits).cpu().numpy().astype(np.float64))
            ev_nw_chunks.append((nw_hat.cpu().numpy().astype(np.float64) * nw_std) + nw_mean)

    ev_probs = np.concatenate(ev_prob_chunks, axis=0)
    ev_nw_pred = np.concatenate(ev_nw_chunks, axis=0)
    if out_preds is not None:
        out_preds["eval_obj_probs"] = ev_probs
        out_preds["eval_nw_pred"] = ev_nw_pred
    metrics = _compute_b4b_metrics_with_ci(
        y_obj_eval,
        ev_probs,
        y_nw_eval,
        ev_nw_pred,
        eval_series,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    return {
        "label_fraction": label_fraction,
        "n_train": n_tr,
        "n_tune": n_tu,
        "d_probe": d_probe,
        "num_queries": num_queries,
        "num_heads": num_heads,
        "best_hp": best_hp,
        **metrics,
    }


# ---------------------------------------------------------------------------
# 4. B3 Style Suite Zero-Retrain (Phase-GeM, ConfounderProjector, VLAD+Markov)
# ---------------------------------------------------------------------------
def signed_gem_pool(seg_embs: NDArray[np.floating], p: float = 3.0) -> NDArray[np.float32]:
    """Signed Generalized Mean (GeM) pooling over a sequence of segment embeddings (M, D)."""
    x = np.asarray(seg_embs, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array (M, D), got {x.shape}")
    powered = np.sign(x) * np.power(np.abs(x), p)
    mean_p = np.mean(powered, axis=0)
    pooled = np.sign(mean_p) * np.power(np.abs(mean_p), 1.0 / p)
    return np.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def aggregate_phase_gem(
    seg_embs: NDArray[np.floating],
    seg_times_s: NDArray[np.floating],
    *,
    p: float = 3.0,
) -> NDArray[np.float32]:
    """Phase-Stratified Signed GeM across Early [0,600s), Mid [600,1500s), Late [1500s,inf).

    Each active phase is L2-normalized independently; missing phases (e.g. short matches)
    receive zero vectors and the full concatenated representation is cleanly L2-normalized.
    """
    x = np.asarray(seg_embs, dtype=np.float64)
    t = np.asarray(seg_times_s, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != t.shape[0] or x.shape[0] == 0:
        raise ValueError("seg_embs (M, D) and seg_times_s (M,) must be non-empty and aligned")

    d = x.shape[1]
    bounds: tuple[tuple[float, float], ...] = (
        (-float("inf"), 600.0),
        (600.0, 1500.0),
        (1500.0, float("inf")),
    )
    parts: list[NDArray[np.float32]] = []
    for lo, hi in bounds:
        mask = (t >= lo) & (t < hi)
        if bool(np.any(mask)):
            v = signed_gem_pool(x[mask], p=p)
            parts.append(l2_normalize_rows(v))
        else:
            parts.append(np.zeros((d,), dtype=np.float32))

    return l2_normalize_rows(np.concatenate(parts, axis=0))


@final
class ConfounderProjector:
    """Train-fitted orthogonal linear confounder subspace eraser (leak-free at inference).

    Estimates the linear subspace in embedding space explained by standardized confounders
    via ridge-stabilized least squares (C_s -> X_c) strictly on train, then projects any
    new embedding X orthogonal to that subspace without requiring confounders at test time.
    """

    def __init__(
        self,
        *,
        ridge_alpha: float | None = None,
        max_proj_dims: int = 32,
        scale_binary: bool = False,
        whiten_after: bool = False,
        whiten_alpha: float = 0.5,
        l2_normalize: bool = True,
    ) -> None:
        self.ridge_alpha = None if ridge_alpha is None else max(1e-6, float(ridge_alpha))
        self.max_proj_dims = max(1, int(max_proj_dims))
        self.scale_binary = scale_binary
        self.whiten_after = whiten_after
        self.whiten_alpha = float(whiten_alpha)
        self.l2_normalize = l2_normalize

        self._x_mean: NDArray[np.float64] | None = None
        self._basis: NDArray[np.float64] | None = None  # (r, D) orthonormal rows
        self._whiten: WhiteningTransform | None = None
        self._input_dim: int = 0

    def fit(
        self,
        x_train: NDArray[np.floating],
        confounders_train: NDArray[np.floating],
    ) -> ConfounderProjector:
        """Fit confounder subspace basis strictly on training representations and confounders.

        Uses reduced QR on standardized confounders so SVD operates on (min(N, K), D) rather
        than (N, D), avoiding O(N D) materialization and O(N^2 D) SVD blowups for large D.
        """
        x = np.asarray(x_train, dtype=np.float64)
        c = np.asarray(confounders_train, dtype=np.float64)
        if x.ndim != 2 or c.ndim != 2 or x.shape[0] != c.shape[0] or x.shape[0] < 2:
            raise ValueError("x_train and confounders_train must be aligned 2D arrays with N >= 2")

        n, d = x.shape
        k = c.shape[1]
        self._input_dim = d
        self._x_mean = np.mean(x, axis=0, keepdims=True)
        xc = x - self._x_mean

        c_mean = np.mean(c, axis=0, keepdims=True)
        c_centered = c - c_mean
        c_std = np.std(c, axis=0, keepdims=True)
        if self.scale_binary:
            cs = np.where(c_std > 1e-12, c_centered / np.maximum(c_std, 1e-12), 0.0)
        else:
            # Center binary {0, 1} indicators without 1/std blowup on rare heroes;
            # standardize continuous confounders normally.
            is_binary = np.all((np.abs(c) <= 1e-6) | (np.abs(c - 1.0) <= 1e-6), axis=0)
            scale = np.where(is_binary[None, :], 1.0, np.where(c_std > 1e-12, c_std, 1.0))
            cs = np.where(c_std > 1e-12, c_centered / scale, 0.0)

        alpha = max(100.0, 0.05 * float(n)) if self.ridge_alpha is None else self.ridge_alpha
        # Ridge-stabilized regression C_s -> X_c (strictly SPD system, zero singularity risk).
        gram = (cs.T @ cs) + alpha * np.eye(k, dtype=np.float64)
        rhs = cs.T @ xc  # (K, D)
        coef = np.linalg.solve(gram, rhs)  # (K, D)

        # Exact reduced QR avoids materializing (N, D) x_hat = cs @ coef:
        # cs @ coef = Q @ (R @ coef) with Q^T Q = I -> identical singular values & right vectors.
        _, r_c = np.linalg.qr(cs, mode="reduced")  # r_c: (min(N, K), K)
        _, svals, vt = np.linalg.svd(r_c @ coef, full_matrices=False)
        s_max = float(svals[0]) if svals.size > 0 else 0.0
        if s_max > 1e-12:
            active = int(np.sum(svals > max(1e-12, 1e-6 * s_max)))
            r = min(self.max_proj_dims, active, max(0, d - 1))
            self._basis = vt[:r].copy() if r > 0 else np.zeros((0, d), dtype=np.float64)
        else:
            self._basis = np.zeros((0, d), dtype=np.float64)

        if self.whiten_after:
            x_proj = self._project_centered(xc)
            self._whiten = WhiteningTransform(
                mode="soft_whiten",
                whiten_alpha=self.whiten_alpha,
                l2_normalize=self.l2_normalize,
            ).fit(x_proj)
        else:
            self._whiten = None
        return self

    def _project_centered(self, xc: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._basis is not None and self._basis.shape[0] > 0:
            return xc - (xc @ self._basis.T) @ self._basis
        return xc

    def transform(self, x: NDArray[np.floating]) -> NDArray[np.float32]:
        """Project embeddings orthogonal to train-fitted confounder subspace."""
        if self._x_mean is None:
            raise RuntimeError("ConfounderProjector must be fitted before transform()")
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self._input_dim:
            raise ValueError(f"Expected shape (N, {self._input_dim}), got {arr.shape}")
        if arr.shape[0] == 0:
            return np.zeros((0, self._input_dim), dtype=np.float32)

        out = self._project_centered(arr - self._x_mean)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        if self._whiten is not None:
            return self._whiten.transform(out)
        if self.l2_normalize:
            return l2_normalize_rows(out)
        return out.astype(np.float32)


@final
class VLADTransitionAggregator:
    """Train-fitted K-Means VLAD + IDF-weighted Markov transition bigram aggregator for B3."""

    def __init__(
        self,
        *,
        n_clusters: int = 32,
        soft_temp: float | None = None,
        max_fit_segments: int = 120_000,
        seed: int = 0,
    ) -> None:
        self.n_clusters = max(1, int(n_clusters))
        self.soft_temp = soft_temp
        self.max_fit_segments = max(100, int(max_fit_segments))
        self.seed = int(seed)

        self._centroids: NDArray[np.float32] | None = None  # (K_eff, D)
        self._idf: NDArray[np.float64] | None = None  # (K_eff, K_eff)
        self._dim: int = 0

    @property
    def effective_k(self) -> int:
        if self._centroids is None:
            return 0
        return int(self._centroids.shape[0])

    def _assign_codes(
        self, segs_norm: NDArray[np.float32]
    ) -> tuple[NDArray[np.int64], NDArray[np.float64] | None]:
        assert self._centroids is not None
        sims = segs_norm @ self._centroids.T  # (M, K)
        hard = np.argmax(sims, axis=1).astype(np.int64)
        if self.soft_temp is not None and self.soft_temp > 0.0:
            scaled = sims.astype(np.float64) / float(self.soft_temp)
            scaled -= np.max(scaled, axis=1, keepdims=True)
            probs = np.exp(scaled)
            probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
            return hard, probs
        return hard, None

    def fit(self, train_match_segments: Sequence[NDArray[np.floating]]) -> VLADTransitionAggregator:
        """Fit K-Means codebook and Markov bigram IDF weights strictly on train match segments."""
        non_empty = [
            l2_normalize_rows(np.asarray(s, dtype=np.float32))
            for s in train_match_segments
            if np.asarray(s).ndim == 2 and np.asarray(s).shape[0] > 0
        ]
        if not non_empty:
            raise ValueError("train_match_segments must contain at least one non-empty sequence")

        all_segs = np.concatenate(non_empty, axis=0)
        n_total, d = all_segs.shape
        self._dim = d

        if n_total > self.max_fit_segments:
            rng = np.random.default_rng(self.seed)
            sel = rng.choice(n_total, size=self.max_fit_segments, replace=False)
            fit_segs = all_segs[sel]
        else:
            fit_segs = all_segs

        k_eff = min(self.n_clusters, fit_segs.shape[0])
        if fit_segs.shape[0] > 20_000:
            km = MiniBatchKMeans(
                n_clusters=k_eff,
                batch_size=min(2048, fit_segs.shape[0]),
                n_init="auto",
                random_state=self.seed,
            )
            km.fit(fit_segs)
            centers = np.asarray(km.cluster_centers_, dtype=np.float32)
        else:
            km_exact = KMeans(n_clusters=k_eff, n_init="auto", random_state=self.seed)
            km_exact.fit(fit_segs)
            centers = np.asarray(km_exact.cluster_centers_, dtype=np.float32)

        self._centroids = l2_normalize_rows(centers)

        # Learn bigram IDF strictly from train sequences.
        df = np.zeros((k_eff, k_eff), dtype=np.float64)
        n_docs = 0
        for seq in non_empty:
            if seq.shape[0] < 2:
                continue
            n_docs += 1
            codes, _ = self._assign_codes(seq)
            seen = np.zeros((k_eff, k_eff), dtype=np.bool_)
            seen[codes[:-1], codes[1:]] = True
            df += seen.astype(np.float64)

        self._idf = np.log((1.0 + float(max(1, n_docs))) / (1.0 + df)) + 1.0
        return self

    def transform_match(
        self, seg_embs: NDArray[np.floating]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Encode one match (M, D) -> (power-normalized VLAD, Hellinger-normalized Transition)."""
        if self._centroids is None or self._idf is None:
            raise RuntimeError("VLADTransitionAggregator must be fitted before transform_match()")

        k_eff = self._centroids.shape[0]
        d = self._dim
        arr = np.asarray(seg_embs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != d:
            raise ValueError(f"Expected shape (M, {d}), got {arr.shape}")
        if arr.shape[0] == 0:
            return (
                np.zeros((k_eff * d,), dtype=np.float32),
                np.zeros((k_eff * k_eff,), dtype=np.float32),
            )

        segs_n = l2_normalize_rows(arr)
        codes, soft_probs = self._assign_codes(segs_n)

        # 1. Power-normalized VLAD (consistent soft/hard assignment)
        vlad = np.zeros((k_eff, d), dtype=np.float64)
        if soft_probs is not None:
            segs_f64 = segs_n.astype(np.float64)
            cents_f64 = self._centroids.astype(np.float64)
            for k_i in range(k_eff):
                w_k = soft_probs[:, k_i : k_i + 1]
                vlad[k_i] = np.sum(w_k * (segs_f64 - cents_f64[k_i]), axis=0)
        else:
            for k_i in range(k_eff):
                idx = np.flatnonzero(codes == k_i)
                if idx.size > 0:
                    vlad[k_i] = np.sum(segs_n[idx] - self._centroids[k_i], axis=0)
        vlad_flat = vlad.reshape(-1)
        vlad_pow = np.sign(vlad_flat) * np.sqrt(np.abs(vlad_flat))
        vlad_vec = l2_normalize_rows(vlad_pow)

        # 2. Hellinger-normalized IDF-weighted Markov transition bigram histogram
        if segs_n.shape[0] < 2:
            trans_vec = np.zeros((k_eff * k_eff,), dtype=np.float32)
        else:
            if soft_probs is not None:
                hist = soft_probs[:-1].T @ soft_probs[1:]
            else:
                hist = np.zeros((k_eff, k_eff), dtype=np.float64)
                np.add.at(hist, (codes[:-1], codes[1:]), 1.0)
            total = float(np.sum(hist))
            if total > 0.0:
                hist = (hist / total) * self._idf
                hist = np.sqrt(np.maximum(hist, 0.0))
                trans_vec = l2_normalize_rows(hist.reshape(-1))
            else:
                trans_vec = np.zeros((k_eff * k_eff,), dtype=np.float32)

        return vlad_vec, trans_vec

    def transform_all(
        self, match_segments: Sequence[NDArray[np.floating]]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Transform a list of match segment arrays -> (vlad_mat, trans_mat)."""
        vlads: list[NDArray[np.float32]] = []
        trans: list[NDArray[np.float32]] = []
        for segs in match_segments:
            v, t = self.transform_match(segs)
            vlads.append(v)
            trans.append(t)
        return np.stack(vlads, axis=0), np.stack(trans, axis=0)


def combine_b3_representations(
    blocks: Sequence[NDArray[np.floating]],
    weights: Sequence[float] | None = None,
) -> NDArray[np.float32]:
    """L2-normalize each B3 representation block row-wise, weight, concat, and L2-normalize."""
    if not blocks:
        raise ValueError("blocks must be non-empty")
    ws = [1.0] * len(blocks) if weights is None else [float(w) for w in weights]
    if len(ws) != len(blocks):
        raise ValueError("weights length must match blocks length")
    parts = [l2_normalize_rows(b) * w for b, w in zip(blocks, ws, strict=True)]
    return l2_normalize_rows(np.concatenate(parts, axis=1))


def evaluate_b3_suite_entry(
    match_embeddings: NDArray[np.floating],
    records: Sequence[MatchStyleRecord],
    *,
    draft_embeddings: NDArray[np.floating],
    economy_embeddings: NDArray[np.floating],
    extra_cka_matrices: Mapping[str, NDArray[np.floating]] | None = None,
    stationary_window_days: float = 45.0,
    max_draft_jaccard: float = 0.20,
    max_duration_diff_s: int = 300,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Evaluate B3a and B3b with 95% series_group_id CIs on both R@5 and mAP + consistent CKA."""
    emb_n = l2_normalize_rows(match_embeddings)
    sim = (emb_n @ emb_n.T).astype(np.float64)

    def _hero_jaccard(a: frozenset[int], b: frozenset[int]) -> float:
        union = len(a | b)
        return float(len(a & b)) / float(union) if union > 0 else 0.0

    def _run_subset(confounder_controlled: bool) -> dict[str, object]:
        r5_vals: list[float] = []
        ap_vals: list[float] = []
        mrr_vals: list[float] = []
        q_series: list[str] = []

        for qi, qr in enumerate(records):
            if qr.team_id <= 0:
                continue
            scores = sim[qi]
            valid_mask = np.zeros(len(records), dtype=np.bool_)
            for gj, gr in enumerate(records):
                if gr.team_id <= 0:
                    continue
                if gr.match_id == qr.match_id or gr.series_group_id == qr.series_group_id:
                    continue
                if abs(gr.start_ts_days - qr.start_ts_days) > stationary_window_days:
                    continue
                if confounder_controlled:
                    if gr.won != qr.won:
                        continue
                    if abs(gr.duration_s - qr.duration_s) > max_duration_diff_s:
                        continue
                    if _hero_jaccard(qr.hero_ids, gr.hero_ids) > max_draft_jaccard:
                        continue
                valid_mask[gj] = True

            cand_idx = np.flatnonzero(valid_mask)
            if cand_idx.size == 0:
                continue
            cand_scores = scores[cand_idx]
            order = cand_idx[np.argsort(-cand_scores, kind="mergesort")]
            rels = [1.0 if records[gj].team_id == qr.team_id else 0.0 for gj in order.tolist()]
            if not any(r > 0.0 for r in rels):
                continue

            r5_vals.append(recall_at_k(rels, 5))
            ap_vals.append(average_precision_from_relevances(rels))
            mrr_vals.append(reciprocal_rank(rels))
            q_series.append(qr.series_group_id)

        if not q_series:
            return {"num_queries": 0}

        r5_ci: BootstrapCI = cluster_bootstrap_ci(
            r5_vals, q_series, num_resamples=bootstrap_resamples, seed=seed
        )
        map_ci: BootstrapCI = cluster_bootstrap_ci(
            ap_vals, q_series, num_resamples=bootstrap_resamples, seed=seed
        )
        return {
            "num_queries": len(q_series),
            "num_series": map_ci.n_series,
            "recall_at_5": r5_ci.mean,
            "recall_at_5_ci95": [r5_ci.ci_low, r5_ci.ci_high],
            "mAP": map_ci.mean,
            "mAP_ci95": [map_ci.ci_low, map_ci.ci_high],
            "mrr": float(np.mean(mrr_vals)),
        }

    out: dict[str, object] = {
        "b3a_cross_series": _run_subset(confounder_controlled=False),
        "b3b_confounder_controlled": _run_subset(confounder_controlled=True),
        # Compute Linear CKA on the exact L2-normalized match embeddings used for retrieval.
        "linear_cka_vs_draft": compute_linear_cka(emb_n, draft_embeddings),
        "linear_cka_vs_economy": compute_linear_cka(emb_n, economy_embeddings),
    }
    if extra_cka_matrices is not None:
        for key, mat in extra_cka_matrices.items():
            out[key] = compute_linear_cka(emb_n, mat)
    return out
