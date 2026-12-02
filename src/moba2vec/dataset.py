"""Fork-safe sharded .npy memmap dataset, SSL augmentations, and B2 perturbations (D3, D5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict, cast, final, override

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from moba2vec.config import read_json
from moba2vec.schema import (
    COORD_SCALE,
    COORD_SCALE_V2,
    DEFAULT_WINDOW_S,
    GLOBAL_MACRO_SHORTCUT_INDICES,
    GLOBAL_MACRO_SHORTCUT_INDICES_V2,
    GLOBAL_NETWORTH_INDICES,
    GLOBAL_NETWORTH_INDICES_V2,
    HERO_CL_ONLY_INDICES,
    HERO_CL_ONLY_INDICES_V2,
    HERO_INDEX,
    HERO_MACRO_SHORTCUT_INDICES,
    HERO_MACRO_SHORTCUT_INDICES_V2,
    HERO_NETWORTH_INDICES,
    HERO_NETWORTH_INDICES_V2,
    HERO_ST_ONLY_INDICES,
    HERO_ST_ONLY_INDICES_V2,
    MAP_INDEX,
    PREHORN_SECONDS,
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    apply_event_tag_mask_window,
    apply_t_swap_window,
    get_schema_dims,
    infer_schema_version,
)

ModalityMode = Literal["full", "st_only", "cl_only", "st_cl"]
B2PerturbationKind = Literal[
    "none",
    "temporal_drop",
    "spatial_jitter",
    "temporal_shift",
    "modality_dropout",
    "draft_mask",
]


class IndexedMatchMeta(TypedDict):
    """Per-match index record inside shards/<profile>/index.json."""

    match_id: int
    shard_id: int
    offset: int
    num_frames: int
    duration_s: int
    hero_ids: list[int]
    num_pauses: int
    max_death_error_s: float
    creepdeath_missing_frac: float


@dataclass(frozen=True)
class WindowArrays:
    """NumPy float32 window arrays for one (match_id, start_frame, window_s) slice."""

    hero_x: NDArray[np.float32]  # (W, 10, 64)
    map_x: NDArray[np.float32]  # (W, 48, 12)
    map_mask: NDArray[np.bool_]  # (W, 48)
    edges_cl: NDArray[np.float32]  # (W, 10, 10, 4)
    global_x: NDArray[np.float32]  # (W, 24)


@final
class _ShardHandle:
    """Lazy open_memmap handles for a single shard (opened per worker process)."""

    def __init__(self, shard_dir: Path) -> None:
        self.hero_x = np.lib.format.open_memmap(shard_dir / "hero_x.npy", mode="r")
        self.map_x = np.lib.format.open_memmap(shard_dir / "map_x.npy", mode="r")
        self.map_mask = np.lib.format.open_memmap(shard_dir / "map_mask.npy", mode="r")
        self.edges_cl = np.lib.format.open_memmap(shard_dir / "edges_cl.npy", mode="r")
        self.global_x = np.lib.format.open_memmap(shard_dir / "global_x.npy", mode="r")


@final
class ShardedMatchStore:
    """Fork-safe O(1) random-access reader over sharded .npy memmap files."""

    def __init__(self, shard_root: Path) -> None:
        self.shard_root = shard_root.expanduser().resolve()
        index_obj = read_json(self.shard_root / "index.json")
        raw_matches = cast(Mapping[str, IndexedMatchMeta], index_obj["matches"])
        self._matches: dict[int, IndexedMatchMeta] = {int(k): v for k, v in raw_matches.items()}
        self.schema_version: int = int(
            cast(int, index_obj.get("schema_version", SCHEMA_VERSION_V1))
        )
        def_h, def_m, def_g, def_t = get_schema_dims(self.schema_version)
        self.hero_dim: int = int(cast(int, index_obj.get("hero_dim", def_h)))
        self.map_dim: int = int(cast(int, index_obj.get("map_dim", def_m)))
        self.global_dim: int = int(cast(int, index_obj.get("global_dim", def_g)))
        self.max_map_tokens: int = int(cast(int, index_obj.get("max_map_tokens", def_t)))
        self._handles: dict[int, _ShardHandle] = {}

    @override
    def __getstate__(self) -> dict[str, object]:
        # Drop memmap handles before pickling across DataLoader workers (fork/spawn safe).
        return {
            "shard_root": self.shard_root,
            "_matches": self._matches,
            "schema_version": self.schema_version,
            "hero_dim": self.hero_dim,
            "map_dim": self.map_dim,
            "global_dim": self.global_dim,
            "max_map_tokens": self.max_map_tokens,
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        self.shard_root = cast(Path, state["shard_root"])
        self._matches = cast(dict[int, IndexedMatchMeta], state["_matches"])
        sv = int(cast(int, state.get("schema_version", SCHEMA_VERSION_V1)))
        def_h, def_m, def_g, def_t = get_schema_dims(sv)
        self.schema_version = sv
        self.hero_dim = int(cast(int, state.get("hero_dim", def_h)))
        self.map_dim = int(cast(int, state.get("map_dim", def_m)))
        self.global_dim = int(cast(int, state.get("global_dim", def_g)))
        self.max_map_tokens = int(cast(int, state.get("max_map_tokens", def_t)))
        self._handles = {}

    def _get_handle(self, shard_id: int) -> _ShardHandle:
        handle = self._handles.get(shard_id)
        if handle is None:
            handle = _ShardHandle(self.shard_root / f"shard_{shard_id:04d}")
            self._handles[shard_id] = handle
        return handle

    def match_ids(self) -> list[int]:
        return sorted(self._matches.keys())

    def has_match(self, match_id: int) -> bool:
        return match_id in self._matches

    def match_info(self, match_id: int) -> IndexedMatchMeta:
        return self._matches[match_id]

    def read_match(self, match_id: int) -> WindowArrays:
        meta = self._matches[match_id]
        return self.read_window(match_id, 0, meta["num_frames"])

    def read_window(self, match_id: int, start_frame: int, window_s: int) -> WindowArrays:
        meta = self._matches[match_id]
        n_frames = meta["num_frames"]
        s = max(0, min(start_frame, max(0, n_frames - window_s)))
        e = min(n_frames, s + window_s)
        h = self._get_handle(meta["shard_id"])
        o0 = meta["offset"] + s
        o1 = meta["offset"] + e

        hero = np.array(h.hero_x[o0:o1], dtype=np.float32, copy=True)
        m_x = np.array(h.map_x[o0:o1], dtype=np.float32, copy=True)
        m_mask = np.array(h.map_mask[o0:o1], dtype=np.bool_, copy=True)
        edges = np.array(h.edges_cl[o0:o1], dtype=np.float32, copy=True)
        glob = np.array(h.global_x[o0:o1], dtype=np.float32, copy=True)

        # Pad tail if match is shorter than window_s
        if hero.shape[0] < window_s:
            pad = window_s - hero.shape[0]
            hero = np.pad(hero, ((0, pad), (0, 0), (0, 0)), mode="edge")
            m_x = np.pad(m_x, ((0, pad), (0, 0), (0, 0)), mode="edge")
            m_mask = np.pad(m_mask, ((0, pad), (0, 0)), mode="edge")
            edges = np.pad(edges, ((0, pad), (0, 0), (0, 0), (0, 0)), mode="constant")
            glob = np.pad(glob, ((0, pad), (0, 0)), mode="edge")

        return WindowArrays(
            hero_x=hero,
            map_x=m_x,
            map_mask=m_mask,
            edges_cl=edges,
            global_x=glob,
        )


def apply_temporal_hold(win: WindowArrays, step_s: int) -> WindowArrays:
    """Simulate coarser API sampling rates (step_s=5 for 0.2 Hz, step_s=60 for 1/60 Hz)."""
    if step_s <= 1:
        return win
    w = int(win.hero_x.shape[0])
    idx = (np.arange(w) // step_s) * step_s
    return WindowArrays(
        hero_x=win.hero_x[idx].copy(),
        map_x=win.map_x[idx].copy(),
        map_mask=win.map_mask[idx].copy(),
        edges_cl=win.edges_cl[idx].copy(),
        global_x=win.global_x[idx].copy(),
    )


def apply_ablation_and_masks(
    win: WindowArrays,
    *,
    modality: ModalityMode = "full",
    drop_networth: bool = False,
    event_tag_masked: bool = False,
    temporal_step_s: int = 1,
) -> WindowArrays:
    """Apply modality ablation, confounder removal, Event-Tag-Masking, and rate downsampling."""
    out = apply_temporal_hold(win, temporal_step_s)
    hero = out.hero_x.copy()
    m_x = out.map_x.copy()
    m_mask = out.map_mask.copy()
    edges = out.edges_cl.copy()
    glob = out.global_x.copy()
    is_v2 = (
        infer_schema_version(int(hero.shape[-1]), int(m_x.shape[-1]), int(glob.shape[-1]))
        == SCHEMA_VERSION_V2
    )

    if modality == "st_only":
        cl_cols = HERO_CL_ONLY_INDICES_V2 if is_v2 else HERO_CL_ONLY_INDICES
        hero[:, :, list(cl_cols)] = 0.0
        m_x.fill(0.0)
        m_mask.fill(False)
        edges.fill(0.0)
    elif modality == "cl_only":
        st_cols = HERO_ST_ONLY_INDICES_V2 if is_v2 else HERO_ST_ONLY_INDICES
        hero[:, :, list(st_cols)] = 0.0
        m_x.fill(0.0)
        m_mask.fill(False)
    elif modality == "st_cl":
        m_x.fill(0.0)
        m_mask.fill(False)

    if drop_networth:
        nw_h = HERO_NETWORTH_INDICES_V2 if is_v2 else HERO_NETWORTH_INDICES
        nw_g = GLOBAL_NETWORTH_INDICES_V2 if is_v2 else GLOBAL_NETWORTH_INDICES
        hero[:, :, list(nw_h)] = 0.0
        glob[:, list(nw_g)] = 0.0

    if event_tag_masked:
        hero, m_x, m_mask, edges, glob = apply_event_tag_mask_window(hero, m_x, m_mask, edges, glob)

    return WindowArrays(
        hero_x=hero,
        map_x=m_x,
        map_mask=m_mask,
        edges_cl=edges,
        global_x=glob,
    )


def apply_b2_perturbation(
    win: WindowArrays,
    kind: B2PerturbationKind,
    severity: int,
    rng: np.random.Generator,
) -> WindowArrays:
    """Apply Benchmark 2 (Play2vec-style) perturbations at severity level 1, 2, or 3."""
    if kind == "none" or kind == "draft_mask":
        return win
    if severity not in (1, 2, 3):
        raise ValueError(f"Severity must be 1, 2, or 3, got {severity}")

    hero = win.hero_x.copy()
    m_x = win.map_x.copy()
    m_mask = win.map_mask.copy()
    edges = win.edges_cl.copy()
    glob = win.global_x.copy()
    w = int(hero.shape[0])

    if kind == "temporal_drop":
        drop_p = (0.20, 0.40, 0.60)[severity - 1]
        keep = rng.random(w) >= drop_p
        keep[0] = True
        last_valid = 0
        for t in range(w):
            if keep[t]:
                last_valid = t
            else:
                hero[t] = hero[last_valid]
                m_x[t] = m_x[last_valid]
                m_mask[t] = m_mask[last_valid]
                edges[t] = 0.0
                glob[t] = glob[last_valid]
    elif kind == "spatial_jitter":
        is_v2 = (
            infer_schema_version(int(hero.shape[-1]), int(m_x.shape[-1]), int(glob.shape[-1]))
            == SCHEMA_VERSION_V2
        )
        c_scale = COORD_SCALE_V2 if is_v2 else COORD_SCALE
        sigma = (150.0, 300.0, 600.0)[severity - 1] / c_scale
        noise = rng.normal(0.0, sigma, size=(w, hero.shape[1], 2)).astype(np.float32)
        hero[:, :, HERO_INDEX["pos_x"]] = np.clip(
            hero[:, :, HERO_INDEX["pos_x"]] + noise[:, :, 0], -1.0, 1.0
        )
        hero[:, :, HERO_INDEX["pos_y"]] = np.clip(
            hero[:, :, HERO_INDEX["pos_y"]] + noise[:, :, 1], -1.0, 1.0
        )
    elif kind == "temporal_shift":
        shift = (5, 8, 10)[severity - 1]
        direction = 1 if rng.random() < 0.5 else -1
        delta = direction * shift
        idx = np.clip(np.arange(w) + delta, 0, w - 1)
        hero = hero[idx]
        m_x = m_x[idx]
        m_mask = m_mask[idx]
        edges = edges[idx]
        glob = glob[idx]
    elif kind == "modality_dropout":
        if severity == 1:
            hero[:, :, HERO_INDEX["ping_nearby_1s"]] = 0.0
            is_wave = m_x[:, :, MAP_INDEX["is_wave"]] > 0.5
            m_x[is_wave] = 0.0
            m_mask[is_wave] = False
        elif severity == 2:
            is_ward = m_x[:, :, MAP_INDEX["is_ward"]] > 0.5
            m_x[is_ward] = 0.0
            m_mask[is_ward] = False
        else:
            m_x.fill(0.0)
            m_mask.fill(False)

    return WindowArrays(
        hero_x=hero,
        map_x=m_x,
        map_mask=m_mask,
        edges_cl=edges,
        global_x=glob,
    )


def augment_ssl_window(
    win: WindowArrays,
    rng: np.random.Generator,
    *,
    spatial_sigma: float = 0.015,
    map_drop_p: float = 0.15,
    event_drop_p: float = 0.15,
    macro_dropout_p: float = 0.0,
    do_t_swap: bool = False,
) -> WindowArrays:
    """Apply semantically preserving tactical augmentations for MOBA2Vec SSL."""
    hero = win.hero_x.copy()
    m_x = win.map_x.copy()
    m_mask = win.map_mask.copy()
    edges = win.edges_cl.copy()
    glob = win.global_x.copy()

    if do_t_swap:
        hero, m_x, edges, glob = apply_t_swap_window(hero, m_x, edges, glob)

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

    if macro_dropout_p > 0.0 and float(rng.random()) < macro_dropout_p:
        is_v2 = (
            infer_schema_version(int(hero.shape[-1]), int(m_x.shape[-1]), int(glob.shape[-1]))
            == SCHEMA_VERSION_V2
        )
        macro_h = HERO_MACRO_SHORTCUT_INDICES_V2 if is_v2 else HERO_MACRO_SHORTCUT_INDICES
        macro_g = GLOBAL_MACRO_SHORTCUT_INDICES_V2 if is_v2 else GLOBAL_MACRO_SHORTCUT_INDICES
        hero[:, :, list(macro_h)] = 0.0
        glob[:, list(macro_g)] = 0.0

    return WindowArrays(
        hero_x=hero,
        map_x=m_x,
        map_mask=m_mask,
        edges_cl=edges,
        global_x=glob,
    )


def _to_tensor_dict(win: WindowArrays) -> dict[str, torch.Tensor]:
    return {
        "hero_x": torch.from_numpy(win.hero_x),
        "map_x": torch.from_numpy(win.map_x),
        "map_mask": torch.from_numpy(win.map_mask),
        "edges_cl": torch.from_numpy(win.edges_cl),
        "global_x": torch.from_numpy(win.global_x),
    }


@final
class SSLSegmentDataset(Dataset[dict[str, object]]):
    """Samples n_s segments per match with paired augmentations for ST-JEPA + InfoNCE."""

    def __init__(
        self,
        store: ShardedMatchStore,
        match_ids: Sequence[int],
        *,
        window_s: int = DEFAULT_WINDOW_S,
        segments_per_match: int = 4,
        temporal_jitter_s: int = 3,
        spatial_sigma: float = 0.015,
        map_drop_p: float = 0.15,
        event_drop_p: float = 0.15,
        macro_dropout_p: float = 0.0,
        enable_t_swap: bool = True,
        modality: ModalityMode = "full",
        drop_networth: bool = False,
        temporal_step_s: int = 1,
        seed: int = 0,
    ) -> None:
        self.store = store
        self.match_ids = [mid for mid in match_ids if store.has_match(mid)]
        self.window_s = window_s
        self.segments_per_match = segments_per_match
        self.temporal_jitter_s = temporal_jitter_s
        self.spatial_sigma = spatial_sigma
        self.map_drop_p = map_drop_p
        self.event_drop_p = event_drop_p
        self.macro_dropout_p = macro_dropout_p
        self.enable_t_swap = enable_t_swap
        self.modality: ModalityMode = modality
        self.drop_networth = drop_networth
        self.temporal_step_s = temporal_step_s
        self.base_seed = seed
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
        n_frames = meta["num_frames"]
        lo = min(PREHORN_SECONDS, max(0, n_frames - self.window_s))
        hi = max(lo + 1, n_frames - self.window_s)

        rng = np.random.default_rng(self.base_seed + self.epoch * 1_000_003 + idx * 1_009)
        starts = np.linspace(lo, hi - 1, num=self.segments_per_match, dtype=np.int64)
        # Add random offset within each stratum so epochs cover different moments
        span = max(1, (hi - lo) // max(1, self.segments_per_match))
        offsets = rng.integers(0, span, size=self.segments_per_match)
        starts = np.clip(starts + offsets - span // 2, lo, hi - 1)

        v1_list: list[dict[str, torch.Tensor]] = []
        v2_list: list[dict[str, torch.Tensor]] = []
        for s_f in starts.tolist():
            s1 = max(
                0,
                min(
                    hi - 1,
                    s_f + int(rng.integers(-self.temporal_jitter_s, self.temporal_jitter_s + 1)),
                ),
            )
            s2 = max(
                0,
                min(
                    hi - 1,
                    s_f + int(rng.integers(-self.temporal_jitter_s, self.temporal_jitter_s + 1)),
                ),
            )
            w1 = apply_ablation_and_masks(
                self.store.read_window(mid, s1, self.window_s),
                modality=self.modality,
                drop_networth=self.drop_networth,
                temporal_step_s=self.temporal_step_s,
            )
            w2 = apply_ablation_and_masks(
                self.store.read_window(mid, s2, self.window_s),
                modality=self.modality,
                drop_networth=self.drop_networth,
                temporal_step_s=self.temporal_step_s,
            )
            # Paired T_swap preserves directional signal while removing Radiant/Dire bias
            do_swap = self.enable_t_swap and bool(rng.random() < 0.5)
            v1_list.append(
                _to_tensor_dict(
                    augment_ssl_window(
                        w1,
                        rng,
                        spatial_sigma=self.spatial_sigma,
                        map_drop_p=self.map_drop_p,
                        event_drop_p=self.event_drop_p,
                        macro_dropout_p=0.25 * self.macro_dropout_p,
                        do_t_swap=do_swap,
                    )
                )
            )
            v2_list.append(
                _to_tensor_dict(
                    augment_ssl_window(
                        w2,
                        rng,
                        spatial_sigma=self.spatial_sigma,
                        map_drop_p=self.map_drop_p,
                        event_drop_p=self.event_drop_p,
                        macro_dropout_p=self.macro_dropout_p,
                        do_t_swap=do_swap,
                    )
                )
            )

        return {
            "match_id": torch.full((self.segments_per_match,), mid, dtype=torch.int64),
            "start_frame": torch.tensor(starts, dtype=torch.int64),
            "view1": {k: torch.stack([v[k] for v in v1_list], dim=0) for k in v1_list[0]},
            "view2": {k: torch.stack([v[k] for v in v2_list], dim=0) for k in v2_list[0]},
        }


@final
class IndexedWindowDataset(Dataset[dict[str, torch.Tensor]]):
    """Deterministic dataset over explicit (match_id, start_frame) windows for B1/B2/B4/Stage-2."""

    def __init__(
        self,
        store: ShardedMatchStore,
        items: Sequence[tuple[int, int]],
        *,
        window_s: int = DEFAULT_WINDOW_S,
        modality: ModalityMode = "full",
        drop_networth: bool = False,
        event_tag_masked: bool = False,
        temporal_step_s: int = 1,
        perturbation_kind: B2PerturbationKind = "none",
        perturbation_severity: int = 1,
        perturbation_seed: int = 0,
    ) -> None:
        self.store = store
        self.items = list(items)
        self.window_s = window_s
        self.modality: ModalityMode = modality
        self.drop_networth = drop_networth
        self.event_tag_masked = event_tag_masked
        self.temporal_step_s = temporal_step_s
        self.perturbation_kind: B2PerturbationKind = perturbation_kind
        self.perturbation_severity = perturbation_severity
        self.perturbation_seed = perturbation_seed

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
            event_tag_masked=self.event_tag_masked,
            temporal_step_s=self.temporal_step_s,
        )
        if self.perturbation_kind != "none":
            rng = np.random.default_rng(self.perturbation_seed + idx * 1009)
            win = apply_b2_perturbation(
                win, self.perturbation_kind, self.perturbation_severity, rng
            )
        out = _to_tensor_dict(win)
        out["match_id"] = torch.tensor(mid, dtype=torch.int64)
        out["start_frame"] = torch.tensor(start_f, dtype=torch.int64)
        return out
