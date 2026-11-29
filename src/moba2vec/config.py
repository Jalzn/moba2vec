"""Configuration loading, storage root resolution, and safe artifact I/O."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

STORAGE_ENV_VAR = "MOBA2VEC_STORAGE_ROOT"
DEFAULT_STORAGE_DIRNAME = "moba2vec-storage"


@dataclass(frozen=True)
class StoragePaths:
    """Resolved paths under MOBA2VEC_STORAGE_ROOT (always outside Git)."""

    root: Path
    meta_dir: Path
    raw_dir: Path
    splits_dir: Path
    shards_dir: Path
    checkpoints_dir: Path
    embeddings_dir: Path

    @property
    def matches_csv(self) -> Path:
        return self.meta_dir / "matches.csv"

    @property
    def splits_manifest(self) -> Path:
        return self.splits_dir / "splits_manifest.json"


def resolve_storage_root(override: Path | str | None = None) -> Path:
    """Resolve storage root from explicit override, env var, or ~/moba2vec-storage."""
    if override is not None:
        return Path(override).expanduser().resolve()
    env_val = os.environ.get(STORAGE_ENV_VAR)
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (Path.home() / DEFAULT_STORAGE_DIRNAME).resolve()


def get_storage_paths(override: Path | str | None = None) -> StoragePaths:
    """Return structured storage paths under the resolved root."""
    root = resolve_storage_root(override)
    return StoragePaths(
        root=root,
        meta_dir=root / "meta",
        raw_dir=root / "raw",
        splits_dir=root / "splits",
        shards_dir=root / "shards",
        checkpoints_dir=root / "checkpoints",
        embeddings_dir=root / "embeddings",
    )


def create_output_dir(path: Path) -> Path:
    """Create a fresh output directory, refusing to overwrite existing runs."""
    resolved = path.expanduser().resolve()
    if resolved.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {resolved}")
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def load_toml(path: Path) -> dict[str, object]:
    """Load a TOML configuration file using the Python 3.12 stdlib."""
    with path.open("rb") as f:
        data = tomllib.load(f)
    return dict(data)


def write_json(path: Path, payload: Mapping[str, object], *, overwrite: bool = False) -> Path:
    """Write deterministic formatted JSON to disk."""
    resolved = path.expanduser().resolve()
    if resolved.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    resolved.write_text(text, encoding="utf-8")
    return resolved


def read_json(path: Path) -> dict[str, object]:
    """Read a JSON object from disk."""
    text = path.expanduser().resolve().read_text(encoding="utf-8")
    obj: object = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(obj).__name__}")
    return {str(k): v for k, v in obj.items()}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
