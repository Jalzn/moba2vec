"""Parallel CPU ETL: convert .jsonl.zst replays to sharded float16 .npy memmap tensors."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import cast

from moba2vec.config import get_storage_paths, read_json, write_json
from moba2vec.etl import MatchETLResult, ShardedDatasetWriter, extract_match_tensors
from moba2vec.schema import SCHEMA_VERSION_V1, SCHEMA_VERSION_V2

SUPPORTED_PROFILES: tuple[str, ...] = (
    "sample",
    "dev_v1",
    "pro_740",
    "pro_v1",
    "full_v1",
    "pro_740_v2",
    "full_740_v2",
    "pro_v1_v2",
    "full_v1_v2",
)


def resolve_schema_version(profile: str, explicit_version: int | None) -> int:
    """Resolve schema version (1 or 2), auto-defaulting *_v2 profiles to schema v2."""
    if explicit_version is not None:
        return explicit_version
    return SCHEMA_VERSION_V2 if profile.endswith("_v2") else SCHEMA_VERSION_V1


def resolve_audit_mode(schema_version: int, explicit_mode: str | None) -> str:
    """Resolve PAVA death audit mode, defaulting v2 to causal_v2 and v1 to symmetric."""
    if explicit_mode is not None:
        return explicit_mode
    return "causal_v2" if schema_version == SCHEMA_VERSION_V2 else "symmetric"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=None,
        help="Path to MOBA2VEC_STORAGE_ROOT (defaults to env var or ~/moba2vec-storage).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=SUPPORTED_PROFILES,
        default="sample",
        help="Which corpus subset to materialize into shards/<profile>/.",
    )
    parser.add_argument(
        "--schema-version",
        type=int,
        choices=(SCHEMA_VERSION_V1, SCHEMA_VERSION_V2),
        default=None,
        help="Feature schema version (1 or 2). Defaults to 2 for *_v2 profiles, else 1.",
    )
    parser.add_argument(
        "--audit-mode",
        type=str,
        choices=("symmetric", "causal_v2"),
        default=None,
        help="PAVA death audit mode. Defaults to causal_v2 for schema v2, symmetric for v1.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel CPU worker processes.",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=256,
        help="Maximum number of matches concatenated per .npy shard.",
    )
    parser.add_argument(
        "--max-death-error-s",
        type=float,
        default=1.0,
        help="Maximum allowed PAVA death alignment error in seconds (Decision D2).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing shards/<profile>/ directory.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional path to write lightweight ETL audit JSON.",
    )
    return parser.parse_args()


def _index_raw_files(raw_dir: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for p in sorted(raw_dir.rglob("*.jsonl.zst")):
        stem = p.name.removesuffix(".jsonl.zst")
        if stem.isdigit():
            found[int(stem)] = p
    return found


def _select_match_ids(profile: str, manifest_path: Path, raw_files: dict[int, Path]) -> list[int]:
    if profile == "sample":
        return sorted(raw_files.keys())

    manifest = read_json(manifest_path)
    splits = cast(Mapping[str, Mapping[str, list[dict[str, object]]]], manifest["splits"])

    ids: set[int] = set()
    if profile == "dev_v1":
        for part in ("train", "val"):
            for r in splits["dev_v1"][part]:
                ids.add(int(cast(int, r["match_id"])))
    elif profile == "pro_740":
        for part in ("train", "val"):
            for r in splits["split_b_cross_patch"][part]:
                ids.add(int(cast(int, r["match_id"])))
    elif profile in ("pro_740_v2", "full_740_v2"):
        b_val_entries = splits["split_b_cross_patch"]["val"]
        b_test_entries = splits["split_b_cross_patch"]["test"]
        b_val_ids = {int(cast(int, r["match_id"])) for r in b_val_entries}
        b_test_ids = {int(cast(int, r["match_id"])) for r in b_test_entries}
        b_val_series = {str(r["series_group_id"]) for r in b_val_entries}
        b_test_series = {str(r["series_group_id"]) for r in b_test_entries}

        for part in ("train", "val"):
            for r in splits["split_b_cross_patch"][part]:
                if str(r.get("major_patch", "")) != "7.40":
                    raise ValueError(
                        f"Non-7.40 match in split_b_cross_patch.{part}: {r.get('match_id')}"
                    )
                ids.add(int(cast(int, r["match_id"])))

        if profile == "full_740_v2":
            excl_entries = splits["split_c1_excluded_ssl"]["dev_train_excluded"]
            dropped_series_collisions: list[tuple[int, str]] = []
            for r in excl_entries:
                mid = int(cast(int, r["match_id"]))
                sgid = str(r["series_group_id"])
                if str(r.get("major_patch", "")) != "7.40":
                    raise ValueError(
                        "Non-7.40 match in split_c1_excluded_ssl.dev_train_excluded: "
                        f"{r.get('match_id')}"
                    )
                if mid in b_val_ids or mid in b_test_ids:
                    raise ValueError(f"dev_train_excluded leaks match_id={mid} into B_val/B_test")
                if sgid in b_val_series or sgid in b_test_series:
                    # Drop cross-league Valve series_id collisions (e.g., series_1063861)
                    # to guarantee 0% series_group_id overlap without mutating the manifest.
                    dropped_series_collisions.append((mid, sgid))
                    continue
                ids.add(mid)
            if dropped_series_collisions:
                print(
                    f"[prepare_data] Filtered {len(dropped_series_collisions)} dev_train_excluded "
                    f"match(es) sharing series_group_id with B_val/B_test: "
                    f"{dropped_series_collisions}"
                )

        overlap = ids & b_test_ids
        if overlap:
            raise ValueError(f"{profile} overlaps with locked B_test: {sorted(overlap)[:5]}")
    elif profile in ("pro_v1", "pro_v1_v2"):
        for part in ("train", "val", "test"):
            for r in splits["split_b_cross_patch"][part]:
                ids.add(int(cast(int, r["match_id"])))
            for r in splits["split_a_chronological"][part]:
                ids.add(int(cast(int, r["match_id"])))
    elif profile in ("full_v1", "full_v1_v2"):
        ids = set(raw_files.keys())
    else:
        raise ValueError(f"Unsupported profile: {profile!r}")

    return sorted(ids)


def _worker_extract(task: tuple[Path, int, float, int, str]) -> MatchETLResult:
    path, match_id, max_err, schema_version, audit_mode = task
    return extract_match_tensors(
        path,
        match_id,
        max_death_error_s=max_err,
        schema_version=schema_version,
        audit_mode=audit_mode,
    )


def main() -> None:
    args = parse_args()
    schema_version = resolve_schema_version(args.profile, args.schema_version)
    audit_mode = resolve_audit_mode(schema_version, args.audit_mode)
    paths = get_storage_paths(args.storage_root)
    raw_dir = paths.raw_dir / "sample" if args.profile == "sample" else paths.raw_dir
    raw_files = _index_raw_files(raw_dir)
    if not raw_files:
        raise FileNotFoundError(f"No .jsonl.zst replay files found under {raw_dir}")

    target_ids = _select_match_ids(args.profile, paths.splits_manifest, raw_files)
    missing = [mid for mid in target_ids if mid not in raw_files]
    tasks = [
        (raw_files[mid], mid, args.max_death_error_s, schema_version, audit_mode)
        for mid in target_ids
        if mid in raw_files
    ]
    if not tasks:
        raise FileNotFoundError(
            f"None of the {len(target_ids)} target match_ids for profile={args.profile} "
            f"were found under {raw_dir}"
        )

    out_dir = paths.shards_dir / args.profile
    writer = ShardedDatasetWriter(
        out_dir,
        shard_size=args.shard_size,
        overwrite=args.overwrite,
        schema_version=schema_version,
    )

    if args.workers > 1:
        max_in_flight = max(2, args.workers * 2)
        in_flight: deque[Future[MatchETLResult]] = deque()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for task in tasks:
                in_flight.append(pool.submit(_worker_extract, task))
                if len(in_flight) >= max_in_flight:
                    writer.add(in_flight.popleft().result())
            while in_flight:
                writer.add(in_flight.popleft().result())
    else:
        for task in tasks:
            writer.add(_worker_extract(task))

    audit = writer.finalize(
        extra_audit={
            "profile": args.profile,
            "schema_version": schema_version,
            "audit_mode": audit_mode,
            "missing_raw_files": len(missing),
        }
    )

    if args.summary_out is not None:
        write_json(args.summary_out, audit, overwrite=args.overwrite)

    print(f"Profile:          {args.profile} (schema_v{schema_version}, audit={audit_mode})")
    print(f"Output dir:       {out_dir}")
    print(
        f"Accepted / Total: {audit['num_accepted']} / {audit['num_input']} "
        f"(quarantined={audit['num_quarantined']}, missing_raw={len(missing)})"
    )
    print(
        f"Paused accepted:  {audit['paused_matches_accepted']} | "
        f"max_death_err={audit['max_death_error_s_overall']}s | "
        f"p99_death_err={audit['p99_death_error_s_overall']}s | "
        f"quarantine_reasons={audit['quarantine_reason_counts']}"
    )
    print(f"Total 1 Hz frames: {audit['total_frames']}")


if __name__ == "__main__":
    main()
