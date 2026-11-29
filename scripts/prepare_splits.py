"""Build, verify, and freeze zero-leakage splits_manifest.json from matches.csv."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from moba2vec.config import get_storage_paths, sha256_file, write_json
from moba2vec.splits import build_splits_manifest, verify_splits_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=None,
        help="Path to MOBA2VEC_STORAGE_ROOT (defaults to env var or ~/moba2vec-storage).",
    )
    parser.add_argument(
        "--embargo-hours",
        type=int,
        default=48,
        help="Minimum chronological embargo gap in hours between partitions.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing splits_manifest.json.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional path to write lightweight audit summary JSON (e.g., results/stage0/...).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = get_storage_paths(args.storage_root)
    if not paths.matches_csv.exists():
        raise FileNotFoundError(f"matches.csv not found at {paths.matches_csv}")

    manifest = build_splits_manifest(paths.matches_csv, embargo_hours=args.embargo_hours)
    audit_report = verify_splits_manifest(manifest)

    manifest_path = write_json(paths.splits_manifest, manifest, overwrite=args.overwrite)
    manifest_sha = sha256_file(manifest_path)

    splits_map = cast(Mapping[str, Mapping[str, list[object]]], manifest["splits"])
    corpus_summary = cast(Mapping[str, object], manifest["corpus_summary"])

    summary: dict[str, object] = {
        "source_csv_sha256": manifest["source_csv_sha256"],
        "splits_manifest_sha256": manifest_sha,
        "embargo_hours": manifest["embargo_hours"],
        "patch_741_start_utc": manifest["patch_741_start_utc"],
        "cross_patch_series_dropped": manifest["cross_patch_series_dropped"],
        "corpus_summary": corpus_summary,
        "splits_audit": audit_report,
        "c1_excluded_counts": {
            "dev_train_excluded": len(splits_map["split_c1_excluded_ssl"]["dev_train_excluded"]),
            "full_train_excluded": len(splits_map["split_c1_excluded_ssl"]["full_train_excluded"]),
        },
        "dev_v1_counts": {
            "train": len(splits_map["dev_v1"]["train"]),
            "val": len(splits_map["dev_v1"]["val"]),
        },
    }

    if args.summary_out is not None:
        write_json(args.summary_out, summary, overwrite=args.overwrite)

    print(f"Wrote splits manifest: {manifest_path}")
    print(f"Manifest SHA-256:      {manifest_sha}")
    print(f"Patch 7.41 cutoff:     {manifest['patch_741_start_utc']}")
    print(f"Corpus by tier:        {corpus_summary['by_league_tier']}")
    for name, info in audit_report.items():
        print(
            f"  {name}: all_pro={info['counts']} core_pro={info['core_pro_counts']} "
            f"gaps_h=({info['gap_train_val_hours']}, {info['gap_val_test_hours']})"
        )
    print(f"  dev_v1: {summary['dev_v1_counts']}")


if __name__ == "__main__":
    main()
