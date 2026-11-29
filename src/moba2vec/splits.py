"""Zero-leakage split construction, league taxonomy, and locked test guards (D1)."""

from __future__ import annotations

import csv
import subprocess
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, TypedDict, cast

from moba2vec.config import read_json, sha256_file

LeagueTier = Literal["tier1_lan", "tier2_pro", "open_national_qualifier", "excluded"]
Partition = Literal["train", "val", "test"]


class SplitEntry(TypedDict):
    """Serialized match entry stored inside splits_manifest.json."""

    match_id: int
    series_group_id: str
    major_patch: str
    league_id: int
    league_tier: LeagueTier
    start_time_utc: str
    duration_s: int
    radiant_win: bool


class SplitAuditStats(TypedDict):
    """Summary audit stats for a 3-way split."""

    counts: dict[str, int]
    core_pro_counts: dict[str, int]
    series_counts: dict[str, int]
    gap_train_val_hours: float | None
    gap_val_test_hours: float | None
    zero_leakage_verified: bool


# ---------------------------------------------------------------------------
# Audited 4-class league taxonomy over all 50 professional leagueids in matches.csv
# ---------------------------------------------------------------------------
TIER1_LAN_LEAGUE_IDS: frozenset[int] = frozenset(
    {
        18937,  # Games of the Future 2025 Abu Dhabi
        18988,  # DreamLeague Season 27
        19099,  # BLAST SLAM VI
        19101,  # BLAST SLAM VII
        19239,  # FISSURE Universe Episode 8
        19269,  # DreamLeague Season 28
        19422,  # ESL One Birmingham 2026
        19435,  # PGL Wallachia 2026 Season 7
        19543,  # PGL Wallachia 2026 Season 8
        19696,  # DreamLeague Season 29
        19785,  # Esports World Cup 2026
        19917,  # The Games of the Future 2026
    }
)

OPEN_NATIONAL_QUALIFIER_LEAGUE_IDS: frozenset[int] = frozenset(
    {
        16251,  # Party To Play league
        17508,  # 互联网联赛
        17909,  # WBT CYBER CLUB #1
        17914,  # SIVVIT League (also appears in excluded)
        18043,  # DOTA2-Ticu梦幻联赛
        19066,  # 肛宝联赛-老婆杯
        19885,  # Road to ENC 2026 Regional Qualifiers (lopsided national teams)
    }
)

TIER2_PRO_LEAGUE_IDS: frozenset[int] = frozenset(
    {
        17659,  # EPL World Series: Southeast Asia 2024-2025 Season
        18941,  # EPL Championship 2025-2026
        18999,  # Asia Pacific Predator League 2026
        19054,  # Snake Trophy
        19089,  # DreamLeague Season 28 Qualifiers
        19090,  # ESL One Birmingham 2026 Qualifiers
        19130,  # ESL challenger China
        19148,  # BLAST Slam VI China Qualifier
        19154,  # RES Unchained - A Blast Dota Slam VI Qualifier SEA
        19155,  # RES Unchained - A Blast Dota Slam VI Qualifier EU
        19218,  # EPICENTER CUP - VERANO
        19245,  # PGL Wallachia Season #7 Asia Closed Qualifiers
        19246,  # PGL Wallachia Season #7 WEU Closed Qualifiers
        19247,  # PGL Wallachia Season #7 EEU Closed Qualifiers
        19248,  # PGL Wallachia Season #7 AMER Closed Qualifiers
        19255,  # Premier Series
        19290,  # DreamLeague Division 2 Season 3
        19448,  # DreamLeague Season 29 Qualifiers
        19520,  # BLAST Slam VII China Qualifier
        19532,  # DreamLeague Division 2 Season 4
        19538,  # RES Unchained - A Blast Dota Slam VII Qualifier SEA
        19539,  # RES Unchained - A Blast Dota Slam VII Qualifier EU
        19575,  # ESL challenger China powered By ACL
        19699,  # Road To EWC 2026 Regional Qualifiers
        19890,  # The International 2026 - Regional Qualifier North America
        19891,  # The International 2026 - Regional Qualifier South America
        19892,  # The International 2026 - Regional Qualifier Europe
        19893,  # The International 2026 - Regional Qualifier China
        19894,  # The International 2026 - Regional Qualifier Southeast Asia
        19944,  # EPL Masters 2026
        20009,  # 1win Essence II
    }
)

CORE_PRO_TIERS: frozenset[LeagueTier] = frozenset({"tier1_lan", "tier2_pro"})

# Split A fixed calendar cutoffs (48h+ embargo between partitions)
SPLIT_A_TRAIN_END = datetime(2026, 5, 15, 23, 59, 59, tzinfo=UTC)
SPLIT_A_VAL_START = datetime(2026, 5, 18, 0, 0, 0, tzinfo=UTC)
SPLIT_A_VAL_END = datetime(2026, 6, 25, 23, 59, 59, tzinfo=UTC)
SPLIT_A_TEST_START = datetime(2026, 6, 28, 0, 0, 0, tzinfo=UTC)


@dataclass(frozen=True)
class MatchRecord:
    """Typed row parsed from matches.csv."""

    match_id: int
    major_patch: str
    patch_id: int
    start_time_utc: datetime
    league_id: int
    league: str
    raw_tier: str
    league_tier: LeagueTier
    series_id: int
    series_group_id: str
    radiant_team_id: int
    dire_team_id: int
    radiant_win: bool
    duration_s: int


def classify_league(raw_tier: str, league_id: int) -> LeagueTier:
    """Map (raw_tier, league_id) to the audited 4-class league taxonomy."""
    if raw_tier != "professional":
        return "excluded"
    if league_id in TIER1_LAN_LEAGUE_IDS:
        return "tier1_lan"
    if league_id in OPEN_NATIONAL_QUALIFIER_LEAGUE_IDS:
        return "open_national_qualifier"
    if league_id in TIER2_PRO_LEAGUE_IDS:
        return "tier2_pro"
    return "tier2_pro"


def make_series_group_id(match_id: int, series_id: int) -> str:
    """Create a collision-free series grouping key, isolating series_id == 0."""
    if series_id > 0:
        return f"series_{series_id}"
    return f"solo_{match_id}"


def _parse_utc(ts: str) -> datetime:
    return datetime.strptime(ts.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)


def _parse_int(val: str, default: int = 0) -> int:
    s = val.strip()
    return int(s) if s else default


def load_match_records(matches_csv: Path) -> list[MatchRecord]:
    """Parse matches.csv into sorted typed MatchRecord objects."""
    records: list[MatchRecord] = []
    with matches_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mid = int(row["match_id"])
            lid = _parse_int(row["leagueid"])
            sid = _parse_int(row["series_id"])
            raw_tier = row["tier"].strip()
            records.append(
                MatchRecord(
                    match_id=mid,
                    major_patch=row["major_patch"].strip(),
                    patch_id=_parse_int(row["patch_id"]),
                    start_time_utc=_parse_utc(row["start_time_utc"]),
                    league_id=lid,
                    league=row["league"].strip(),
                    raw_tier=raw_tier,
                    league_tier=classify_league(raw_tier, lid),
                    series_id=sid,
                    series_group_id=make_series_group_id(mid, sid),
                    radiant_team_id=_parse_int(row["radiant_team_id"]),
                    dire_team_id=_parse_int(row["dire_team_id"]),
                    radiant_win=row["radiant_win"].strip().lower() == "t",
                    duration_s=_parse_int(row["duration_s"]),
                )
            )
    records.sort(key=lambda r: (r.start_time_utc, r.match_id))
    return records


def _group_by_series(records: list[MatchRecord]) -> dict[str, list[MatchRecord]]:
    groups: dict[str, list[MatchRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.series_group_id].append(rec)
    return dict(groups)


def _series_span(matches: list[MatchRecord]) -> tuple[datetime, datetime]:
    return (
        min(m.start_time_utc for m in matches),
        max(m.start_time_utc for m in matches),
    )


def _serialize_entries(matches: list[MatchRecord]) -> list[SplitEntry]:
    ordered = sorted(matches, key=lambda r: (r.start_time_utc, r.match_id))
    return [
        SplitEntry(
            match_id=r.match_id,
            series_group_id=r.series_group_id,
            major_patch=r.major_patch,
            league_id=r.league_id,
            league_tier=r.league_tier,
            start_time_utc=r.start_time_utc.strftime("%Y-%m-%d %H:%M:%S"),
            duration_s=r.duration_s,
            radiant_win=r.radiant_win,
        )
        for r in ordered
    ]


def build_splits_manifest(
    matches_csv: Path,
    *,
    embargo_hours: int = 48,
    b_train_fraction: float = 0.80,
) -> dict[str, object]:
    """Build zero-leakage Splits A, B, and C from matches.csv (Decision D1)."""
    records = load_match_records(matches_csv)
    embargo = timedelta(hours=embargo_hours)

    all_groups = _group_by_series(records)

    cross_patch_series: set[str] = {
        sgid for sgid, ms in all_groups.items() if len({m.major_patch for m in ms}) > 1
    }

    p741_times = [m.start_time_utc for m in records if m.major_patch == "7.41"]
    if not p741_times:
        raise ValueError("matches.csv does not contain any patch 7.41 matches")
    patch_741_start = min(p741_times)

    # Split B — 7.40-Only Development (train/val) -> Locked 7.41 Test
    pro_740_groups: list[tuple[str, list[MatchRecord], datetime, datetime]] = []
    pro_741_groups: list[tuple[str, list[MatchRecord], datetime, datetime]] = []
    for sgid, ms in all_groups.items():
        if sgid in cross_patch_series:
            continue
        pro_ms = [m for m in ms if m.raw_tier == "professional"]
        if not pro_ms:
            continue
        t_min, t_max = _series_span(pro_ms)
        patch = pro_ms[0].major_patch
        if patch == "7.40":
            pro_740_groups.append((sgid, pro_ms, t_min, t_max))
        elif patch == "7.41":
            pro_741_groups.append((sgid, pro_ms, t_min, t_max))

    pro_740_groups.sort(key=lambda item: (item[2], item[0]))
    cutoff_idx = max(1, int(len(pro_740_groups) * b_train_fraction))
    b_train_raw = pro_740_groups[:cutoff_idx]
    b_train_end = max(item[3] for item in b_train_raw)
    b_val_earliest = b_train_end + embargo

    b_train_matches: list[MatchRecord] = []
    b_val_matches: list[MatchRecord] = []
    b_embargo_dropped: list[str] = []
    for _, ms, _, _ in b_train_raw:
        b_train_matches.extend(ms)
    for sgid, ms, t_min, _ in pro_740_groups[cutoff_idx:]:
        if t_min >= b_val_earliest:
            b_val_matches.extend(ms)
        else:
            b_embargo_dropped.append(sgid)

    b_test_earliest = patch_741_start + embargo
    b_test_matches: list[MatchRecord] = []
    for sgid, ms, t_min, _ in pro_741_groups:
        if t_min >= b_test_earliest:
            b_test_matches.extend(ms)
        else:
            b_embargo_dropped.append(sgid)

    # Split A — Full-Horizon Chronological Multi-Patch (Stage 4 Confirmation)
    a_train_matches: list[MatchRecord] = []
    a_val_matches: list[MatchRecord] = []
    a_test_matches: list[MatchRecord] = []
    a_embargo_dropped: list[str] = []

    for sgid, ms in all_groups.items():
        pro_ms = [m for m in ms if m.raw_tier == "professional"]
        if not pro_ms:
            continue
        t_min, t_max = _series_span(pro_ms)
        if t_max <= SPLIT_A_TRAIN_END:
            a_train_matches.extend(pro_ms)
        elif t_min >= SPLIT_A_VAL_START and t_max <= SPLIT_A_VAL_END:
            a_val_matches.extend(pro_ms)
        elif t_min >= SPLIT_A_TEST_START:
            a_test_matches.extend(pro_ms)
        else:
            a_embargo_dropped.append(sgid)

    # Split C — Cross-Tier (C1: excluded pretraining; C2: tier2_pro -> tier1_lan)
    c1_dev_excluded = [
        m for m in records if m.league_tier == "excluded" and m.start_time_utc <= b_train_end
    ]
    c1_full_excluded = [
        m for m in records if m.league_tier == "excluded" and m.start_time_utc <= SPLIT_A_TRAIN_END
    ]

    c2_train: list[MatchRecord] = []
    c2_val: list[MatchRecord] = []
    c2_test: list[MatchRecord] = []
    for sgid, ms in all_groups.items():
        if sgid in cross_patch_series:
            continue
        tiers = {m.league_tier for m in ms}
        if tiers == {"tier2_pro"}:
            _, t_max = _series_span(ms)
            if t_max <= b_train_end:
                c2_train.extend(ms)
        elif tiers == {"tier1_lan"}:
            t_min, _ = _series_span(ms)
            patch = ms[0].major_patch
            if patch == "7.40":
                c2_val.extend(ms)
            elif patch == "7.41" and t_min >= b_test_earliest:
                c2_test.extend(ms)

    # Deterministic dev_v1 subset (fast CPU prototyping on laptop)
    b_train_core = [m for m in b_train_matches if m.league_tier in CORE_PRO_TIERS]
    b_val_core = [m for m in b_val_matches if m.league_tier in CORE_PRO_TIERS]
    dev_train = sorted(b_train_core, key=lambda r: (r.start_time_utc, r.match_id))[:30]
    dev_val = sorted(b_val_core, key=lambda r: (r.start_time_utc, r.match_id))[:10]

    tier_counts = Counter(m.league_tier for m in records)
    patch_counts = Counter(m.major_patch for m in records)

    manifest: dict[str, object] = {
        "schema_version": 1,
        "source_csv": str(matches_csv.name),
        "source_csv_sha256": sha256_file(matches_csv),
        "embargo_hours": embargo_hours,
        "patch_741_start_utc": patch_741_start.strftime("%Y-%m-%d %H:%M:%S"),
        "cross_patch_series_dropped": sorted(cross_patch_series),
        "corpus_summary": {
            "total_matches": len(records),
            "by_patch": dict(patch_counts),
            "by_league_tier": dict(tier_counts),
        },
        "splits": {
            "split_b_cross_patch": {
                "train_end_utc": b_train_end.strftime("%Y-%m-%d %H:%M:%S"),
                "val_start_utc": b_val_earliest.strftime("%Y-%m-%d %H:%M:%S"),
                "test_start_utc": b_test_earliest.strftime("%Y-%m-%d %H:%M:%S"),
                "embargo_dropped_series": sorted(set(b_embargo_dropped)),
                "train": _serialize_entries(b_train_matches),
                "val": _serialize_entries(b_val_matches),
                "test": _serialize_entries(b_test_matches),
            },
            "split_a_chronological": {
                "train_end_utc": SPLIT_A_TRAIN_END.strftime("%Y-%m-%d %H:%M:%S"),
                "val_start_utc": SPLIT_A_VAL_START.strftime("%Y-%m-%d %H:%M:%S"),
                "val_end_utc": SPLIT_A_VAL_END.strftime("%Y-%m-%d %H:%M:%S"),
                "test_start_utc": SPLIT_A_TEST_START.strftime("%Y-%m-%d %H:%M:%S"),
                "embargo_dropped_series": sorted(set(a_embargo_dropped)),
                "train": _serialize_entries(a_train_matches),
                "val": _serialize_entries(a_val_matches),
                "test": _serialize_entries(a_test_matches),
            },
            "split_c1_excluded_ssl": {
                "dev_train_excluded": _serialize_entries(c1_dev_excluded),
                "full_train_excluded": _serialize_entries(c1_full_excluded),
            },
            "split_c2_qual_to_lan": {
                "train": _serialize_entries(c2_train),
                "val": _serialize_entries(c2_val),
                "test": _serialize_entries(c2_test),
            },
            "dev_v1": {
                "train": _serialize_entries(dev_train),
                "val": _serialize_entries(dev_val),
            },
        },
    }
    return manifest


def _as_entries(raw: object) -> list[SplitEntry]:
    if not isinstance(raw, list):
        raise ValueError(f"Expected list of split entries, got {type(raw).__name__}")
    return cast(list[SplitEntry], raw)


def verify_splits_manifest(manifest: Mapping[str, object]) -> dict[str, SplitAuditStats]:
    """Audit zero-leakage invariants on Splits A, B, and C2. Raises ValueError on violation."""
    embargo_raw = manifest["embargo_hours"]
    if not isinstance(embargo_raw, int):
        raise ValueError("manifest.embargo_hours must be int")
    embargo = timedelta(hours=embargo_raw)

    splits_raw = manifest["splits"]
    if not isinstance(splits_raw, Mapping):
        raise ValueError("manifest.splits must be a mapping")
    splits = cast(Mapping[str, Mapping[str, object]], splits_raw)

    report: dict[str, SplitAuditStats] = {}

    for split_name in ("split_b_cross_patch", "split_a_chronological", "split_c2_qual_to_lan"):
        sp = splits[split_name]
        parts: dict[str, list[SplitEntry]] = {
            "train": _as_entries(sp["train"]),
            "val": _as_entries(sp["val"]),
            "test": _as_entries(sp["test"]),
        }

        match_sets = {p: {r["match_id"] for r in rows} for p, rows in parts.items()}
        series_sets = {p: {r["series_group_id"] for r in rows} for p, rows in parts.items()}

        for p1, p2 in (("train", "val"), ("train", "test"), ("val", "test")):
            m_ov = match_sets[p1] & match_sets[p2]
            s_ov = series_sets[p1] & series_sets[p2]
            if m_ov or s_ov:
                raise ValueError(
                    f"Leakage detected in {split_name} ({p1} vs {p2}): "
                    f"{len(m_ov)} match_ids, {len(s_ov)} series_group_ids"
                )

        gap_tv_h: float | None = None
        gap_vt_h: float | None = None
        if split_name in ("split_a_chronological", "split_b_cross_patch"):
            if parts["train"] and parts["val"]:
                max_tr = max(_parse_utc(r["start_time_utc"]) for r in parts["train"])
                min_va = min(_parse_utc(r["start_time_utc"]) for r in parts["val"])
                if min_va - max_tr < embargo:
                    raise ValueError(f"Embargo violated in {split_name} train->val")
                gap_tv_h = round((min_va - max_tr).total_seconds() / 3600.0, 2)
            if parts["val"] and parts["test"]:
                max_va = max(_parse_utc(r["start_time_utc"]) for r in parts["val"])
                min_te = min(_parse_utc(r["start_time_utc"]) for r in parts["test"])
                if min_te - max_va < embargo:
                    raise ValueError(f"Embargo violated in {split_name} val->test")
                gap_vt_h = round((min_te - max_va).total_seconds() / 3600.0, 2)

        if split_name == "split_b_cross_patch":
            for p in ("train", "val"):
                bad = [r for r in parts[p] if r["major_patch"] != "7.40"]
                if bad:
                    raise ValueError(f"Split B {p} contains non-7.40 matches: {len(bad)}")
            bad_te = [r for r in parts["test"] if r["major_patch"] != "7.41"]
            if bad_te:
                raise ValueError(f"Split B test contains non-7.41 matches: {len(bad_te)}")

        for p, rows in parts.items():
            bad_ex = [r for r in rows if r["league_tier"] == "excluded"]
            if bad_ex:
                raise ValueError(f"{split_name}.{p} contains excluded matches: {len(bad_ex)}")

        report[split_name] = SplitAuditStats(
            counts={p: len(rows) for p, rows in parts.items()},
            core_pro_counts={
                p: sum(1 for r in rows if r["league_tier"] in CORE_PRO_TIERS)
                for p, rows in parts.items()
            },
            series_counts={p: len(series_sets[p]) for p in parts},
            gap_train_val_hours=gap_tv_h,
            gap_val_test_hours=gap_vt_h,
            zero_leakage_verified=True,
        )

    return report


def _current_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unversioned"


def load_split_entries(
    manifest_path: Path,
    split_name: str,
    partition: Partition,
    *,
    stage: int = 1,
    allow_test: bool = False,
    confirm_frozen_eval: bool = False,
    core_pro_only: bool = True,
    audit_log_path: Path | None = None,
    seed: int | None = None,
    config_hash: str = "unspecified",
) -> list[SplitEntry]:
    """Load match entries for a split/partition with hard locked-test enforcement."""
    manifest = read_json(manifest_path)
    splits_raw = manifest["splits"]
    if not isinstance(splits_raw, Mapping):
        raise ValueError("Invalid manifest: splits must be a mapping")
    splits = cast(Mapping[str, Mapping[str, object]], splits_raw)

    if split_name not in splits:
        raise KeyError(f"Unknown split_name: {split_name}")
    split_obj = splits[split_name]
    if partition not in split_obj:
        raise KeyError(f"Unknown partition {partition!r} in {split_name}")

    entries = _as_entries(split_obj[partition])

    if partition == "test":
        if not (allow_test and confirm_frozen_eval):
            raise PermissionError(
                f"Access denied to locked test partition ({split_name}.test). "
                "Requires both allow_test=True and confirm_frozen_eval=True (Stage 4 only)."
            )
        if stage < 4:
            raise PermissionError(
                f"Locked test partition cannot be accessed at stage={stage} (requires stage >= 4)."
            )

    has_741 = any(r["major_patch"] == "7.41" for r in entries)
    if has_741 and stage < 4:
        raise PermissionError(
            f"Patch 7.41 access blocked during development (stage={stage}, "
            f"split={split_name}.{partition}). Use split_b_cross_patch train/val (7.40 only)."
        )

    if core_pro_only:
        entries = [r for r in entries if r["league_tier"] in CORE_PRO_TIERS]

    if partition == "test" and audit_log_path is not None:
        audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        line = (
            f"{ts}\tgit={_current_git_sha()}\tmanifest={sha256_file(manifest_path)[:12]}"
            f"\tsplit={split_name}.{partition}\tstage={stage}\tseed={seed}"
            f"\tconfig={config_hash}\tn={len(entries)}\n"
        )
        with audit_log_path.open("a", encoding="utf-8") as f:
            f.write(line)

    return entries
