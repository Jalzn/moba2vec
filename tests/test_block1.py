"""Block 1 CPU unit tests: config, determinism, schema, and zero-leakage splits."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from moba2vec.config import create_output_dir, read_json, resolve_storage_root, write_json
from moba2vec.determinism import seed_everything
from moba2vec.schema import (
    B1_MASKED_GLOBAL_INDICES,
    B1_MASKED_HERO_INDICES,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    HERO_DIM,
    MAP_INDEX,
    MAP_TOKEN_DIM,
    MAX_MAP_TOKENS,
    NUM_HEROES,
    apply_event_tag_mask,
    apply_t_swap_window,
    normalize_entity_coords,
    normalize_origin_coords,
)
from moba2vec.splits import (
    build_splits_manifest,
    classify_league,
    load_split_entries,
    make_series_group_id,
    verify_splits_manifest,
)


def _write_synthetic_matches_csv(path: Path) -> None:
    """Create a realistic synthetic matches.csv covering 7.40, 7.41, series_id=0, and tiers."""
    fieldnames = [
        "match_id",
        "major_patch",
        "patch_id",
        "start_time_utc",
        "leagueid",
        "league",
        "tier",
        "radiant_team_id",
        "dire_team_id",
        "radiant_win",
        "duration_s",
        "series_id",
        "series_type",
    ]
    rows: list[dict[str, str]] = [
        # 7.40 Tier-2 pro (train) — includes series_id=0 and shared series
        {
            "match_id": "1001",
            "major_patch": "7.40",
            "patch_id": "109",
            "start_time_utc": "2025-12-20 10:00:00",
            "leagueid": "19089",
            "league": "DreamLeague S28 Qualifiers",
            "tier": "professional",
            "radiant_team_id": "1",
            "dire_team_id": "2",
            "radiant_win": "t",
            "duration_s": "2100",
            "series_id": "5001",
            "series_type": "1",
        },
        {
            "match_id": "1002",
            "major_patch": "7.40",
            "patch_id": "109",
            "start_time_utc": "2025-12-20 11:00:00",
            "leagueid": "19089",
            "league": "DreamLeague S28 Qualifiers",
            "tier": "professional",
            "radiant_team_id": "2",
            "dire_team_id": "1",
            "radiant_win": "f",
            "duration_s": "2200",
            "series_id": "5001",
            "series_type": "1",
        },
        {
            "match_id": "1003",
            "major_patch": "7.40",
            "patch_id": "110",
            "start_time_utc": "2026-01-10 10:00:00",
            "leagueid": "19090",
            "league": "ESL Qualifiers",
            "tier": "professional",
            "radiant_team_id": "3",
            "dire_team_id": "4",
            "radiant_win": "t",
            "duration_s": "1900",
            "series_id": "0",
            "series_type": "0",
        },
        {
            "match_id": "1004",
            "major_patch": "7.40",
            "patch_id": "110",
            "start_time_utc": "2026-02-01 10:00:00",
            "leagueid": "19269",
            "league": "DreamLeague Season 28",
            "tier": "professional",
            "radiant_team_id": "1",
            "dire_team_id": "3",
            "radiant_win": "t",
            "duration_s": "2400",
            "series_id": "5002",
            "series_type": "1",
        },
        {
            "match_id": "1005",
            "major_patch": "7.40",
            "patch_id": "111",
            "start_time_utc": "2026-02-15 10:00:00",
            "leagueid": "19435",
            "league": "PGL Wallachia S7",
            "tier": "professional",
            "radiant_team_id": "2",
            "dire_team_id": "4",
            "radiant_win": "f",
            "duration_s": "2300",
            "series_id": "5003",
            "series_type": "1",
        },
        # 7.40 late series (B_val, well past 48h embargo)
        {
            "match_id": "1006",
            "major_patch": "7.40",
            "patch_id": "111",
            "start_time_utc": "2026-03-10 10:00:00",
            "leagueid": "19435",
            "league": "PGL Wallachia S7",
            "tier": "professional",
            "radiant_team_id": "1",
            "dire_team_id": "4",
            "radiant_win": "t",
            "duration_s": "2050",
            "series_id": "0",
            "series_type": "0",
        },
        # Cross-patch series spanning 7.40 -> 7.41 (must be dropped from Split B)
        {
            "match_id": "1007",
            "major_patch": "7.40",
            "patch_id": "111",
            "start_time_utc": "2026-03-24 06:50:00",
            "leagueid": "19422",
            "league": "ESL One Birmingham",
            "tier": "professional",
            "radiant_team_id": "1",
            "dire_team_id": "2",
            "radiant_win": "t",
            "duration_s": "2000",
            "series_id": "9999",
            "series_type": "1",
        },
        {
            "match_id": "1008",
            "major_patch": "7.41",
            "patch_id": "112",
            "start_time_utc": "2026-03-24 08:00:00",
            "leagueid": "19422",
            "league": "ESL One Birmingham",
            "tier": "professional",
            "radiant_team_id": "2",
            "dire_team_id": "1",
            "radiant_win": "f",
            "duration_s": "2100",
            "series_id": "9999",
            "series_type": "1",
        },
        # 7.41 inside 48h embargo (must be dropped from B_test)
        {
            "match_id": "1009",
            "major_patch": "7.41",
            "patch_id": "112",
            "start_time_utc": "2026-03-25 12:00:00",
            "leagueid": "19422",
            "league": "ESL One Birmingham",
            "tier": "professional",
            "radiant_team_id": "3",
            "dire_team_id": "4",
            "radiant_win": "t",
            "duration_s": "1950",
            "series_id": "5010",
            "series_type": "1",
        },
        # 7.41 valid for A_train & B_test (past 48h embargo)
        {
            "match_id": "1010",
            "major_patch": "7.41",
            "patch_id": "113",
            "start_time_utc": "2026-04-20 12:00:00",
            "leagueid": "19543",
            "league": "PGL Wallachia S8",
            "tier": "professional",
            "radiant_team_id": "1",
            "dire_team_id": "3",
            "radiant_win": "t",
            "duration_s": "2300",
            "series_id": "5011",
            "series_type": "1",
        },
        # 7.41 in A_val
        {
            "match_id": "1011",
            "major_patch": "7.41",
            "patch_id": "115",
            "start_time_utc": "2026-06-01 12:00:00",
            "leagueid": "19101",
            "league": "BLAST SLAM VII",
            "tier": "professional",
            "radiant_team_id": "2",
            "dire_team_id": "3",
            "radiant_win": "f",
            "duration_s": "2500",
            "series_id": "5012",
            "series_type": "1",
        },
        # 7.41 in A_test (Tier-1 LAN + open national qualifier)
        {
            "match_id": "1012",
            "major_patch": "7.41",
            "patch_id": "117",
            "start_time_utc": "2026-07-10 12:00:00",
            "leagueid": "19785",
            "league": "Esports World Cup 2026",
            "tier": "professional",
            "radiant_team_id": "1",
            "dire_team_id": "2",
            "radiant_win": "t",
            "duration_s": "2600",
            "series_id": "5013",
            "series_type": "1",
        },
        {
            "match_id": "1013",
            "major_patch": "7.41",
            "patch_id": "116",
            "start_time_utc": "2026-07-01 12:00:00",
            "leagueid": "19885",
            "league": "Road to ENC 2026 Regional Qualifiers",
            "tier": "professional",
            "radiant_team_id": "90",
            "dire_team_id": "91",
            "radiant_win": "t",
            "duration_s": "624",
            "series_id": "5014",
            "series_type": "0",
        },
        # Excluded league
        {
            "match_id": "2001",
            "major_patch": "7.40",
            "patch_id": "109",
            "start_time_utc": "2026-01-05 12:00:00",
            "leagueid": "17233",
            "league": "Destiny League",
            "tier": "excluded",
            "radiant_team_id": "500",
            "dire_team_id": "501",
            "radiant_win": "f",
            "duration_s": "1100",
            "series_id": "6001",
            "series_type": "1",
        },
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestConfigAndDeterminism(unittest.TestCase):
    def test_create_output_dir_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run_0"
            create_output_dir(target)
            self.assertTrue(target.is_dir())
            with self.assertRaises(FileExistsError):
                create_output_dir(target)

    def test_resolve_storage_root_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolved = resolve_storage_root(tmp)
            self.assertEqual(resolved, Path(tmp).resolve())

    def test_seed_everything_repeatable(self) -> None:
        seed_everything(42)
        a_np = np.random.rand(5)
        a_pt = torch.randn(5)
        seed_everything(42)
        b_np = np.random.rand(5)
        b_pt = torch.randn(5)
        np.testing.assert_array_equal(a_np, b_np)
        self.assertTrue(torch.equal(a_pt, b_pt))


class TestSchema(unittest.TestCase):
    def test_coordinate_normalization_alignment(self) -> None:
        # Entity (9684, 9684) and origin (-6700, -6700) map to identical coords.
        e_xy = normalize_entity_coords(9684.0, 9684.0)
        o_xy = normalize_origin_coords(-6700.0, -6700.0)
        self.assertAlmostEqual(e_xy[0], o_xy[0], places=6)
        self.assertAlmostEqual(e_xy[1], o_xy[1], places=6)
        self.assertEqual(normalize_entity_coords(16384.0, 16384.0), (0.0, 0.0))

    def test_t_swap_is_exact_involution(self) -> None:
        rng = np.random.default_rng(7)
        hero = rng.standard_normal((12, NUM_HEROES, HERO_DIM)).astype(np.float32)
        map_x = rng.standard_normal((12, MAX_MAP_TOKENS, MAP_TOKEN_DIM)).astype(np.float32)
        edges = rng.standard_normal((12, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(np.float32)
        glob = rng.standard_normal((12, GLOBAL_DIM)).astype(np.float32)

        h1, m1, e1, g1 = apply_t_swap_window(hero, map_x, edges, glob)
        h2, m2, e2, g2 = apply_t_swap_window(h1, m1, e1, g1)

        np.testing.assert_array_equal(h2, hero)
        np.testing.assert_array_equal(m2, map_x)
        np.testing.assert_array_equal(e2, edges)
        np.testing.assert_array_equal(g2, glob)
        # Radiant slot 0 moved to Dire slot 5 on first swap
        np.testing.assert_allclose(h1[:, 5, 0], -hero[:, 0, 0])

    def test_event_tag_mask_zeros_target_channels(self) -> None:
        hero = np.ones((5, NUM_HEROES, HERO_DIM), dtype=np.float32)
        map_x = np.ones((5, MAX_MAP_TOKENS, MAP_TOKEN_DIM), dtype=np.float32)
        glob = np.ones((5, GLOBAL_DIM), dtype=np.float32)

        mh, mm, mg = apply_event_tag_mask(hero, map_x, glob)
        self.assertTrue(np.all(mh[:, :, list(B1_MASKED_HERO_INDICES)] == 0.0))
        self.assertTrue(np.all(mg[:, list(B1_MASKED_GLOBAL_INDICES)] == 0.0))
        self.assertTrue(np.all(mm[:, :, MAP_INDEX["hp_or_density"]] == 0.0))


class TestSplits(unittest.TestCase):
    def test_league_taxonomy_and_series_group_id(self) -> None:
        self.assertEqual(classify_league("professional", 19785), "tier1_lan")
        self.assertEqual(classify_league("professional", 19089), "tier2_pro")
        self.assertEqual(classify_league("professional", 19885), "open_national_qualifier")
        self.assertEqual(classify_league("excluded", 17233), "excluded")
        self.assertEqual(make_series_group_id(1003, 0), "solo_1003")
        self.assertEqual(make_series_group_id(1001, 5001), "series_5001")

    def test_splits_zero_leakage_and_locked_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "matches.csv"
            manifest_path = Path(tmp) / "splits_manifest.json"
            audit_log = Path(tmp) / "test_access_audit.log"
            _write_synthetic_matches_csv(csv_path)

            manifest = build_splits_manifest(csv_path, embargo_hours=48)
            report = verify_splits_manifest(manifest)
            write_json(manifest_path, manifest)

            self.assertTrue(report["split_b_cross_patch"]["zero_leakage_verified"])
            self.assertTrue(report["split_a_chronological"]["zero_leakage_verified"])
            self.assertIn("series_9999", manifest["cross_patch_series_dropped"])
            # Match 1009 (inside 48h embargo) must not appear in B_test
            b_test_ids = {r["match_id"] for r in manifest["splits"]["split_b_cross_patch"]["test"]}
            self.assertNotIn(1009, b_test_ids)
            self.assertIn(1010, b_test_ids)

            # Locked test access must fail without both flags & stage >= 4
            with self.assertRaises(PermissionError):
                load_split_entries(manifest_path, "split_b_cross_patch", "test", stage=1)
            with self.assertRaises(PermissionError):
                load_split_entries(
                    manifest_path,
                    "split_b_cross_patch",
                    "test",
                    stage=3,
                    allow_test=True,
                    confirm_frozen_eval=True,
                )

            # Patch 7.41 in A_val must also be blocked during stage < 4
            with self.assertRaises(PermissionError):
                load_split_entries(manifest_path, "split_a_chronological", "val", stage=2)

            # Development access to B_val (7.40 only) works at stage=1
            b_val = load_split_entries(manifest_path, "split_b_cross_patch", "val", stage=1)
            self.assertTrue(all(r["major_patch"] == "7.40" for r in b_val))

            # Authorized Stage 4 confirmation access works and writes audit log
            a_test_core = load_split_entries(
                manifest_path,
                "split_a_chronological",
                "test",
                stage=4,
                allow_test=True,
                confirm_frozen_eval=True,
                core_pro_only=True,
                audit_log_path=audit_log,
                seed=0,
            )
            # 1013 (Road to ENC) excluded under core_pro_only=True, 1012 kept
            self.assertEqual([r["match_id"] for r in a_test_core], [1012])
            self.assertTrue(audit_log.exists())
            self.assertIn("split_a_chronological.test", audit_log.read_text(encoding="utf-8"))

            # Re-reading written manifest succeeds
            self.assertEqual(read_json(manifest_path)["schema_version"], 1)


if __name__ == "__main__":
    unittest.main()
