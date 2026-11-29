"""Block 3 CPU unit tests: B1 archetypes, B4 causal targets, memmap dataset & B2 perturbations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from moba2vec.archetypes import (
    extract_b1_archetypes,
    extract_b4a_winprob_samples,
    extract_b4b_vaep_samples,
    extract_b4c_teamfight_samples,
    sample_b1_gallery,
)
from moba2vec.dataset import (
    IndexedWindowDataset,
    ShardedMatchStore,
    SSLSegmentDataset,
    WindowArrays,
    apply_ablation_and_masks,
    apply_b2_perturbation,
)
from moba2vec.etl import MatchETLResult, write_sharded_dataset
from moba2vec.schema import (
    B1_MASKED_GLOBAL_INDICES,
    B1_MASKED_HERO_INDICES,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    GLOBAL_INDEX,
    HERO_CL_ONLY_INDICES,
    HERO_DIM,
    HERO_INDEX,
    HERO_NETWORTH_INDICES,
    MAP_INDEX,
    MAP_TOKEN_DIM,
    MAX_MAP_TOKENS,
    NUM_HEROES,
    PREHORN_SECONDS,
)


def _make_blank_match(
    num_frames: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    hero = np.zeros((num_frames, NUM_HEROES, HERO_DIM), dtype=np.float32)
    hero[:, :, HERO_INDEX["dist_enemy_base"]] = 0.8
    map_x = np.zeros((num_frames, MAX_MAP_TOKENS, MAP_TOKEN_DIM), dtype=np.float32)
    map_mask = np.zeros((num_frames, MAX_MAP_TOKENS), dtype=np.uint8)
    edges = np.zeros((num_frames, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=np.float32)
    glob = np.zeros((num_frames, GLOBAL_DIM), dtype=np.float32)
    glob[:, GLOBAL_INDEX["roshan_alive"]] = 1.0
    glob[:, GLOBAL_INDEX["roshan_hp_frac"]] = 1.0
    return hero, map_x, map_mask, edges, glob


class TestArchetypesAndB4(unittest.TestCase):
    def test_extracts_all_six_b1_archetypes(self) -> None:
        # 15-minute synthetic match with each archetype planted in a distinct 30s block
        num_frames = PREHORN_SECONDS + 900
        hero, map_x, map_mask, _, glob = _make_blank_match(num_frames)

        # 1. Early laning dive at g_s = 120..150
        f0 = PREHORN_SECONDS + 125
        hero[f0, 8, HERO_INDEX["cl_deaths_1s"]] = 1.0
        hero[f0, 0, HERO_INDEX["cl_kills_1s"]] = 1.0
        hero[f0, 1, HERO_INDEX["cl_assists_1s"]] = 1.0

        # 2. Smoke gank at g_s = 240..270
        f1 = PREHORN_SECONDS + 245
        hero[f1 : f1 + 10, 0:3, HERO_INDEX["buff_smoke"]] = 1.0
        hero[f1 + 12, 8, HERO_INDEX["cl_deaths_1s"]] = 1.0

        # 3. Major teamfight at g_s = 360..390
        f2 = PREHORN_SECONDS + 365
        hero[f2 : f2 + 5, 0:7, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero[f2 + 2, 5:8, HERO_INDEX["cl_deaths_1s"]] = 1.0

        # 4. Roshan contest at g_s = 480..510
        f3 = PREHORN_SECONDS + 485
        map_x[f3 : f3 + 15, 0, MAP_INDEX["is_roshan"]] = 1.0
        map_x[f3 : f3 + 15, 0, MAP_INDEX["pos_x"]] = -0.65
        map_x[f3 : f3 + 15, 0, MAP_INDEX["pos_y"]] = 0.65
        map_mask[f3 : f3 + 15, 0] = 1
        glob[f3 + 10 :, GLOBAL_INDEX["roshan_hp_frac"]] = 0.0
        glob[f3 + 10 :, GLOBAL_INDEX["roshan_alive"]] = 0.0
        hero[f3 : f3 + 15, 0:3, HERO_INDEX["pos_x"]] = -0.60
        hero[f3 : f3 + 15, 0:3, HERO_INDEX["pos_y"]] = 0.60
        hero[f3 : f3 + 15, 5:8, HERO_INDEX["pos_x"]] = -0.62
        hero[f3 : f3 + 15, 5:8, HERO_INDEX["pos_y"]] = 0.62

        # 5. High-ground siege at g_s = 600..630
        f4 = PREHORN_SECONDS + 605
        hero[f4 : f4 + 6, 0:4, HERO_INDEX["dist_enemy_base"]] = 0.20
        hero[f4 : f4 + 6, 0, HERO_INDEX["cl_dmg_dealt_buildings"]] = 1.0

        # 6. Split-push trade at g_s = 720..750
        f5 = PREHORN_SECONDS + 725
        hero[f5 : f5 + 5, 1:5, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero[f5 : f5 + 5, 1:5, HERO_INDEX["pos_x"]] = -0.60
        hero[f5 : f5 + 5, 1:5, HERO_INDEX["pos_y"]] = 0.60
        hero[f5 : f5 + 5, 0, HERO_INDEX["cl_dmg_dealt_buildings"]] = 1.0
        hero[f5 : f5 + 5, 0, HERO_INDEX["pos_x"]] = 0.60
        hero[f5 : f5 + 5, 0, HERO_INDEX["pos_y"]] = -0.60

        wins = extract_b1_archetypes(1, "series_1", hero, map_x, map_mask, glob)
        found = {w.archetype for w in wins}
        for expected in (
            "early_laning_dive",
            "smoke_gank",
            "major_teamfight",
            "roshan_contest",
            "high_ground_siege",
            "split_push_trade",
            "neutral",
        ):
            self.assertIn(expected, found)

        gallery = sample_b1_gallery(wins, distractor_ratio=2, seed=42)
        pos_n = sum(1 for w in gallery if w.archetype != "neutral")
        neu_n = sum(1 for w in gallery if w.archetype == "neutral")
        self.assertLessEqual(neu_n, pos_n * 2)

    def test_b4_causal_targets(self) -> None:
        num_frames = PREHORN_SECONDS + 1000
        hero, _, _, _, glob = _make_blank_match(num_frames)
        # Radiant takes a tower at g_s = 320 and scores 2 kills at g_s = 330
        t_ev = PREHORN_SECONDS + 320
        glob[t_ev:, GLOBAL_INDEX["diff_towers_alive"]] = 1.0 / 11.0
        glob[t_ev:, GLOBAL_INDEX["diff_net_worth"]] = 0.5
        hero[PREHORN_SECONDS + 330, 5:7, HERO_INDEX["cl_deaths_1s"]] = 1.0
        hero[
            PREHORN_SECONDS + 328 : PREHORN_SECONDS + 335, 0:6, HERO_INDEX["cl_dmg_dealt_heroes"]
        ] = 1.0

        b4a = extract_b4a_winprob_samples(1, "s1", num_frames, radiant_win=True)
        self.assertEqual([s.minute_mark for s in b4a], [5, 10, 15])
        self.assertTrue(all(s.radiant_win == 1 for s in b4a))

        b4b = extract_b4b_vaep_samples(1, "s1", hero, glob, step_s=30)
        # Query at g_s = 300 should see both radiant_tower_gain and radiant_multikill in (300, 360]
        q300 = [s for s in b4b if s.query_frame == PREHORN_SECONDS + 300]
        self.assertEqual(len(q300), 1)
        self.assertEqual(q300[0].objective_labels[0], 1)  # radiant_tower_gain
        self.assertEqual(q300[0].objective_labels[6], 1)  # radiant_multikill
        self.assertAlmostEqual(q300[0].delta_nw_60s, 0.5, places=4)

        b4c = extract_b4c_teamfight_samples(1, "s1", hero, glob)
        self.assertGreaterEqual(len(b4c), 3)
        self.assertEqual({s.k_seconds for s in b4c}, {0, 3, 5})
        self.assertTrue(all(s.radiant_won_fight == 1 for s in b4c))


class TestShardedDatasetAndPerturbations(unittest.TestCase):
    def test_store_datasets_and_perturbations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "shards"
            results: list[MatchETLResult] = []
            for mid in (101, 102):
                h, m, mk, e, g = _make_blank_match(PREHORN_SECONDS + 300)
                h[:, :, :] = 0.5
                m[:, :4, :] = 0.25
                mk[:, :4] = 1
                g[:, :] = 0.25
                results.append(
                    MatchETLResult(
                        match_id=mid,
                        quarantined=False,
                        quarantine_reason="",
                        num_frames=PREHORN_SECONDS + 300,
                        duration_s=299,
                        alignment=None,
                        hero_x=h.astype(np.float16),
                        map_x=m.astype(np.float16),
                        map_mask=mk,
                        edges_cl=e.astype(np.float16),
                        global_x=g.astype(np.float16),
                        hero_ids=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
                        creepdeath_missing_frac=0.1,
                    )
                )
            write_sharded_dataset(results, shard_dir, shard_size=1)
            store = ShardedMatchStore(shard_dir)
            self.assertEqual(store.match_ids(), [101, 102])

            # Test SSLSegmentDataset with DataLoader
            ssl_ds = SSLSegmentDataset(store, [101, 102], window_s=30, segments_per_match=4)
            loader = DataLoader(ssl_ds, batch_size=2, num_workers=0)
            batch = next(iter(loader))
            self.assertEqual(
                tuple(batch["view1"]["hero_x"].shape), (2, 4, 30, NUM_HEROES, HERO_DIM)
            )
            self.assertEqual(tuple(batch["match_id"].shape), (2, 4))

            # Test IndexedWindowDataset with Event-Tag-Masked
            idx_ds = IndexedWindowDataset(
                store, [(101, 60), (102, 90)], window_s=30, event_tag_masked=True
            )
            item = idx_ds[0]
            self.assertTrue(bool((item["hero_x"][:, :, list(B1_MASKED_HERO_INDICES)] == 0.0).all()))
            self.assertTrue(
                bool((item["global_x"][:, list(B1_MASKED_GLOBAL_INDICES)] == 0.0).all())
            )

            # Test modality & networth ablations + temporal hold
            win = store.read_window(101, 60, 30)
            st_only = apply_ablation_and_masks(
                win, modality="st_only", drop_networth=True, temporal_step_s=5
            )
            self.assertTrue(np.all(st_only.hero_x[:, :, list(HERO_CL_ONLY_INDICES)] == 0.0))
            self.assertTrue(np.all(st_only.hero_x[:, :, list(HERO_NETWORTH_INDICES)] == 0.0))
            self.assertFalse(np.any(st_only.map_mask))

            # Test all B2 perturbations run cleanly without NaN
            rng = np.random.default_rng(123)
            for kind in (
                "temporal_drop",
                "spatial_jitter",
                "temporal_shift",
                "modality_dropout",
                "draft_mask",
            ):
                p_win: WindowArrays = apply_b2_perturbation(win, kind, 2, rng)
                self.assertEqual(p_win.hero_x.shape, win.hero_x.shape)
                self.assertTrue(np.isfinite(p_win.hero_x).all())


if __name__ == "__main__":
    unittest.main()
