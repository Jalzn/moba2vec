"""Stage 0 Protocol Integrity tests for Wave 1 fixes.

Covers:
  1. Complete Benchmark 1 Event-Tag-Masked zero-leakage (hero, map_x, map_mask, edges_cl,
     global_x) and exact 0.0 difference through MOBA2VecV4, plus T_180 commutativity.
  2. Benchmark 4c true fight-onset anchoring, zero k=0s overlap, and late-kill capture.
  3. Benchmark 4b Schema v2 simultaneous tower/rax trades and strict 1->0 Roshan death.
  4. Decision D7 sample-weighted series inference and exact series-swap AUROC / Macro AUPRC
     permutation tests.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from moba2vec.archetypes import extract_b4b_vaep_samples, extract_b4c_teamfight_samples
from moba2vec.determinism import seed_everything
from moba2vec.metrics import (
    binary_prob_metrics,
    fast_binary_auprc,
    fast_binary_auroc,
    fast_macro_auprc,
    holm_bonferroni,
    paired_series_metric_permutation,
    paired_series_permutation_weighted,
)
from moba2vec.model_v4 import MOBA2VecV4, MOBA2VecV4Config
from moba2vec.schema import (
    B1_MASKED_EDGE_CL_INDICES,
    B1_MASKED_GLOBAL_INDICES,
    B1_MASKED_HERO_INDICES,
    EDGE_CL_CHANNELS,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    GLOBAL_DIM_V2,
    GLOBAL_EVENT_TAG_MASK_INDICES_V2,
    GLOBAL_INDEX,
    GLOBAL_INDEX_V2,
    HERO_DIM,
    HERO_DIM_V2,
    HERO_EVENT_TAG_MASK_INDICES_V2,
    HERO_INDEX,
    HERO_INDEX_V2,
    MAP_DIM_V2,
    MAP_INDEX,
    MAP_TOKEN_DIM,
    MAP_TYPE_INDEX,
    MAX_MAP_TOKENS,
    MAX_MAP_TOKENS_V2,
    NUM_HEROES,
    PREHORN_SECONDS,
    SCHEMA_VERSION_V2,
    apply_event_tag_mask_window,
    apply_t_swap_window,
)


def _load_v4_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_v4_experiment.py"
    spec = importlib.util.spec_from_file_location("run_v4_experiment_proto", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestB1EventTagMaskZeroLeakage(unittest.TestCase):
    def test_v2_all_event_leaks_closed_including_model_v4_output(self) -> None:
        """Killing Roshan/building, activating Smoke, and tower dmg produce exact 0.0 diff."""
        seed_everything(17, deterministic_algorithms=False)
        rng = np.random.default_rng(17)
        t_len = 16

        # Build a clean Schema v2 window with Roshan (tok 0), building (tok 1),
        # ward (tok 2), wave_top (tok 3), and rune (tok 4).
        hero_a = rng.normal(0.0, 0.35, size=(t_len, NUM_HEROES, HERO_DIM_V2)).astype(np.float32)
        map_a = np.zeros((t_len, MAX_MAP_TOKENS_V2, MAP_DIM_V2), dtype=np.float32)
        mask_a = np.zeros((t_len, MAX_MAP_TOKENS_V2), dtype=np.bool_)
        mask_a[:, :5] = True

        # Token 0: Roshan alive
        map_a[:, 0, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["roshan"]) / 11.0
        map_a[:, 0, MAP_INDEX["pos_x"]] = -0.65
        map_a[:, 0, MAP_INDEX["pos_y"]] = 0.65
        map_a[:, 0, MAP_INDEX["hp_or_density"]] = 1.0
        map_a[:, 0, MAP_INDEX["is_roshan"]] = 1.0

        # Token 1: Tower alive
        map_a[:, 1, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["tower"]) / 11.0
        map_a[:, 1, MAP_INDEX["side"]] = 1.0
        map_a[:, 1, MAP_INDEX["pos_x"]] = 0.30
        map_a[:, 1, MAP_INDEX["pos_y"]] = 0.40
        map_a[:, 1, MAP_INDEX["hp_or_density"]] = 0.85
        map_a[:, 1, MAP_INDEX["is_building"]] = 1.0

        # Token 2: Observer ward (must survive Event-Tag-Masking)
        map_a[:, 2, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["obs_ward"]) / 11.0
        map_a[:, 2, MAP_INDEX["side"]] = -1.0
        map_a[:, 2, MAP_INDEX["pos_x"]] = 0.10
        map_a[:, 2, MAP_INDEX["pos_y"]] = -0.20
        map_a[:, 2, MAP_INDEX["hp_or_density"]] = 0.60
        map_a[:, 2, MAP_INDEX["is_ward"]] = 1.0

        # Token 3: Lane wave (must survive Event-Tag-Masking)
        map_a[:, 3, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["wave_top"]) / 11.0
        map_a[:, 3, MAP_INDEX["pos_x"]] = -0.45
        map_a[:, 3, MAP_INDEX["pos_y"]] = 0.55
        map_a[:, 3, MAP_INDEX["is_wave"]] = 1.0
        map_a[:, 3, MAP_INDEX["wave_balance_signed"]] = 0.25

        # Token 4: Rune (must survive Event-Tag-Masking)
        map_a[:, 4, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["rune"]) / 11.0
        map_a[:, 4, MAP_INDEX["pos_x"]] = 0.20
        map_a[:, 4, MAP_INDEX["pos_y"]] = 0.20
        map_a[:, 4, 14] = 1.0  # is_rune_token

        edges_a = rng.uniform(0.0, 0.4, size=(t_len, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(
            np.float32
        )
        glob_a = rng.normal(0.0, 0.35, size=(t_len, GLOBAL_DIM_V2)).astype(np.float32)
        glob_a[:, GLOBAL_INDEX["roshan_alive"]] = 1.0
        glob_a[:, GLOBAL_INDEX["roshan_hp_frac"]] = 1.0
        glob_a[:, GLOBAL_INDEX_V2["dir_towers_alive_norm"]] = 11.0 / 11.0

        # Construct perturbed window B where Roshan dies, Tower dies, Smoke activates, and
        # cumulative tower damage + item uses + smoke ally edges all fire!
        hero_b = hero_a.copy()
        map_b = map_a.copy()
        mask_b = mask_a.copy()
        edges_b = edges_a.copy()
        glob_b = glob_a.copy()

        # 1. Kill Roshan at t >= 8: token vanishes completely from map_mask and map_x
        mask_b[8:, 0] = False
        map_b[8:, 0, :] = 0.0
        glob_b[8:, GLOBAL_INDEX["roshan_alive"]] = 0.0
        glob_b[8:, GLOBAL_INDEX["roshan_hp_frac"]] = 0.0
        glob_b[8:, GLOBAL_INDEX["aegis_time_remaining"]] = 1.0
        glob_b[8:, GLOBAL_INDEX["aegis_side"]] = -1.0
        glob_b[8:, GLOBAL_INDEX_V2["roshan_respawn_window"]] = 1.0
        glob_b[8:, GLOBAL_INDEX_V2["time_since_roshan_death_norm"]] = 0.3
        hero_b[5:8, 0, HERO_INDEX_V2["cl_roshan_dmg_1s"]] = 3.5
        hero_b[8:, 0, HERO_INDEX["has_aegis"]] = 1.0

        # 2. Kill Building at t >= 10: token vanishes and tower damage cum + 1s spike
        mask_b[10:, 1] = False
        map_b[10:, 1, :] = 0.0
        hero_b[6:10, 1, HERO_INDEX["cl_dmg_dealt_buildings"]] = 2.5
        hero_b[6:, 1, HERO_INDEX["asinh_tower_dmg_cum"]] += 1.75
        glob_b[10:, GLOBAL_INDEX["diff_towers_alive"]] += 1.0 / 11.0
        glob_b[10:, GLOBAL_INDEX_V2["dir_towers_alive_norm"]] = 10.0 / 11.0
        glob_b[9:, GLOBAL_INDEX["glyph_dire_recent"]] = 1.0

        # 3. Activate Smoke of Deceit at t = 4: buff_smoke, item_uses, smokes_used, edges_cl[..., 1]
        hero_b[4, 2, HERO_INDEX["cl_item_uses_1s"]] += 2.0
        hero_b[4:, 2, HERO_INDEX["asinh_smokes_used"]] += 1.0
        hero_b[4:12, :5, HERO_INDEX["buff_smoke"]] = 1.0
        glob_b[4:12, GLOBAL_INDEX["smoke_radiant_recent"]] = 1.0
        smoke_edge_ch = EDGE_CL_CHANNELS.index("heal_or_buff_i_to_j")
        edges_b[4:12, 2, :5, smoke_edge_ch] = 2.0

        # Apply Event-Tag-Masking to both windows
        ma = apply_event_tag_mask_window(hero_a, map_a, mask_a, edges_a, glob_a)
        mb = apply_event_tag_mask_window(hero_b, map_b, mask_b, edges_b, glob_b)

        # Verify exact 0.0 difference on ALL 5 masked arrays
        for arr_a, arr_b, name in zip(
            ma, mb, ("hero_x", "map_x", "map_mask", "edges_cl", "global_x"), strict=True
        ):
            if arr_a.dtype == np.bool_:
                np.testing.assert_array_equal(arr_a, arr_b, err_msg=f"Leak in {name}")
            else:
                diff = float(np.max(np.abs(arr_a - arr_b)))
                self.assertEqual(diff, 0.0, f"Non-zero B1 Masked leak in {name}: {diff}")

        # Verify masked channels are strictly zero while ward/wave/rune & non-smoke edges survive
        mh, mm, mmk, me, mg = ma
        self.assertIn(HERO_INDEX["asinh_tower_dmg_cum"], B1_MASKED_HERO_INDICES)
        self.assertIn(HERO_INDEX["cl_item_uses_1s"], B1_MASKED_HERO_INDICES)
        self.assertIn(HERO_INDEX["asinh_tower_dmg_cum"], HERO_EVENT_TAG_MASK_INDICES_V2)
        self.assertIn(HERO_INDEX["cl_item_uses_1s"], HERO_EVENT_TAG_MASK_INDICES_V2)
        self.assertEqual(B1_MASKED_EDGE_CL_INDICES, (smoke_edge_ch,))
        self.assertEqual(float(np.max(np.abs(mh[:, :, list(HERO_EVENT_TAG_MASK_INDICES_V2)]))), 0.0)
        self.assertEqual(float(np.max(np.abs(mg[:, list(GLOBAL_EVENT_TAG_MASK_INDICES_V2)]))), 0.0)
        self.assertEqual(float(np.max(np.abs(me[:, :, :, list(B1_MASKED_EDGE_CL_INDICES)]))), 0.0)
        self.assertFalse(bool(np.any(mmk[:, :2])))
        self.assertEqual(float(np.max(np.abs(mm[:, :2, :]))), 0.0)
        self.assertTrue(bool(np.all(mmk[:, 2:5])))
        np.testing.assert_array_equal(mm[:, 2:5, :], map_a[:, 2:5, :])
        np.testing.assert_array_equal(me[:, :, :, 0], edges_a[:, :, :, 0])

        # Pass BOTH masked windows through MOBA2VecV4 (causal=False) -> exact 0.0 output diff
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        model = MOBA2VecV4(cfg).eval()
        with torch.no_grad():
            out_a = model(
                torch.from_numpy(ma[0]).unsqueeze(0),
                torch.from_numpy(ma[1]).unsqueeze(0),
                torch.from_numpy(ma[2]).unsqueeze(0),
                torch.from_numpy(ma[3]).unsqueeze(0),
                torch.from_numpy(ma[4]).unsqueeze(0),
                causal=False,
            )
            out_b = model(
                torch.from_numpy(mb[0]).unsqueeze(0),
                torch.from_numpy(mb[1]).unsqueeze(0),
                torch.from_numpy(mb[2]).unsqueeze(0),
                torch.from_numpy(mb[3]).unsqueeze(0),
                torch.from_numpy(mb[4]).unsqueeze(0),
                causal=False,
            )
            for key in ("z_sym", "z_diff", "z_full", "f_sym", "f_diff"):
                diff_t = float((out_a[key] - out_b[key]).abs().max().item())
                self.assertEqual(diff_t, 0.0, f"MOBA2VecV4 output leak on {key}: {diff_t}")

    def test_mask_window_commutes_with_t_swap_v1_and_v2(self) -> None:
        """apply_event_tag_mask_window commutes with apply_t_swap_window with +0.0 masked values."""
        rng = np.random.default_rng(99)
        for h_dim, m_tok, m_dim, g_dim in (
            (HERO_DIM, MAX_MAP_TOKENS, MAP_TOKEN_DIM, GLOBAL_DIM),
            (HERO_DIM_V2, MAX_MAP_TOKENS_V2, MAP_DIM_V2, GLOBAL_DIM_V2),
        ):
            hero = rng.uniform(0.2, 1.0, size=(8, NUM_HEROES, h_dim)).astype(np.float32)
            map_x = rng.uniform(0.2, 1.0, size=(8, m_tok, m_dim)).astype(np.float32)
            map_x[:, :, MAP_INDEX["is_building"]] = 0.0
            map_x[:, :, MAP_INDEX["is_roshan"]] = 0.0
            map_x[:, 0, MAP_INDEX["is_building"]] = 1.0
            map_x[:, 1, MAP_INDEX["is_roshan"]] = 1.0
            map_x[:, 2, MAP_INDEX["is_wave"]] = 1.0
            map_x[:, 2, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["wave_top"]) / 11.0
            map_mask = np.zeros((8, m_tok), dtype=np.bool_)
            map_mask[:, :4] = True
            edges = rng.uniform(0.1, 1.0, size=(8, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(
                np.float32
            )
            glob = rng.uniform(0.2, 1.0, size=(8, g_dim)).astype(np.float32)

            # Path A: T_swap then mask
            sh, sm, se, sg = apply_t_swap_window(hero, map_x, edges, glob)
            a_h, a_m, a_mk, a_e, a_g = apply_event_tag_mask_window(sh, sm, map_mask, se, sg)

            # Path B: mask then T_swap
            mh, mm, mmk, me, mg = apply_event_tag_mask_window(hero, map_x, map_mask, edges, glob)
            b_h, b_m, b_e, b_g = apply_t_swap_window(mh, mm, me, mg)

            np.testing.assert_array_equal(a_h, b_h)
            np.testing.assert_array_equal(a_m, b_m)
            np.testing.assert_array_equal(a_mk, mmk)
            np.testing.assert_array_equal(a_e, b_e)
            np.testing.assert_array_equal(a_g, b_g)

            # Bit-for-bit signbit parity between (T_swap -> mask) and (mask -> T_swap)
            np.testing.assert_array_equal(np.signbit(a_h), np.signbit(b_h))
            np.testing.assert_array_equal(np.signbit(a_m), np.signbit(b_m))
            np.testing.assert_array_equal(np.signbit(a_e), np.signbit(b_e))
            np.testing.assert_array_equal(np.signbit(a_g), np.signbit(b_g))

            # Verify strictly +0.0 (no negative-zero artifacts) on masked entries after mask_window
            hero_cols = (
                HERO_EVENT_TAG_MASK_INDICES_V2 if h_dim == HERO_DIM_V2 else B1_MASKED_HERO_INDICES
            )
            glob_cols = (
                GLOBAL_EVENT_TAG_MASK_INDICES_V2
                if g_dim == GLOBAL_DIM_V2
                else B1_MASKED_GLOBAL_INDICES
            )
            self.assertFalse(bool(np.any(np.signbit(a_h[:, :, list(hero_cols)]))))
            self.assertFalse(bool(np.any(np.signbit(a_g[:, list(glob_cols)]))))
            self.assertFalse(bool(np.any(np.signbit(a_m[:, :2, :]))))
            self.assertFalse(
                bool(np.any(np.signbit(a_e[:, :, :, list(B1_MASKED_EDGE_CL_INDICES)])))
            )
            self.assertFalse(bool(np.any(np.signbit(b_h[:, :, list(hero_cols)]))))
            self.assertFalse(bool(np.any(np.signbit(b_g[:, list(glob_cols)]))))
            self.assertFalse(bool(np.any(np.signbit(b_m[:, :2, :]))))
            self.assertFalse(
                bool(np.any(np.signbit(b_e[:, :, :, list(B1_MASKED_EDGE_CL_INDICES)])))
            )


class TestB4cAndB4bLabels(unittest.TestCase):
    def test_b4c_true_onset_anchoring_zero_k0_overlap_and_late_kills(self) -> None:
        """B4c anchors to true onset, has zero k=0s overlap, and captures late kills."""
        num_frames = PREHORN_SECONDS + 600
        hero = np.zeros((num_frames, NUM_HEROES, HERO_DIM_V2), dtype=np.float32)
        glob = np.zeros((num_frames, GLOBAL_DIM_V2), dtype=np.float32)

        # Isolated 1-second lane poke 20s before the real teamfight (must NOT anchor onset!)
        f_poke = PREHORN_SECONDS + 280
        hero[f_poke, 0, HERO_INDEX["cl_dmg_dealt_heroes"]] = 0.5
        hero[f_poke, 5, HERO_INDEX["cl_dmg_taken_heroes"]] = 0.5

        # True teamfight onset at f_fight = PREHORN + 300 with sustained combat and late kills
        f_fight = PREHORN_SECONDS + 300
        hero[f_fight : f_fight + 23, 0:6, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero[f_fight : f_fight + 23, 5:10, HERO_INDEX["cl_dmg_taken_heroes"]] = 1.0
        # Late Radiant kills at +18s and +22s (well inside [f_fight, f_fight + 25))
        hero[f_fight + 18, 5, HERO_INDEX["cl_deaths_1s"]] = 1.0
        hero[f_fight + 22, 6, HERO_INDEX["cl_deaths_1s"]] = 1.0

        samples = extract_b4c_teamfight_samples(101, "series_1", hero, glob, window_s=30)
        self.assertEqual(len(samples), 3)
        by_k = {s.k_seconds: s for s in samples}
        self.assertEqual(set(by_k.keys()), {0, 3, 5})

        # Onset anchored strictly to f_fight (NOT 20-24s early and NOT f_poke!)
        for s in samples:
            self.assertEqual(s.onset_frame, f_fight)
            self.assertEqual(s.radiant_won_fight, 1)

        # k=0s ends at f_fight - 1 -> causal window [f_fight - 30, f_fight - 1] has ZERO overlap
        self.assertEqual(by_k[0].query_frame, f_fight - 1)
        k0_start = by_k[0].query_frame - 30 + 1
        k0_end = by_k[0].query_frame + 1  # exclusive
        self.assertEqual(k0_start, f_fight - 30)
        self.assertEqual(k0_end, f_fight)
        # Zero fight frames appear in k=0s window
        self.assertEqual(
            float(np.sum(hero[f_fight - 5 : k0_end, :, HERO_INDEX["cl_dmg_dealt_heroes"]])), 0.0
        )
        self.assertEqual(float(np.sum(hero[k0_start:k0_end, :, HERO_INDEX["cl_deaths_1s"]])), 0.0)

        # k=3s ends at f_fight + 2 (exact 3s into fight); k=5s ends at f_fight + 4 (exact 5s)
        self.assertEqual(by_k[3].query_frame, f_fight + 2)
        self.assertEqual(by_k[5].query_frame, f_fight + 4)

    def test_b4c_strict_onset_late_kill_min_start_1v1_poke_and_dnw_span(self) -> None:
        """Verify all 4 B4c onset audit fixes: zero pre-combat, min_start, 1v1 poke, dnw span."""
        num_frames = PREHORN_SECONDS + 400

        # (a) Late-kill shift (T+22, T+25): combat starts at T; [T, T+25) has 1 kill while
        # [T+1, T+26) has 2 kills. Strict pre-onset check (> 0) must NOT slip onset to T+1.
        hero_a = np.zeros((num_frames, NUM_HEROES, HERO_DIM_V2), dtype=np.float32)
        glob_a = np.zeros((num_frames, GLOBAL_DIM_V2), dtype=np.float32)
        t0 = PREHORN_SECONDS + 150
        hero_a[t0 : t0 + 26, 0:5, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero_a[t0 : t0 + 26, 5:10, HERO_INDEX["cl_dmg_taken_heroes"]] = 1.0
        hero_a[t0 + 22, 5, HERO_INDEX["cl_deaths_1s"]] = 1.0
        hero_a[t0 + 25, 6, HERO_INDEX["cl_deaths_1s"]] = 1.0
        samples_a = extract_b4c_teamfight_samples(111, "s_a", hero_a, glob_a, window_s=30)
        self.assertEqual(samples_a, [])

        # (b) f == min_start_frame pre-combat rejection: active combat at min_start - 1 must
        # reject onset at min_start so k=0s never sees combat at query_frame = min_start - 1.
        hero_b = np.zeros((num_frames, NUM_HEROES, HERO_DIM_V2), dtype=np.float32)
        glob_b = np.zeros((num_frames, GLOBAL_DIM_V2), dtype=np.float32)
        min_start = max(30, PREHORN_SECONDS + 30)
        hero_b[min_start - 1, 0, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero_b[min_start : min_start + 10, 0:5, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero_b[min_start : min_start + 10, 5:10, HERO_INDEX["cl_dmg_taken_heroes"]] = 1.0
        hero_b[min_start + 3, 5, HERO_INDEX["cl_deaths_1s"]] = 1.0
        hero_b[min_start + 5, 6, HERO_INDEX["cl_deaths_1s"]] = 1.0
        samples_b = extract_b4c_teamfight_samples(112, "s_b", hero_b, glob_b, window_s=30)
        self.assertEqual(samples_b, [])

        # (c) 1v1 poke at T (2 heroes trading for 2s, 0 deaths) followed by 5v5 at T+19 must
        # anchor strictly on T+19 (not on the 1v1 poke at T).
        hero_c = np.zeros((num_frames, NUM_HEROES, HERO_DIM_V2), dtype=np.float32)
        glob_c = np.zeros((num_frames, GLOBAL_DIM_V2), dtype=np.float32)
        t_poke = PREHORN_SECONDS + 180
        hero_c[t_poke : t_poke + 2, 0, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero_c[t_poke : t_poke + 2, 5, HERO_INDEX["cl_dmg_taken_heroes"]] = 1.0
        t_5v5 = t_poke + 19
        hero_c[t_5v5 : t_5v5 + 10, 0:5, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero_c[t_5v5 : t_5v5 + 10, 5:10, HERO_INDEX["cl_dmg_taken_heroes"]] = 1.0
        hero_c[t_5v5 + 2, 5, HERO_INDEX["cl_deaths_1s"]] = 1.0
        hero_c[t_5v5 + 4, 6, HERO_INDEX["cl_deaths_1s"]] = 1.0
        samples_c = extract_b4c_teamfight_samples(113, "s_c", hero_c, glob_c, window_s=30)
        self.assertEqual(len(samples_c), 3)
        for s in samples_c:
            self.assertEqual(s.onset_frame, t_5v5)

        # (d) dnw tie-break uses nw_diff[span_end - 1] - nw_diff[f - 1] (no 1s peek past span).
        hero_d = np.zeros((num_frames, NUM_HEROES, HERO_DIM_V2), dtype=np.float32)
        glob_d = np.zeros((num_frames, GLOBAL_DIM_V2), dtype=np.float32)
        t_tie = PREHORN_SECONDS + 200
        fight_span = 25
        hero_d[t_tie : t_tie + 10, 0:5, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.0
        hero_d[t_tie : t_tie + 10, 5:10, HERO_INDEX["cl_dmg_taken_heroes"]] = 1.0
        # Tied kills: 1 Radiant kill (hero 5 dies) and 1 Dire kill (hero 0 dies)
        hero_d[t_tie + 3, 5, HERO_INDEX["cl_deaths_1s"]] = 1.0
        hero_d[t_tie + 4, 0, HERO_INDEX["cl_deaths_1s"]] = 1.0
        glob_d[t_tie - 1, GLOBAL_INDEX["diff_net_worth"]] = 0.0
        glob_d[t_tie + fight_span - 1, GLOBAL_INDEX["diff_net_worth"]] = -5.0  # Dire ahead at end
        glob_d[t_tie + fight_span, GLOBAL_INDEX["diff_net_worth"]] = 100.0  # 1s past fight span!
        samples_d = extract_b4c_teamfight_samples(
            114, "s_d", hero_d, glob_d, window_s=30, fight_span_s=fight_span
        )
        self.assertEqual(len(samples_d), 3)
        for s in samples_d:
            self.assertEqual(s.radiant_won_fight, 0)

    def test_b4b_v2_simultaneous_trades_and_roshan_respawn_guard(self) -> None:
        """Schema v2 detects simultaneous tower/rax trades and ignores Roshan 0->1 respawns."""
        num_frames = PREHORN_SECONDS + 500
        hero = np.zeros((num_frames, NUM_HEROES, HERO_DIM_V2), dtype=np.float32)
        glob = np.zeros((num_frames, GLOBAL_DIM_V2), dtype=np.float32)

        # Baseline structure counts: 11 towers and 6 barracks each
        glob[:, GLOBAL_INDEX_V2["rad_towers_alive_norm"]] = 11.0 / 11.0
        glob[:, GLOBAL_INDEX_V2["dir_towers_alive_norm"]] = 11.0 / 11.0
        glob[:, GLOBAL_INDEX_V2["rad_rax_alive_norm"]] = 6.0 / 6.0
        glob[:, GLOBAL_INDEX_V2["dir_rax_alive_norm"]] = 6.0 / 6.0

        # Event 1 (g_s in (120, 180]): simultaneous Radiant + Dire tower AND barracks trade!
        # Net diff_towers_alive and diff_barracks_alive stay 0.0, but BOTH teams lose structures.
        f_trade = PREHORN_SECONDS + 150
        glob[f_trade:, GLOBAL_INDEX_V2["rad_towers_alive_norm"]] = 10.0 / 11.0
        glob[f_trade:, GLOBAL_INDEX_V2["dir_towers_alive_norm"]] = 10.0 / 11.0
        glob[f_trade:, GLOBAL_INDEX_V2["rad_rax_alive_norm"]] = 5.0 / 6.0
        glob[f_trade:, GLOBAL_INDEX_V2["dir_rax_alive_norm"]] = 5.0 / 6.0
        # diff channels remain 0.0 throughout trade
        glob[:, GLOBAL_INDEX["diff_towers_alive"]] = 0.0
        glob[:, GLOBAL_INDEX["diff_barracks_alive"]] = 0.0

        # Event 2 (g_s in (210, 270]): Roshan RESPAWNS (0 -> 1) at g_s = 240 with ambient aegis_side
        # Roshan starts dead (0.0) until g_s = 240, then becomes alive (1.0) at 240..339
        f_respawn = PREHORN_SECONDS + 240
        f_rosh_kill = PREHORN_SECONDS + 340
        glob[:f_respawn, GLOBAL_INDEX["roshan_alive"]] = 0.0
        glob[f_respawn:f_rosh_kill, GLOBAL_INDEX["roshan_alive"]] = 1.0
        glob[f_rosh_kill:, GLOBAL_INDEX["roshan_alive"]] = 0.0
        # Ambient aegis_side during respawn window must NOT falsely trigger roshan kill!
        glob[PREHORN_SECONDS + 210 : PREHORN_SECONDS + 275, GLOBAL_INDEX["aegis_side"]] = -1.0
        # Real Dire Aegis pickup after 1 -> 0 Roshan death at g_s = 340
        glob[f_rosh_kill : f_rosh_kill + 20, GLOBAL_INDEX["aegis_side"]] = 1.0

        samples = extract_b4b_vaep_samples(202, "series_2", hero, glob, step_s=30)
        by_q = {s.query_frame: s for s in samples}

        # Check simultaneous trade window q_f = PREHORN + 120 -> fut_f = PREHORN + 180
        s_trade = by_q[PREHORN_SECONDS + 120]
        self.assertEqual(s_trade.objective_labels[0], 1)  # radiant_tower_gain
        self.assertEqual(s_trade.objective_labels[1], 1)  # dire_tower_gain
        self.assertEqual(s_trade.objective_labels[2], 1)  # radiant_rax_gain
        self.assertEqual(s_trade.objective_labels[3], 1)  # dire_rax_gain

        # Check Roshan respawn window q_f = PREHORN + 210 -> fut_f = PREHORN + 270 (0 -> 1 ONLY!)
        s_respawn = by_q[PREHORN_SECONDS + 210]
        self.assertEqual(s_respawn.objective_labels[4], 0)  # radiant_roshan must be 0
        self.assertEqual(s_respawn.objective_labels[5], 0)  # dire_roshan must be 0

        # Check real Roshan kill window q_f = PREHORN + 300 -> fut_f = PREHORN + 360 (1 -> 0!)
        s_kill = by_q[PREHORN_SECONDS + 300]
        self.assertEqual(s_kill.objective_labels[4], 0)  # radiant_roshan
        self.assertEqual(s_kill.objective_labels[5], 1)  # dire_roshan


class TestD7WeightedAndRankSeriesInference(unittest.TestCase):
    def test_fast_rank_metrics_match_sklearn_with_ties(self) -> None:
        rng = np.random.default_rng(7)
        y1 = rng.integers(0, 2, size=500, dtype=np.int64)
        # Deliberately include ties by rounding scores to 1 decimal place
        s1 = np.round(rng.uniform(0.0, 1.0, size=500), 1).astype(np.float64)
        self.assertAlmostEqual(fast_binary_auroc(y1, s1), float(roc_auc_score(y1, s1)), places=12)
        self.assertAlmostEqual(
            fast_binary_auprc(y1, s1), float(average_precision_score(y1, s1)), places=12
        )

        y2 = rng.integers(0, 2, size=(400, 4), dtype=np.int64)
        s2 = np.round(rng.uniform(0.0, 1.0, size=(400, 4)), 2).astype(np.float64)
        expected_macro = float(
            np.mean([average_precision_score(y2[:, j], s2[:, j]) for j in range(4)])
        )
        self.assertAlmostEqual(fast_macro_auprc(y2, s2), expected_macro, places=12)

    def test_paired_series_permutation_weighted_exact_estimand_and_d7_integration(self) -> None:
        """Sample-weighted delta matches exact global weighted mean even under unequal sizes."""
        # 19 tiny series (weight=1) where cand = base - 0.01, and 1 large series (weight=200)
        # where cand = base + 0.10 -> unweighted mean delta is NEGATIVE, weighted is POSITIVE!
        base_m = np.full(20, 0.50, dtype=np.float64)
        cand_m = np.array([0.49] * 19 + [0.60], dtype=np.float64)
        weights = np.array([1.0] * 19 + [200.0], dtype=np.float64)

        res = paired_series_permutation_weighted(
            base_m, cand_m, weights, num_permutations=2000, num_resamples=1000, seed=0
        )
        expected_base = float(np.sum(weights * base_m) / np.sum(weights))
        expected_cand = float(np.sum(weights * cand_m) / np.sum(weights))
        self.assertAlmostEqual(res.mean_baseline, expected_base, places=12)
        self.assertAlmostEqual(res.mean_candidate, expected_cand, places=12)
        self.assertAlmostEqual(res.delta, expected_cand - expected_base, places=12)
        self.assertGreater(res.delta, 0.0)  # opposite sign to unweighted mean (-0.0045)

        # Identical models -> p_value == 1.0, delta == 0.0
        res_tie = paired_series_permutation_weighted(
            base_m, base_m, weights, num_permutations=1000, num_resamples=500, seed=0
        )
        self.assertEqual(res_tie.delta, 0.0)
        self.assertEqual(res_tie.p_value, 1.0)

        # Strictly dominating candidate across 25 unequally weighted series -> p < 0.01
        rng = np.random.default_rng(42)
        w25 = rng.integers(1, 50, size=25).astype(np.float64)
        b25 = rng.uniform(0.3, 0.5, size=25)
        c25 = b25 + 0.08
        res_dom = paired_series_permutation_weighted(
            b25, c25, w25, num_permutations=2000, num_resamples=1000, seed=0
        )
        self.assertAlmostEqual(res_dom.delta, 0.08, places=12)
        self.assertLess(res_dom.p_value, 0.01)
        self.assertGreater(res_dom.ci_low, 0.0)

        # End-to-end check with run_v4_experiment.save_series_scores + run_compare_d7
        v4_script = _load_v4_script_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sids = np.array([f"series_{i:02d}" for i in range(25)], dtype=np.str_)
            v4_script.save_series_scores(
                root / "base" / "series_scores.npz",
                {"b1_masked_map": (sids, b25, w25)},
            )
            v4_script.save_series_scores(
                root / "cand" / "series_scores.npz",
                {"b1_masked_map": (sids, c25, w25)},
            )
            d7 = v4_script.run_compare_d7(
                root / "base",
                [root / "cand"],
                num_permutations=1000,
                bootstrap_resamples=500,
                seed=0,
            )
            comp = d7["comparisons"][0]
            self.assertAlmostEqual(
                float(comp["mean_baseline"]), float(np.sum(w25 * b25) / np.sum(w25)), places=12
            )
            self.assertAlmostEqual(
                float(comp["mean_candidate"]), float(np.sum(w25 * c25) / np.sum(w25)), places=12
            )
            self.assertTrue(bool(comp["significant_improvement"]))

    def test_paired_series_metric_permutation_auroc_and_macro_auprc(self) -> None:
        """Exact series-swap permutation test validates null & dominating models for AUROC/AUPRC."""
        rng = np.random.default_rng(123)
        n_series = 30
        per_series = 20
        n = n_series * per_series
        series_ids = [f"series_{s:02d}" for s in range(n_series) for _ in range(per_series)]
        y_bin = rng.integers(0, 2, size=n, dtype=np.int64)
        base_s = 0.6 * y_bin.astype(np.float64) + rng.normal(0.0, 1.0, size=n)

        # 1. Identical models -> delta == 0.0, p == 1.0
        res_eq = paired_series_metric_permutation(
            y_bin,
            base_s,
            base_s,
            series_ids,
            fast_binary_auroc,
            num_permutations=300,
            num_resamples=200,
            seed=0,
        )
        self.assertEqual(res_eq.delta, 0.0)
        self.assertEqual(res_eq.p_value, 1.0)

        # 2. Exchangeable equal-skill models under H_0 -> p-values follow Uniform(0, 1)
        null_pvals: list[float] = []
        for trial in range(20):
            s_a = 0.6 * y_bin.astype(np.float64) + rng.normal(0.0, 1.0, size=n)
            s_b = 0.6 * y_bin.astype(np.float64) + rng.normal(0.0, 1.0, size=n)
            res_null = paired_series_metric_permutation(
                y_bin,
                s_a,
                s_b,
                series_ids,
                fast_binary_auroc,
                num_permutations=200,
                num_resamples=50,
                seed=10 + trial,
            )
            null_pvals.append(res_null.p_value)
        mean_null_p = float(np.mean(null_pvals))
        self.assertGreater(mean_null_p, 0.25)
        self.assertLess(mean_null_p, 0.75)
        self.assertLessEqual(sum(p < 0.05 for p in null_pvals), 4)

        # 3. Strictly dominating candidate on AUROC -> delta > 0, CI > 0, p < 0.01
        dom_cand = 1.6 * y_bin.astype(np.float64) + rng.normal(0.0, 0.8, size=n)
        res_dom = paired_series_metric_permutation(
            y_bin,
            base_s,
            dom_cand,
            series_ids,
            fast_binary_auroc,
            num_permutations=500,
            num_resamples=300,
            seed=2,
        )
        self.assertGreater(res_dom.delta, 0.10)
        self.assertGreater(res_dom.ci_low, 0.0)
        self.assertLess(res_dom.p_value, 0.01)

        # 4. 2D Macro AUPRC (B4b multi-label style, 4 objectives)
        y_multi = (rng.random((n, 4)) < 0.25).astype(np.int64)
        base_m = 0.4 * y_multi.astype(np.float64) + rng.normal(0.0, 1.0, size=(n, 4))
        dom_m = 1.8 * y_multi.astype(np.float64) + rng.normal(0.0, 0.8, size=(n, 4))
        res_ap = paired_series_metric_permutation(
            y_multi,
            base_m,
            dom_m,
            series_ids,
            fast_macro_auprc,
            num_permutations=400,
            num_resamples=200,
            seed=3,
        )
        self.assertAlmostEqual(res_ap.mean_baseline, fast_macro_auprc(y_multi, base_m), places=12)
        self.assertAlmostEqual(res_ap.mean_candidate, fast_macro_auprc(y_multi, dom_m), places=12)
        self.assertGreater(res_ap.delta, 0.15)
        self.assertGreater(res_ap.ci_low, 0.0)
        self.assertLess(res_ap.p_value, 0.01)

    def test_d7_wave4_rank_cap_float64_parity_weights_multidraw_ranknorm_and_hygiene(self) -> None:
        """Verify Wave 4 D7/metrics audit fixes: cap, float64, weights, multi-draw, rank-norm."""
        v4_script = _load_v4_script_module()

        # 1. binary_prob_metrics unclipped float64 AUROC/AUPRC parity with raw_predictions.npz
        y_ext = np.array([0, 0, 1, 1, 0, 1, 0, 1] * 6, dtype=np.int64)
        # Scores strictly outside [1e-6, 1 - 1e-6] where clipping would collapse ordering!
        p_ext = np.array(
            [1e-9, 2e-9, 5e-9, 8e-9, 1.0 - 9e-9, 1.0 - 5e-9, 1.0 - 8e-9, 1.0 - 1e-9] * 6,
            dtype=np.float64,
        )
        m_ext = binary_prob_metrics(y_ext, p_ext)
        self.assertAlmostEqual(m_ext["auroc"], fast_binary_auroc(y_ext, p_ext), places=12)
        self.assertAlmostEqual(m_ext["auprc"], fast_binary_auprc(y_ext, p_ext), places=12)

        # 2. holm_bonferroni finite/[0,1] validation and fast_binary_* non-finite guards
        with self.assertRaises(ValueError):
            holm_bonferroni([0.01, float("nan")])
        with self.assertRaises(ValueError):
            holm_bonferroni([0.01, -0.1])
        with self.assertRaises(ValueError):
            holm_bonferroni([0.01, 1.2])
        self.assertTrue(np.isnan(fast_binary_auroc(y_ext, np.where(y_ext > 0, np.nan, 0.2))))
        self.assertTrue(np.isnan(fast_binary_auprc(y_ext, np.where(y_ext > 0, np.inf, 0.2))))

        # 3. aggregate_per_series rejects non-finite values loudly
        with self.assertRaises(ValueError):
            v4_script.aggregate_per_series([0.1, float("nan")], ["s1", "s1"])

        # 4. Marginal rank-normalization preserves AUROC/AUPRC & eliminates calibration offset
        rng = np.random.default_rng(55)
        n_s = 20
        per_s = 10
        n = n_s * per_s
        sids = [f"ser_{s:02d}" for s in range(n_s) for _ in range(per_s)]
        y_bin = rng.integers(0, 2, size=n, dtype=np.int64)
        p_a = 1.0 / (1.0 + np.exp(-(0.8 * y_bin + rng.normal(0.0, 1.0, size=n))))
        # Strictly monotone affine/logit distortion of identical ranking -> delta=0, p=1.0
        p_a_distorted = 1.0 / (1.0 + np.exp(-(5.0 * np.log(p_a / (1.0 - p_a)) + 4.0)))
        res_mono = paired_series_metric_permutation(
            y_bin,
            p_a,
            p_a_distorted,
            sids,
            fast_binary_auroc,
            num_permutations=200,
            num_resamples=100,
            seed=0,
        )
        self.assertAlmostEqual(res_mono.mean_baseline, fast_binary_auroc(y_bin, p_a), places=12)
        self.assertAlmostEqual(res_mono.delta, 0.0, places=12)
        self.assertEqual(res_mono.p_value, 1.0)

        # 5. Multi-draw (D, N) and (D, N, C) predictions in paired_series_metric_permutation & D7
        d_draws = 3
        base_3d = np.stack(
            [0.3 * y_bin + rng.normal(0.0, 1.0, size=n) for _ in range(d_draws)], axis=0
        )
        cand_3d = np.stack(
            [1.8 * y_bin + rng.normal(0.0, 0.7, size=n) for _ in range(d_draws)], axis=0
        )
        res_md = paired_series_metric_permutation(
            y_bin,
            base_3d,
            cand_3d,
            sids,
            fast_binary_auroc,
            num_permutations=300,
            num_resamples=100,
            seed=1,
        )
        exp_b = float(np.mean([fast_binary_auroc(y_bin, base_3d[d]) for d in range(d_draws)]))
        exp_c = float(np.mean([fast_binary_auroc(y_bin, cand_3d[d]) for d in range(d_draws)]))
        self.assertAlmostEqual(res_md.mean_baseline, exp_b, places=12)
        self.assertAlmostEqual(res_md.mean_candidate, exp_c, places=12)
        self.assertLess(res_md.p_value, 0.01)

        # 6. run_compare_d7: no 2000 cap, B4a AUROC, float64 precision, symmetric base_att_vs_cand,
        # and strict series-weight parity guards.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_arr = np.array([f"ser_{s:02d}" for s in range(n_s)], dtype=np.str_)
            w_arr = np.full(n_s, float(per_s), dtype=np.float64)
            v4_script.save_series_scores(
                root / "base" / "series_scores.npz",
                {
                    "b4b_100_obj_brier": (s_arr, np.full(n_s, 0.22), w_arr),
                    "b4b_100_att_obj_brier": (s_arr, np.full(n_s, 0.18), w_arr),
                },
            )
            v4_script.save_series_scores(
                root / "cand" / "series_scores.npz",
                {
                    "b4b_100_obj_brier": (s_arr, np.full(n_s, 0.20), w_arr),
                },
            )
            y_multi = (rng.random((n, 4)) < 0.3).astype(np.int64)
            bm = 0.4 * y_multi + rng.normal(0.0, 1.0, size=(n, 4))
            cm = 1.2 * y_multi + rng.normal(0.0, 0.8, size=(n, 4))
            v4_script.save_raw_predictions(
                root / "base" / "raw_predictions.npz",
                {
                    "b4a_100": (y_ext, p_ext, [f"s{i // 4}" for i in range(y_ext.size)]),
                    "b4a_10": (y_bin, base_3d, sids),
                    "b4b_100_obj": (y_multi, bm, sids),
                    "b4b_100_att_obj": (y_multi, bm + 0.3 * y_multi, sids),
                },
            )
            v4_script.save_raw_predictions(
                root / "cand" / "raw_predictions.npz",
                {
                    "b4a_100": (y_ext, p_ext, [f"s{i // 4}" for i in range(y_ext.size)]),
                    "b4a_10": (y_bin, cand_3d, sids),
                    "b4b_100_obj": (y_multi, cm, sids),
                },
            )
            # Verify rank_num_permutations defaults to full num_permutations (e.g. 2500 > 2000)
            d7 = v4_script.run_compare_d7(
                root / "base",
                [root / "cand"],
                num_permutations=2500,
                rank_num_permutations=None,
                bootstrap_resamples=50,
                seed=0,
            )
            self.assertEqual(d7["rank_num_permutations"], 2500)
            by_m = {str(r["metric"]): r for r in d7["comparisons"]}
            self.assertIn("b4a_100_auroc", by_m)
            self.assertIn("b4a_10_auroc", by_m)
            self.assertIn("b4b_100_base_att_vs_cand_obj_brier", by_m)
            self.assertIn("b4b_100_base_att_vs_cand_macro_auprc", by_m)
            # Exact float64 parity to 1e-12 even on extreme probabilities!
            self.assertAlmostEqual(
                float(by_m["b4a_100_auroc"]["mean_baseline"]), m_ext["auroc"], places=12
            )

            # Weight presence mismatch (weighted vs unweighted legacy) raises ValueError
            v4_script.save_series_scores(
                root / "legacy_unw" / "series_scores.npz",
                {"b4b_100_obj_brier": (s_arr, np.full(n_s, 0.20))},
            )
            with self.assertRaises(ValueError):
                v4_script.run_compare_d7(
                    root / "base",
                    [root / "legacy_unw"],
                    num_permutations=50,
                    bootstrap_resamples=20,
                )

            # Different per-series weights raises ValueError
            bad_w = w_arr.copy()
            bad_w[0] += 5.0
            v4_script.save_series_scores(
                root / "bad_w" / "series_scores.npz",
                {"b4b_100_obj_brier": (s_arr, np.full(n_s, 0.20), bad_w)},
            )
            with self.assertRaises(ValueError):
                v4_script.run_compare_d7(
                    root / "base", [root / "bad_w"], num_permutations=50, bootstrap_resamples=20
                )


if __name__ == "__main__":
    unittest.main()
