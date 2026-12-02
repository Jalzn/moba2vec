"""Wave 2 CPU unit tests: Rich Tabular v2, FlatSTMAE v2, Fair E2E/Fine-Tuning, DINO & D7."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from moba2vec.archetypes import ARCHETYPE_TO_ID, B4B_OBJECTIVE_NAMES, ArchetypeWindow
from moba2vec.baselines_neural import FlatSTMAE, FlatSTMAEConfig, permute_team_slots_batch
from moba2vec.baselines_tabular import (
    b4b_objective_t_swap_indices,
    extract_window_tabular_features_rich,
    fit_eval_lgbm_b4b_vaep,
    fit_eval_lgbm_binary,
    fit_pca_retrieval_embeddings,
    tabular_rich_feature_dim,
)
from moba2vec.dataset import ShardedMatchStore, SSLSegmentDataset, WindowArrays
from moba2vec.determinism import seed_everything
from moba2vec.etl import MatchETLResult, ShardedDatasetWriter
from moba2vec.metrics import binary_prob_metrics, fast_binary_auroc, fast_macro_auprc
from moba2vec.model_v4 import MOBA2VecV4, MOBA2VecV4Config, SupervisedE2EModelV4
from moba2vec.probes import fit_eval_b4b_vaep_probe, fit_eval_binary_linear_probe
from moba2vec.readouts import (
    evaluate_b4b_multiscale_linear,
    train_eval_b4b_attentive_probe,
    train_eval_b4b_resmlp_probe,
)
from moba2vec.schema import (
    EDGE_CL_CHANNELS,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    GLOBAL_DIM_V2,
    GLOBAL_INDEX,
    GLOBAL_INDEX_V2,
    HERO_DIM,
    HERO_DIM_V2,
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
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    apply_event_tag_mask_window,
    apply_t_swap_window,
    get_schema_dims,
)
from moba2vec.ssl_v4 import (
    V4WindowFeatures,
    _SupervisedWindowDataset,
    build_v4_b1_sym_absdiff,
    build_v4_finetune_param_groups,
    evaluate_dino_prototypes,
    fit_transform_v4_b1_unwhitened_pca,
    freeze_v4_l0_except_entity_pma,
    load_v4_backbone_from_ssl_checkpoint,
    set_frozen_l0_eval_mode,
    train_eval_supervised_e2e_v4,
)
from moba2vec.train import Stage1TrainConfig, save_checkpoint_safetensors, train_flat_stmae


def _load_v4_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_v4_experiment.py"
    spec = importlib.util.spec_from_file_location("run_v4_experiment_wave2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_window_v2(t_len: int = 16, seed: int = 17) -> WindowArrays:
    rng = np.random.default_rng(seed)
    hero = rng.normal(0.0, 0.35, size=(t_len, NUM_HEROES, HERO_DIM_V2)).astype(np.float32)
    hero[:, :, HERO_INDEX["pos_x"]] = rng.uniform(-0.8, 0.8, size=(t_len, NUM_HEROES))
    hero[:, :, HERO_INDEX["pos_y"]] = rng.uniform(-0.8, 0.8, size=(t_len, NUM_HEROES))
    hero[:, :, HERO_INDEX["hp_frac"]] = rng.uniform(0.1, 1.0, size=(t_len, NUM_HEROES))
    hero[:, :, HERO_INDEX["is_alive"]] = 1.0

    map_x = np.zeros((t_len, MAX_MAP_TOKENS_V2, MAP_DIM_V2), dtype=np.float32)
    map_mask = np.zeros((t_len, MAX_MAP_TOKENS_V2), dtype=np.bool_)
    map_mask[:, :6] = True

    # Token 0: Roshan
    map_x[:, 0, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["roshan"]) / 11.0
    map_x[:, 0, MAP_INDEX["pos_x"]] = -0.65
    map_x[:, 0, MAP_INDEX["pos_y"]] = 0.65
    map_x[:, 0, MAP_INDEX["hp_or_density"]] = 0.90
    map_x[:, 0, MAP_INDEX["is_roshan"]] = 1.0

    # Token 1: Radiant tower
    map_x[:, 1, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["tower"]) / 11.0
    map_x[:, 1, MAP_INDEX["side"]] = -1.0
    map_x[:, 1, MAP_INDEX["pos_x"]] = -0.35
    map_x[:, 1, MAP_INDEX["pos_y"]] = -0.30
    map_x[:, 1, MAP_INDEX["hp_or_density"]] = 0.80
    map_x[:, 1, MAP_INDEX["is_building"]] = 1.0

    # Token 2: Dire tower
    map_x[:, 2, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["tower"]) / 11.0
    map_x[:, 2, MAP_INDEX["side"]] = 1.0
    map_x[:, 2, MAP_INDEX["pos_x"]] = 0.35
    map_x[:, 2, MAP_INDEX["pos_y"]] = 0.40
    map_x[:, 2, MAP_INDEX["hp_or_density"]] = 0.70
    map_x[:, 2, MAP_INDEX["is_building"]] = 1.0

    # Token 3: Observer ward
    map_x[:, 3, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["obs_ward"]) / 11.0
    map_x[:, 3, MAP_INDEX["side"]] = -1.0
    map_x[:, 3, MAP_INDEX["pos_x"]] = 0.10
    map_x[:, 3, MAP_INDEX["pos_y"]] = -0.20
    map_x[:, 3, MAP_INDEX["hp_or_density"]] = 0.60
    map_x[:, 3, MAP_INDEX["is_ward"]] = 1.0

    # Token 4: Lane wave top
    map_x[:, 4, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["wave_top"]) / 11.0
    map_x[:, 4, MAP_INDEX["pos_x"]] = -0.45
    map_x[:, 4, MAP_INDEX["pos_y"]] = 0.55
    map_x[:, 4, MAP_INDEX["is_wave"]] = 1.0
    map_x[:, 4, MAP_INDEX["wave_balance_signed"]] = 0.35

    # Token 5: Lane wave mid
    map_x[:, 5, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["wave_mid"]) / 11.0
    map_x[:, 5, MAP_INDEX["pos_x"]] = 0.05
    map_x[:, 5, MAP_INDEX["pos_y"]] = 0.05
    map_x[:, 5, MAP_INDEX["is_wave"]] = 1.0
    map_x[:, 5, MAP_INDEX["wave_balance_signed"]] = -0.20

    edges = rng.uniform(0.0, 0.5, size=(t_len, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(
        np.float32
    )
    glob = rng.normal(0.0, 0.35, size=(t_len, GLOBAL_DIM_V2)).astype(np.float32)
    glob[:, GLOBAL_INDEX["roshan_alive"]] = 1.0
    glob[:, GLOBAL_INDEX["roshan_hp_frac"]] = 0.90
    glob[:, GLOBAL_INDEX_V2["dir_towers_alive_norm"]] = 11.0 / 11.0
    return WindowArrays(hero_x=hero, map_x=map_x, map_mask=map_mask, edges_cl=edges, global_x=glob)


def _write_tiny_v2_store(root: Path, match_ids: list[int], num_frames: int = 120) -> Path:
    rng = np.random.default_rng(7)
    shard_dir = root / "shards_v2"
    writer = ShardedDatasetWriter(
        shard_dir, shard_size=8, overwrite=True, schema_version=SCHEMA_VERSION_V2
    )
    for mid in match_ids:
        win = _make_synthetic_window_v2(t_len=num_frames, seed=mid)
        res = MatchETLResult(
            match_id=mid,
            quarantined=False,
            quarantine_reason="",
            num_frames=num_frames,
            duration_s=max(1, num_frames - PREHORN_SECONDS),
            alignment=None,
            hero_x=win.hero_x.astype(np.float16),
            map_x=win.map_x.astype(np.float16),
            map_mask=win.map_mask.astype(np.uint8),
            edges_cl=win.edges_cl.astype(np.float16),
            global_x=win.global_x.astype(np.float16),
            hero_ids=tuple(int(x) for x in rng.integers(1, 120, size=10).tolist()),
            creepdeath_missing_frac=0.0,
            schema_version=SCHEMA_VERSION_V2,
        )
        writer.add(res)
    writer.finalize()
    return shard_dir


class TestRichTabularAndPCA(unittest.TestCase):
    def test_rich_tabular_shapes_sensitivity_and_event_tag_mask_zero_leak(self) -> None:
        self.assertEqual(tabular_rich_feature_dim(SCHEMA_VERSION_V1), 728)
        self.assertEqual(tabular_rich_feature_dim(SCHEMA_VERSION_V2), 896)

        # Schema v1 shape + finiteness
        rng = np.random.default_rng(3)
        win_v1 = WindowArrays(
            hero_x=rng.normal(0.0, 0.5, size=(12, NUM_HEROES, HERO_DIM)).astype(np.float32),
            map_x=np.zeros((12, MAX_MAP_TOKENS, MAP_TOKEN_DIM), dtype=np.float32),
            map_mask=np.ones((12, MAX_MAP_TOKENS), dtype=np.bool_),
            edges_cl=rng.uniform(0.0, 0.2, size=(12, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(
                np.float32
            ),
            global_x=rng.normal(0.0, 0.5, size=(12, GLOBAL_DIM)).astype(np.float32),
        )
        f_v1 = extract_window_tabular_features_rich(win_v1)
        self.assertEqual(f_v1.shape, (728,))
        self.assertTrue(bool(np.all(np.isfinite(f_v1))))

        # Schema v2 shape + sensitivity to map_x (building/Roshan/waves) and edges_cl
        win_a = _make_synthetic_window_v2(t_len=16, seed=17)
        f_a = extract_window_tabular_features_rich(win_a)
        self.assertEqual(f_a.shape, (896,))
        self.assertTrue(bool(np.all(np.isfinite(f_a))))

        # Perturb building HP, Roshan HP, wave balance, and edges_cl -> rich vector must change
        for kind in ("bldg", "rosh", "wave", "edges"):
            m_p = win_a.map_x.copy()
            e_p = win_a.edges_cl.copy()
            if kind == "bldg":
                m_p[-1, 1, MAP_INDEX["hp_or_density"]] = 0.15
            elif kind == "rosh":
                m_p[-1, 0, MAP_INDEX["hp_or_density"]] = 0.20
            elif kind == "wave":
                m_p[-1, 4, MAP_INDEX["wave_balance_signed"]] = -0.85
            else:
                e_p[-1, 0, 5, 0] += 5.0
            win_p = WindowArrays(
                hero_x=win_a.hero_x,
                map_x=m_p,
                map_mask=win_a.map_mask,
                edges_cl=e_p,
                global_x=win_a.global_x,
            )
            diff = float(np.max(np.abs(extract_window_tabular_features_rich(win_p) - f_a)))
            self.assertGreater(diff, 1e-4, f"Expected non-zero sensitivity to {kind}")

        # Construct perturbed window B where Roshan dies, Tower dies, and Smoke activates
        hero_b = win_a.hero_x.copy()
        map_b = win_a.map_x.copy()
        mask_b = win_a.map_mask.copy()
        edges_b = win_a.edges_cl.copy()
        glob_b = win_a.global_x.copy()

        mask_b[8:, 0] = False
        map_b[8:, 0, :] = 0.0
        glob_b[8:, GLOBAL_INDEX["roshan_alive"]] = 0.0
        glob_b[8:, GLOBAL_INDEX["roshan_hp_frac"]] = 0.0
        hero_b[5:8, 0, HERO_INDEX_V2["cl_roshan_dmg_1s"]] = 4.0
        hero_b[8:, 0, HERO_INDEX["has_aegis"]] = 1.0

        mask_b[10:, 2] = False
        map_b[10:, 2, :] = 0.0
        hero_b[6:10, 1, HERO_INDEX["cl_dmg_dealt_buildings"]] = 3.0
        hero_b[6:, 1, HERO_INDEX["asinh_tower_dmg_cum"]] += 2.0
        glob_b[10:, GLOBAL_INDEX_V2["dir_towers_alive_norm"]] = 10.0 / 11.0

        hero_b[4:12, :5, HERO_INDEX["buff_smoke"]] = 1.0
        hero_b[4, 2, HERO_INDEX["cl_item_uses_1s"]] += 2.0
        glob_b[4:12, GLOBAL_INDEX["smoke_radiant_recent"]] = 1.0
        smoke_edge_ch = EDGE_CL_CHANNELS.index("heal_or_buff_i_to_j")
        edges_b[4:12, 2, :5, smoke_edge_ch] = 3.5

        ma = apply_event_tag_mask_window(
            win_a.hero_x, win_a.map_x, win_a.map_mask, win_a.edges_cl, win_a.global_x
        )
        mb = apply_event_tag_mask_window(hero_b, map_b, mask_b, edges_b, glob_b)
        fa_masked = extract_window_tabular_features_rich(WindowArrays(*ma))
        fb_masked = extract_window_tabular_features_rich(WindowArrays(*mb))
        self.assertEqual(
            float(np.max(np.abs(fa_masked - fb_masked))),
            0.0,
            "Rich tabular features leaked masked Roshan/building/smoke signals",
        )

    def test_pca_symmetrization_and_lgbm_rich_t_swap(self) -> None:
        rng = np.random.default_rng(19)
        x_tr = rng.normal(0.0, 1.0, size=(40, 24)).astype(np.float32)
        x_tr_sw = rng.normal(0.0, 1.0, size=(40, 24)).astype(np.float32)
        x_ev = rng.normal(0.0, 1.0, size=(12, 24)).astype(np.float32)
        x_ev_sw = rng.normal(0.0, 1.0, size=(12, 24)).astype(np.float32)

        # Symmetrized PCA must be exactly invariant to swapping (x_ev, x_ev_sw)
        z1 = fit_pca_retrieval_embeddings(
            x_tr,
            x_ev,
            n_components=8,
            seed=0,
            x_train_swap=x_tr_sw,
            x_eval_swap=x_ev_sw,
            symmetrize_t_swap=True,
        )
        z2 = fit_pca_retrieval_embeddings(
            x_tr,
            x_ev_sw,
            n_components=8,
            seed=0,
            x_train_swap=x_tr_sw,
            x_eval_swap=x_ev,
            symmetrize_t_swap=True,
        )
        self.assertLess(float(np.max(np.abs(z1 - z2))), 1e-5)

        # LightGBM-Rich + T_swap augmentation for binary & B4b
        y_tr = (x_tr[:, 0] > 0.0).astype(np.int64)
        y_va = (x_ev[:, 0] > 0.0).astype(np.int64)
        s_tr = [f"s{i // 4}" for i in range(40)]
        s_ev = [f"e{i // 3}" for i in range(12)]
        res_bin = fit_eval_lgbm_binary(
            x_tr,
            y_tr,
            s_tr,
            x_ev,
            y_va,
            x_ev,
            y_va,
            s_ev,
            n_estimators=10,
            bootstrap_resamples=10,
            rich_features=True,
            augment_t_swap=True,
            x_train_swap=x_tr_sw,
            leaves_grid=(15, 31),
            reg_lambda_grid=(1.0, 5.0),
        )
        self.assertTrue(bool(res_bin["rich_features"]))
        self.assertTrue(bool(res_bin["augment_t_swap"]))
        self.assertEqual(res_bin["n_train"], 80)  # doubled via T_swap

        y_obj_tr = rng.integers(0, 2, size=(40, 8), dtype=np.int64)
        y_obj_va = rng.integers(0, 2, size=(12, 8), dtype=np.int64)
        y_nw_tr = rng.normal(0.0, 1.0, size=40).astype(np.float32)
        y_nw_va = rng.normal(0.0, 1.0, size=12).astype(np.float32)
        res_b4b = fit_eval_lgbm_b4b_vaep(
            x_tr,
            y_obj_tr,
            y_nw_tr,
            s_tr,
            x_ev,
            y_obj_va,
            y_nw_va,
            x_ev,
            y_obj_va,
            y_nw_va,
            s_ev,
            n_estimators=10,
            bootstrap_resamples=10,
            rich_features=True,
            augment_t_swap=True,
            x_train_swap=x_tr_sw,
            leaves_grid=(15,),
            reg_lambda_grid=(1.0,),
        )
        self.assertTrue(bool(res_b4b["rich_features"]))
        self.assertTrue(bool(res_b4b["augment_t_swap"]))
        self.assertEqual(res_b4b["n_train"], 80)

    def test_pca_rich_preserves_absdiff_and_lgbm_single_class_hardening(self) -> None:
        """PCA-Rich preserves |diff| on antisymmetric channels; LGBM handles single-class safely."""
        rng = np.random.default_rng(33)
        # Purely antisymmetric features: x_swap == -x -> 0.5*(x + x_swap) == 0 identically!
        x_tr = rng.normal(0.0, 2.0, size=(32, 8)).astype(np.float32)
        x_tr_sw = -x_tr
        x_ev = np.array(
            [
                [0.2, 0.1, 0.3, 0.2, 0.1, 0.4, 0.2, 0.1],
                [5.0, 0.1, 0.3, 0.2, 0.1, 0.4, 0.2, 0.1],
                [0.2, 4.5, 0.3, 0.2, 0.1, 0.4, 0.2, 0.1],
            ],
            dtype=np.float32,
        )
        x_ev_sw = -x_ev
        z_a = fit_pca_retrieval_embeddings(
            x_tr,
            x_ev,
            n_components=4,
            seed=0,
            x_train_swap=x_tr_sw,
            x_eval_swap=x_ev_sw,
            symmetrize_t_swap=True,
        )
        z_b = fit_pca_retrieval_embeddings(
            x_tr,
            x_ev_sw,
            n_components=4,
            seed=0,
            x_train_swap=x_tr_sw,
            x_eval_swap=x_ev,
            symmetrize_t_swap=True,
        )
        # Exact Z_2 invariance AND non-trivial separation from |diff| features!
        self.assertLess(float(np.max(np.abs(z_a - z_b))), 1e-5)
        self.assertGreater(float(np.linalg.norm(z_a[0] - z_a[1])), 0.1)
        self.assertGreater(float(np.linalg.norm(z_a[0] - z_a[2])), 0.1)

        # Single-class tune in fit_eval_lgbm_binary sets single_class_tune=True and caps trees
        x_b = rng.normal(0.0, 1.0, size=(30, 6)).astype(np.float32)
        y_b = np.array([0, 1] * 15, dtype=np.int64)
        s_b = [f"s{i // 3}" for i in range(30)]
        y_va_single = np.zeros(10, dtype=np.int64)
        res_sc_tune = fit_eval_lgbm_binary(
            x_b,
            y_b,
            s_b,
            x_b[:10],
            y_va_single,
            x_b[:12],
            y_b[:12],
            s_b[:12],
            n_estimators=400,
            bootstrap_resamples=10,
            regularized=True,
            leaves_grid=(15,),
            reg_lambda_grid=(1.0,),
        )
        self.assertTrue(bool(res_sc_tune.get("single_class_tune")))

        # Single-class train column in fit_eval_lgbm_b4b_vaep scores ALL 8 objectives consistently
        y_obj_tr = rng.integers(0, 2, size=(30, 8), dtype=np.int64)
        y_obj_tr[:, 4] = 0  # single-class train column (e.g. radiant_roshan at 10% labels)
        y_obj_ev = rng.integers(0, 2, size=(12, 8), dtype=np.int64)
        y_obj_ev[0, 4] = 0
        y_obj_ev[1, 4] = 1
        y_nw_tr = rng.normal(0.0, 1.0, size=30).astype(np.float32)
        y_nw_ev = rng.normal(0.0, 1.0, size=12).astype(np.float32)
        preds_b4b: dict[str, np.ndarray] = {}
        res_b4b_sc = fit_eval_lgbm_b4b_vaep(
            x_b,
            y_obj_tr,
            y_nw_tr,
            s_b,
            x_b[:10],
            y_obj_ev[:10],
            y_nw_ev[:10],
            x_b[:12],
            y_obj_ev,
            y_nw_ev,
            s_b[:12],
            n_estimators=10,
            bootstrap_resamples=10,
            regularized=True,
            leaves_grid=(15,),
            reg_lambda_grid=(1.0,),
            out_preds=preds_b4b,
        )
        per_obj = res_b4b_sc["per_objective"]
        assert isinstance(per_obj, dict)
        rosh_res = per_obj[B4B_OBJECTIVE_NAMES[4]]
        assert isinstance(rosh_res, dict)
        self.assertTrue(bool(rosh_res["skipped_single_class"]))
        # Constant prediction scored with binary_prob_metrics -> matches fast_macro_auprc on all 8!
        exp_const_ap = binary_prob_metrics(y_obj_ev[:, 4], np.zeros(12, dtype=np.float64))["auprc"]
        self.assertAlmostEqual(float(rosh_res["auprc"]), exp_const_ap, places=12)
        self.assertAlmostEqual(
            float(res_b4b_sc["macro_objective_auprc"]),
            fast_macro_auprc(y_obj_ev, preds_b4b["eval_obj_probs"]),
            places=12,
        )


class TestFlatSTMAEv2AndSlotPermutation(unittest.TestCase):
    def test_flat_stmae_v2_forward_loss_and_slot_permutation_conjugation(self) -> None:
        seed_everything(5, deterministic_algorithms=False)
        cfg_v2 = FlatSTMAEConfig.tiny(
            schema_version=SCHEMA_VERSION_V2, include_edges_cl=True, permute_slots_train=True
        )
        self.assertEqual(cfg_v2.schema_version, SCHEMA_VERSION_V2)
        self.assertEqual(
            cfg_v2.input_dim,
            NUM_HEROES * HERO_DIM_V2
            + GLOBAL_DIM_V2
            + MAP_DIM_V2
            + NUM_HEROES * NUM_HEROES * EDGE_CL_DIM,
        )

        # Verify permute_team_slots_batch preserves team partition & conjugates edges_cl identically
        bsz, win_s = 3, 6
        h_id = torch.arange(NUM_HEROES, dtype=torch.float32).view(1, 1, NUM_HEROES, 1)
        hero_x = h_id.expand(bsz, win_s, NUM_HEROES, HERO_DIM_V2).clone()
        # Encode edges_cl[b, t, i, j, 0] = 100 * i + j so conjugation is uniquely verifiable
        src_i = torch.arange(NUM_HEROES, dtype=torch.float32).view(1, 1, NUM_HEROES, 1, 1)
        dst_j = torch.arange(NUM_HEROES, dtype=torch.float32).view(1, 1, 1, NUM_HEROES, 1)
        edges_cl = (100.0 * src_i + dst_j).expand(bsz, win_s, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)

        gen = torch.Generator().manual_seed(123)
        h_p, e_p = permute_team_slots_batch(hero_x, edges_cl, generator=gen)
        self.assertEqual(h_p.shape, hero_x.shape)
        self.assertEqual(e_p.shape, edges_cl.shape)
        for b in range(bsz):
            perm = h_p[b, 0, :, 0].long().tolist()
            self.assertEqual(sorted(perm[:5]), [0, 1, 2, 3, 4])
            self.assertEqual(sorted(perm[5:]), [5, 6, 7, 8, 9])
            for i in range(NUM_HEROES):
                for j in range(NUM_HEROES):
                    expected = 100.0 * perm[i] + perm[j]
                    self.assertEqual(float(e_p[b, 0, i, j, 0].item()), expected)

        # Forward + backward finite gradients with permute_slots_train=True
        model = FlatSTMAE(cfg_v2)
        model.train()
        h_dim, m_dim, g_dim, k_max = get_schema_dims(SCHEMA_VERSION_V2)
        hx = torch.randn(2, 8, NUM_HEROES, h_dim)
        mx = torch.randn(2, 8, k_max, m_dim)
        mk = torch.ones(2, 8, k_max, dtype=torch.bool)
        ex = torch.randn(2, 8, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)
        gx = torch.randn(2, 8, g_dim)
        loss, emb = model(hx, mx, mk, ex, gx, causal_prob=0.0)
        self.assertEqual(emb.shape, (2, cfg_v2.d_model))
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()
        grad_norms = [
            float(p.grad.norm().item())
            for p in model.parameters()
            if p.requires_grad and p.grad is not None
        ]
        self.assertGreater(len(grad_norms), 0)
        self.assertTrue(all(np.isfinite(g) for g in grad_norms))

        # 1-epoch train_flat_stmae smoke on tiny Schema v2 store with permute_slots_train=True
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = _write_tiny_v2_store(Path(tmp), [301, 302, 303], num_frames=90)
            store = ShardedMatchStore(shard_dir)
            st_cfg = Stage1TrainConfig(
                epochs=1,
                batch_matches=2,
                segments_per_match=2,
                window_s=10,
                permute_slots_train=True,
                use_amp_bf16=False,
                seed=0,
            )
            hist = train_flat_stmae(
                model, store, [301, 302], [303], st_cfg, device=torch.device("cpu")
            )
            self.assertEqual(len(hist), 1)
            self.assertTrue(np.isfinite(hist[0]["train_mse_loss"]))
            self.assertIn("val_rankme", hist[0])
            self.assertIn("val_alignment", hist[0])
            self.assertIn("val_uniformity", hist[0])

            # Deterministic SSLSegmentDataset for identical seed + epoch
            ds_a = SSLSegmentDataset(store, [301, 302], window_s=10, segments_per_match=2, seed=42)
            ds_b = SSLSegmentDataset(store, [301, 302], window_s=10, segments_per_match=2, seed=42)
            ds_a.set_epoch(3)
            ds_b.set_epoch(3)
            np.testing.assert_array_equal(
                ds_a[0]["view1"]["hero_x"].numpy(), ds_b[0]["view1"]["hero_x"].numpy()
            )

            # _extract_flat_stmae_sym_diff produces exact Z_2 [z_sym, z_diff] and SSL diagnostics
            v4_script = _load_v4_script_module()
            model.eval()
            z_sd = v4_script._extract_flat_stmae_sym_diff(
                model,
                store,
                [(301, 60), (302, 60)],
                batch_size=2,
                device=torch.device("cpu"),
                causal=True,
                use_amp_bf16=False,
            )
            self.assertEqual(z_sd.shape, (2, 2 * cfg_v2.d_model))
            rk, al, un = v4_script._eval_flat_stmae_ssl_diagnostics(
                model,
                store,
                [301, 302, 303],
                device=torch.device("cpu"),
                seed=0,
                use_amp_bf16=False,
            )
            self.assertTrue(np.isfinite(rk) and np.isfinite(al) and np.isfinite(un))


class TestSupervisedTSwapFineTuningAndDINO(unittest.TestCase):
    def test_supervised_dataset_t_swap_targets_binary_and_b4b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = _write_tiny_v2_store(Path(tmp), [401], num_frames=100)
            store = ShardedMatchStore(shard_dir)

            # 1. Binary side task (B4a/B4c): y -> 1 - y
            ds_orig_bin = _SupervisedWindowDataset(
                store,
                [(401, 60)],
                np.array([[1.0]], dtype=np.float32),
                None,
                window_s=10,
                augment_t_swap=False,
            )
            ds_swap_bin = _SupervisedWindowDataset(
                store,
                [(401, 60)],
                np.array([[1.0]], dtype=np.float32),
                None,
                window_s=10,
                augment_t_swap=True,
                force_t_swap=True,
            )
            o_bin = ds_orig_bin[0]
            s_bin = ds_swap_bin[0]
            self.assertEqual(float(o_bin["y_bin"].item()), 1.0)
            self.assertEqual(float(s_bin["y_bin"].item()), 0.0)
            exp_h, exp_m, exp_e, exp_g = apply_t_swap_window(
                o_bin["hero_x"].numpy(),
                o_bin["map_x"].numpy(),
                o_bin["edges_cl"].numpy(),
                o_bin["global_x"].numpy(),
            )
            np.testing.assert_allclose(s_bin["hero_x"].numpy(), exp_h, atol=1e-6)
            np.testing.assert_allclose(s_bin["map_x"].numpy(), exp_m, atol=1e-6)
            np.testing.assert_allclose(s_bin["edges_cl"].numpy(), exp_e, atol=1e-6)
            np.testing.assert_allclose(s_bin["global_x"].numpy(), exp_g, atol=1e-6)

            # 2. Multi-target B4b: exact Radiant<->Dire objective swap + negated delta_nw
            name_to_idx = {n: i for i, n in enumerate(B4B_OBJECTIVE_NAMES)}
            y_obj = np.zeros((1, len(B4B_OBJECTIVE_NAMES)), dtype=np.float32)
            y_obj[0, name_to_idx["radiant_tower_gain"]] = 1.0
            y_obj[0, name_to_idx["dire_rax_gain"]] = 1.0
            y_obj[0, name_to_idx["radiant_roshan"]] = 1.0
            y_obj[0, name_to_idx["dire_multikill"]] = 1.0
            y_nw = np.array([2.75], dtype=np.float32)

            ds_swap_b4b = _SupervisedWindowDataset(
                store,
                [(401, 60)],
                y_obj,
                y_nw,
                window_s=10,
                augment_t_swap=True,
                force_t_swap=True,
            )
            s_b4b = ds_swap_b4b[0]
            yb_sw = s_b4b["y_bin"].numpy()
            self.assertEqual(float(yb_sw[name_to_idx["dire_tower_gain"]]), 1.0)
            self.assertEqual(float(yb_sw[name_to_idx["radiant_tower_gain"]]), 0.0)
            self.assertEqual(float(yb_sw[name_to_idx["radiant_rax_gain"]]), 1.0)
            self.assertEqual(float(yb_sw[name_to_idx["dire_rax_gain"]]), 0.0)
            self.assertEqual(float(yb_sw[name_to_idx["dire_roshan"]]), 1.0)
            self.assertEqual(float(yb_sw[name_to_idx["radiant_roshan"]]), 0.0)
            self.assertEqual(float(yb_sw[name_to_idx["radiant_multikill"]]), 1.0)
            self.assertEqual(float(yb_sw[name_to_idx["dire_multikill"]]), 0.0)
            self.assertAlmostEqual(float(s_b4b["y_cont"].item()), -2.75, places=6)

            # Verify b4b_objective_t_swap_indices is an exact involution
            perm = b4b_objective_t_swap_indices()
            self.assertEqual([perm[p] for p in perm], list(range(len(B4B_OBJECTIVE_NAMES))))

    def test_v4_ssl_finetune_strict_load_llrd_and_freeze_l0_except_entity_pma(self) -> None:
        seed_everything(11, deterministic_algorithms=False)
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        ssl_model = MOBA2VecV4(cfg)
        device = torch.device("cpu")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path = tmp_p / "ssl_v4.safetensors"
            save_checkpoint_safetensors(ssl_model, ckpt_path)

            # 1. Strict backbone loading matches SSL weights identically
            ft_net = SupervisedE2EModelV4(cfg, num_binary_targets=1, predict_continuous=False)
            n_loaded = load_v4_backbone_from_ssl_checkpoint(ft_net, ckpt_path, device)
            self.assertGreater(n_loaded, 20)
            for k, v in ssl_model.frame_encoder.state_dict().items():
                torch.testing.assert_close(ft_net.frame_encoder.state_dict()[k], v)
            for k, v in ssl_model.segment_encoder.state_dict().items():
                torch.testing.assert_close(ft_net.segment_encoder.state_dict()[k], v)

            # 2. Missing key must fail loudly
            bad_ckpt = tmp_p / "bad_missing.safetensors"
            bad_sd = {
                k: v.detach().cpu().contiguous()
                for k, v in ssl_model.state_dict().items()
                if k != "frame_encoder.entity_pma.queries"
            }
            save_file(bad_sd, str(bad_ckpt))
            with self.assertRaises(RuntimeError):
                load_v4_backbone_from_ssl_checkpoint(ft_net, bad_ckpt, device)

            # 3. Exact parameter-group LR multipliers (0.1x / 0.33x / 1.0x)
            base_lr = 1e-4
            pgroups = build_v4_finetune_param_groups(
                ft_net,
                base_lr=base_lr,
                weight_decay=0.05,
                l0_lr_mult=0.1,
                l1_lr_mult=0.33,
                head_lr_mult=1.0,
            )
            by_name = {str(g["group_name"]): g for g in pgroups}
            self.assertAlmostEqual(float(by_name["l0_decay"]["lr"]), base_lr * 0.1, places=12)
            self.assertAlmostEqual(float(by_name["l0_no_decay"]["lr"]), base_lr * 0.1, places=12)
            self.assertAlmostEqual(float(by_name["l1_decay"]["lr"]), base_lr * 0.33, places=12)
            self.assertAlmostEqual(float(by_name["l1_no_decay"]["lr"]), base_lr * 0.33, places=12)
            self.assertAlmostEqual(float(by_name["head_decay"]["lr"]), base_lr * 1.0, places=12)
            self.assertAlmostEqual(float(by_name["head_no_decay"]["lr"]), base_lr * 1.0, places=12)

            # 4. freeze_l0_except_entity_pma + set_frozen_l0_eval_mode:
            # entity_pma gets non-zero grad & stays train(); frozen L0 stays eval() with None grad.
            n_frozen, n_train_l0 = freeze_v4_l0_except_entity_pma(ft_net)
            self.assertGreater(n_frozen, 0)
            self.assertGreater(n_train_l0, 0)
            ft_net.set_grad_checkpointing(False)
            ft_net.train()
            set_frozen_l0_eval_mode(ft_net)
            self.assertFalse(ft_net.frame_encoder.blocks.training)
            self.assertFalse(ft_net.frame_encoder.team_ffn.training)
            self.assertTrue(ft_net.frame_encoder.entity_pma.training)
            self.assertTrue(ft_net.segment_encoder.training)

            win = _make_synthetic_window_v2(t_len=8, seed=29)
            logits, _ = ft_net(
                torch.from_numpy(win.hero_x).unsqueeze(0),
                torch.from_numpy(win.map_x).unsqueeze(0),
                torch.from_numpy(win.map_mask).unsqueeze(0),
                torch.from_numpy(win.edges_cl).unsqueeze(0),
                torch.from_numpy(win.global_x).unsqueeze(0),
            )
            logits.sum().backward()

            pma_grads = [
                float(p.grad.abs().max().item())
                for n, p in ft_net.frame_encoder.named_parameters()
                if n.startswith("entity_pma.") and p.grad is not None
            ]
            self.assertGreater(len(pma_grads), 0)
            self.assertGreater(max(pma_grads), 0.0)
            for n, p in ft_net.frame_encoder.named_parameters():
                if not n.startswith("entity_pma."):
                    self.assertFalse(p.requires_grad, f"Expected frozen L0 param: {n}")
                    self.assertIsNone(p.grad, f"Expected None grad for frozen L0 param: {n}")

            # 5. End-to-end fine-tuning smoke with SSL init + freeze_l0_except_entity_pma
            shard_dir = _write_tiny_v2_store(tmp_p, [501, 502, 503], num_frames=100)
            store = ShardedMatchStore(shard_dir)
            preds: dict[str, np.ndarray] = {}
            res = train_eval_supervised_e2e_v4(
                cfg,
                store,
                [(501, 60), (501, 70), (502, 60), (502, 70)],
                np.array([1, 0, 1, 0], dtype=np.int64),
                ["s1", "s1", "s2", "s2"],
                [(502, 75), (502, 80)],
                np.array([1, 0], dtype=np.int64),
                [(503, 60), (503, 70)],
                np.array([1, 0], dtype=np.int64),
                ["s3", "s3"],
                window_s=10,
                epochs=1,
                batch_size=2,
                lr_grid=(1e-4,),
                augment_t_swap=True,
                backbone_dropout=0.1,
                warmup_epochs=1,
                init_checkpoint_path=ckpt_path,
                l0_lr_mult=0.1,
                l1_lr_mult=0.33,
                head_lr_mult=1.0,
                freeze_l0_except_entity_pma=True,
                use_amp_bf16=False,
                device=device,
                bootstrap_resamples=10,
                out_preds=preds,
            )
            self.assertIn("init_checkpoint", res)
            self.assertTrue(bool(res["freeze_l0_except_entity_pma"]))
            self.assertEqual(preds["eval_probs"].shape, (2,))

    def test_unwhitened_b1_z2_invariance_and_dino_prototype_audit(self) -> None:
        seed_everything(23, deterministic_algorithms=False)
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        model = MOBA2VecV4(cfg).eval()
        device = torch.device("cpu")

        # Build 12 windows and their exact T_swap counterparts
        n_w = 12
        wins = [_make_synthetic_window_v2(t_len=10, seed=100 + i) for i in range(n_w)]
        sw_wins = []
        for w in wins:
            hs, ms, es, gs = apply_t_swap_window(w.hero_x, w.map_x, w.edges_cl, w.global_x)
            sw_wins.append(
                WindowArrays(
                    hero_x=hs.astype(np.float32),
                    map_x=ms.astype(np.float32),
                    map_mask=w.map_mask.copy(),
                    edges_cl=es.astype(np.float32),
                    global_x=gs.astype(np.float32),
                )
            )

        def _run_batch(w_list: list[WindowArrays]) -> V4WindowFeatures:
            with torch.no_grad():
                out = model(
                    torch.from_numpy(np.stack([w.hero_x for w in w_list], axis=0)),
                    torch.from_numpy(np.stack([w.map_x for w in w_list], axis=0)),
                    torch.from_numpy(np.stack([w.map_mask for w in w_list], axis=0)),
                    torch.from_numpy(np.stack([w.edges_cl for w in w_list], axis=0)),
                    torch.from_numpy(np.stack([w.global_x for w in w_list], axis=0)),
                    causal=False,
                )
            d_s = cfg.d_seg_sym
            d_f = cfg.d_frame
            z_s = out["z_sym"].numpy()
            z_d = out["z_diff"].numpy()
            z_f = out["z_full"].numpy()
            zero_s = np.zeros((len(w_list), d_s), dtype=np.float32)
            zero_full = np.zeros((len(w_list), cfg.d_seg), dtype=np.float32)
            zero_f = np.zeros((len(w_list), d_f), dtype=np.float32)
            return V4WindowFeatures(
                z_sym=z_s,
                z_diff=z_d,
                z_full=z_f,
                seq_sym_mean=zero_s,
                seq_sym_max=zero_s,
                seq_sym_delta=zero_s,
                seq_full_mean=zero_full,
                seq_full_max=zero_full,
                seq_full_delta=zero_full,
                f_sym_mean=zero_f,
                f_sym_last=zero_f,
                f_diff_last=zero_f,
                r_own_mean=zero_f,
                r_dir_mean=zero_f,
            )

        f_tr = _run_batch(wins[:8])
        f_ev = _run_batch(wins[8:])
        f_ev_sw = _run_batch(sw_wins[8:])

        # Raw [z_sym, |z_diff|] exact Z_2 invariance (< 1e-5 in fp32)
        sd_orig = build_v4_b1_sym_absdiff(f_ev)
        sd_swap = build_v4_b1_sym_absdiff(f_ev_sw)
        self.assertLess(float(np.max(np.abs(sd_orig - sd_swap))), 1e-5)

        # Unwhitened PCA readouts (fit strictly on train) exact Z_2 invariance (< 1e-5 in fp32)
        pca_orig = fit_transform_v4_b1_unwhitened_pca(f_tr, f_ev, n_components=8)
        pca_swap = fit_transform_v4_b1_unwhitened_pca(f_tr, f_ev_sw, n_components=8)
        self.assertLess(
            float(np.max(np.abs(pca_orig["z_sym_pca64"] - pca_swap["z_sym_pca64"]))), 1e-5
        )
        self.assertLess(
            float(
                np.max(np.abs(pca_orig["z_sym_absdiff_pca64"] - pca_swap["z_sym_absdiff_pca64"]))
            ),
            1e-5,
        )

        # DINO Prototype Auditor sanity + JSON serializability + per-team Markov summary
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = _write_tiny_v2_store(Path(tmp), [601, 602, 603, 604], num_frames=120)
            store = ShardedMatchStore(shard_dir)
            arch_names = (
                "roshan_contest",
                "smoke_gank",
                "high_ground_siege",
                "early_laning_dive",
                "major_teamfight",
                "split_push_trade",
                "neutral",
            )
            b1_windows: list[ArchetypeWindow] = []
            for m_idx, mid in enumerate((601, 602, 603, 604)):
                for s_idx, sf in enumerate((60, 75, 90)):
                    aname = arch_names[(m_idx * 3 + s_idx) % len(arch_names)]
                    b1_windows.append(
                        ArchetypeWindow(
                            match_id=mid,
                            series_group_id=f"ser_{m_idx // 2}",
                            start_frame=sf,
                            window_s=10,
                            archetype=aname,
                            archetype_id=ARCHETYPE_TO_ID[aname],
                            outcome_bucket=0,
                        )
                    )
            team_map = {601: (10, 20), 602: (10, 30), 603: (20, 30), 604: (10, 20)}

            # 1. Zero-center guard must raise ValueError when center == 0 and tau_t < 0.08
            with self.assertRaises(ValueError):
                evaluate_dino_prototypes(
                    model,
                    store,
                    b1_windows,
                    tau_t=0.04,
                    window_s=10,
                    batch_size=4,
                    device=device,
                    use_amp_bf16=False,
                    match_team_ids=team_map,
                )

            # 2. Explicit allow_uncentered=True override works when requested
            audit_unc = evaluate_dino_prototypes(
                model,
                store,
                b1_windows,
                tau_t=0.04,
                window_s=10,
                batch_size=4,
                device=device,
                use_amp_bf16=False,
                match_team_ids=team_map,
                allow_uncentered=True,
            )
            self.assertEqual(float(audit_unc["dino_center_max_abs"]), 0.0)

            # 3. With trained non-zero EMA center, audit runs without override and logs center norms
            model.dino_head.get_buffer("center").fill_(0.05)
            audit = evaluate_dino_prototypes(
                model,
                store,
                b1_windows,
                tau_t=0.04,
                window_s=10,
                batch_size=4,
                device=device,
                use_amp_bf16=False,
                match_team_ids=team_map,
                expected_step_s=15,
            )
            # Cleanly JSON-serializable
            encoded = json.dumps(audit)
            self.assertGreater(len(encoded), 100)
            self.assertEqual(audit["num_prototypes"], cfg.n_prototypes)
            self.assertGreater(float(audit["dino_center_l2_norm"]), 0.0)
            self.assertAlmostEqual(float(audit["dino_center_max_abs"]), 0.05, places=6)
            self.assertGreaterEqual(float(audit["effective_prototypes_exp_h"]), 1.0)
            self.assertGreaterEqual(float(audit["archetype_nmi"]), 0.0)
            self.assertLessEqual(float(audit["archetype_nmi"]), 1.0)
            self.assertGreaterEqual(float(audit["archetype_purity"]), 0.0)
            self.assertLessEqual(float(audit["archetype_purity"]), 1.0)
            top_p = audit["top_prototypes"]
            self.assertIsInstance(top_p, list)
            self.assertGreater(len(top_p), 0)
            first_prof = top_p[0]
            assert isinstance(first_prof, dict)
            for req_k in (
                "non_neutral_count",
                "non_neutral_fraction",
                "dominant_overall_archetype",
                "dominant_overall_purity",
                "dominant_non_neutral_archetype",
                "dominant_non_neutral_purity",
            ):
                self.assertIn(req_k, first_prof)
            mk_sum = audit["markov_transition_summary"]
            self.assertIsInstance(mk_sum, dict)
            self.assertEqual(mk_sum["transition_level"], "match_level_z_sym")
            self.assertEqual(mk_sum["num_transitions"], 8)  # 4 matches * 2 contiguous transitions
            self.assertEqual(mk_sum["num_contiguous_transitions"], 8)
            self.assertEqual(mk_sum["num_skipped_gap_transitions"], 0)
            self.assertEqual(mk_sum["num_teams"], 3)  # teams 10, 20, 30 each have >= 2 matches

            # 4. Contiguous Markov stride filter skips gaps + deduplicates same-team match (10, 10)
            gap_windows = [
                ArchetypeWindow(
                    match_id=601,
                    series_group_id="s0",
                    start_frame=sf,
                    window_s=10,
                    archetype="roshan_contest",
                    archetype_id=ARCHETYPE_TO_ID["roshan_contest"],
                    outcome_bucket=0,
                )
                for sf in (60, 75, 105)  # 60->75 is step 15 (contiguous), 75->105 is step 30 (gap!)
            ] + [
                ArchetypeWindow(
                    match_id=602,
                    series_group_id="s1",
                    start_frame=sf,
                    window_s=10,
                    archetype="neutral",
                    archetype_id=ARCHETYPE_TO_ID["neutral"],
                    outcome_bucket=0,
                )
                for sf in (60, 75)
            ]
            audit_gap = evaluate_dino_prototypes(
                model,
                store,
                gap_windows,
                tau_t=0.04,
                window_s=10,
                batch_size=4,
                device=device,
                use_amp_bf16=False,
                match_team_ids={601: (10, 10), 602: (10, 20)},
                expected_step_s=15,
            )
            mk_gap = audit_gap["markov_transition_summary"]
            assert isinstance(mk_gap, dict)
            self.assertEqual(mk_gap["num_contiguous_transitions"], 2)  # 60->75 on 601 and 602
            self.assertEqual(mk_gap["num_skipped_gap_transitions"], 1)  # 75->105 skipped
            top_teams = mk_gap["top_teams"]
            assert isinstance(top_teams, list)
            # Team 10 appears in match 601 (deduplicated from (10, 10)) and match 602 -> 2 matches,
            # 2 transitions total (NOT 3!).
            self.assertEqual(len(top_teams), 1)
            self.assertEqual(top_teams[0]["team_id"], 10)
            self.assertEqual(top_teams[0]["num_matches"], 2)
            self.assertEqual(top_teams[0]["num_transitions"], 2)

            # 5. EMA checkpoint default resolution for v4_dino_audit
            v4_script = _load_v4_script_module()
            ckpt_dir = Path(tmp) / "ckpt_v4"
            save_checkpoint_safetensors(model, ckpt_dir / "stage1_online.safetensors")
            save_checkpoint_safetensors(model, ckpt_dir / "stage1_ema_target.safetensors")
            resolved_p, w_kind = v4_script._resolve_v4_checkpoint_path(ckpt_dir, eval_ema=True)
            self.assertEqual(resolved_p.name, "stage1_ema_target.safetensors")
            self.assertEqual(w_kind, "ema")


class TestFixedSubsamplingAndDirectRankD7(unittest.TestCase):
    def test_fixed_10pct_train_tune_subsampling_eliminates_leakage(self) -> None:
        v4_script = _load_v4_script_module()
        # 200 train series (5 samples each = 1000) and 40 tune series (5 samples each = 200)
        tr_series = [f"tr_s{i:03d}" for i in range(200) for _ in range(5)]
        tu_series = [f"tu_s{i:03d}" for i in range(40) for _ in range(5)]

        tr_idx, tu_idx = v4_script.subsample_train_tune_indices(
            tr_series, tu_series, label_fraction=0.10, seed=0
        )
        self.assertLessEqual(len(tr_idx), int(0.15 * len(tr_series)))
        self.assertGreater(len(tr_idx), 0)
        self.assertLessEqual(len(tu_idx), int(0.15 * len(tu_series)))
        self.assertGreater(len(tu_idx), 0)
        # Distinct series count in tune is exact round(40 * 0.10) = 4 (10%), NOT 40 (100%)
        self.assertEqual(len({tu_series[i] for i in tu_idx.tolist()}), 4)

        # Tiny tune set (5 series) obeys min_series=2 guard when >= 2 series exist
        tiny_tu = [f"tiny_{i}" for i in range(5) for _ in range(3)]
        _, tiny_tu_idx = v4_script.subsample_train_tune_indices(
            tr_series, tiny_tu, label_fraction=0.10, seed=0
        )
        self.assertEqual(len({tiny_tu[i] for i in tiny_tu_idx.tolist()}), 2)

        # Single-series tune set falls back gracefully to 1 series
        solo_tu = ["solo_0"] * 4
        _, solo_tu_idx = v4_script.subsample_train_tune_indices(
            tr_series, solo_tu, label_fraction=0.10, seed=0
        )
        self.assertEqual(len({solo_tu[i] for i in solo_tu_idx.tolist()}), 1)

        # Verify tune_series subsampling in probes.py and readouts.py at label_fraction=0.10
        rng = np.random.default_rng(91)
        x_tr_p = rng.normal(0.0, 1.0, size=(80, 6)).astype(np.float32)
        y_tr_bin = (x_tr_p[:, 0] > 0.0).astype(np.int64)
        s_tr_p = [f"tr_{i // 4}" for i in range(80)]
        x_tu_p = rng.normal(0.0, 1.0, size=(80, 6)).astype(np.float32)
        y_tu_bin = (x_tu_p[:, 0] > 0.0).astype(np.int64)
        s_tu_p = [
            f"tu_{i // 4}" for i in range(80)
        ]  # 20 distinct tune series -> 10% = 2 series (8)
        x_ev_p = rng.normal(0.0, 1.0, size=(20, 6)).astype(np.float32)
        y_ev_bin = (x_ev_p[:, 0] > 0.0).astype(np.int64)
        s_ev_p = [f"ev_{i // 4}" for i in range(20)]

        pr_bin = fit_eval_binary_linear_probe(
            x_tr_p,
            y_tr_bin,
            s_tr_p,
            x_tu_p,
            y_tu_bin,
            x_ev_p,
            y_ev_bin,
            s_ev_p,
            label_fraction=0.10,
            seed=0,
            bootstrap_resamples=10,
            tune_series=s_tu_p,
        )
        self.assertEqual(pr_bin["n_tune"], 8)

        y_obj_tr = rng.integers(0, 2, size=(80, 8), dtype=np.int64)
        y_obj_tu = rng.integers(0, 2, size=(80, 8), dtype=np.int64)
        y_obj_ev = rng.integers(0, 2, size=(20, 8), dtype=np.int64)
        y_nw_tr = rng.normal(0.0, 1.0, size=80).astype(np.float32)
        y_nw_tu = rng.normal(0.0, 1.0, size=80).astype(np.float32)
        y_nw_ev = rng.normal(0.0, 1.0, size=20).astype(np.float32)

        pr_b4b = fit_eval_b4b_vaep_probe(
            x_tr_p,
            y_obj_tr,
            y_nw_tr,
            s_tr_p,
            x_tu_p,
            y_obj_tu,
            y_nw_tu,
            x_ev_p,
            y_obj_ev,
            y_nw_ev,
            s_ev_p,
            label_fraction=0.10,
            seed=0,
            bootstrap_resamples=10,
            tune_series=s_tu_p,
        )
        self.assertEqual(pr_b4b["n_tune"], 8)

        ro_lin = evaluate_b4b_multiscale_linear(
            x_tr_p,
            y_obj_tr,
            y_nw_tr,
            s_tr_p,
            x_tu_p,
            y_obj_tu,
            y_nw_tu,
            x_ev_p,
            y_obj_ev,
            y_nw_ev,
            s_ev_p,
            label_fraction=0.10,
            seed=0,
            bootstrap_resamples=10,
            tune_series=s_tu_p,
        )
        self.assertEqual(ro_lin["n_tune"], 8)

        ro_mlp = train_eval_b4b_resmlp_probe(
            x_tr_p,
            y_obj_tr,
            y_nw_tr,
            s_tr_p,
            x_tu_p,
            y_obj_tu,
            y_nw_tu,
            x_ev_p,
            y_obj_ev,
            y_nw_ev,
            s_ev_p,
            label_fraction=0.10,
            device=torch.device("cpu"),
            hidden_dim=16,
            hp_grid=((1e-3, 1e-2, 0.1),),
            epochs=1,
            batch_size=8,
            seed=0,
            bootstrap_resamples=10,
            tune_series=s_tu_p,
        )
        self.assertEqual(ro_mlp["n_tune"], 8)

        seq_u_tr = rng.normal(0.0, 1.0, size=(80, 4, 8)).astype(np.float16)
        frm_f_tr = rng.normal(0.0, 1.0, size=(80, 4, 8)).astype(np.float16)
        seq_u_tu = rng.normal(0.0, 1.0, size=(80, 4, 8)).astype(np.float16)
        frm_f_tu = rng.normal(0.0, 1.0, size=(80, 4, 8)).astype(np.float16)
        seq_u_ev = rng.normal(0.0, 1.0, size=(20, 4, 8)).astype(np.float16)
        frm_f_ev = rng.normal(0.0, 1.0, size=(20, 4, 8)).astype(np.float16)
        ro_att = train_eval_b4b_attentive_probe(
            seq_u_tr,
            frm_f_tr,
            y_obj_tr,
            y_nw_tr,
            s_tr_p,
            seq_u_tu,
            frm_f_tu,
            y_obj_tu,
            y_nw_tu,
            seq_u_ev,
            frm_f_ev,
            y_obj_ev,
            y_nw_ev,
            s_ev_p,
            label_fraction=0.10,
            device=torch.device("cpu"),
            d_probe=16,
            num_queries=2,
            num_heads=2,
            hp_grid=((1e-3, 1e-2, 0.1),),
            epochs=1,
            batch_size=8,
            seed=0,
            bootstrap_resamples=10,
            tune_series=s_tu_p,
        )
        self.assertEqual(ro_att["n_tune"], 8)

    def test_direct_rank_metric_d7_macro_auprc_auroc_and_backward_compat(self) -> None:
        v4_script = _load_v4_script_module()
        rng = np.random.default_rng(77)
        n_series = 24
        per_s = 12
        n = n_series * per_s
        series_ids = [f"ser_{s:02d}" for s in range(n_series) for _ in range(per_s)]

        y_b4b = (rng.random((n, 8)) < 0.25).astype(np.int64)
        base_b4b = 0.3 * y_b4b.astype(np.float64) + rng.normal(0.0, 1.0, size=(n, 8))
        cand_b4b = 1.8 * y_b4b.astype(np.float64) + rng.normal(0.0, 0.7, size=(n, 8))
        base_b4b = 1.0 / (1.0 + np.exp(-base_b4b))
        cand_b4b = 1.0 / (1.0 + np.exp(-cand_b4b))

        y_b4c = rng.integers(0, 2, size=n, dtype=np.int64)
        base_b4c = 1.0 / (1.0 + np.exp(-(0.3 * y_b4c + rng.normal(0.0, 1.0, size=n))))
        cand_b4c = 1.0 / (1.0 + np.exp(-(1.9 * y_b4c + rng.normal(0.0, 0.7, size=n))))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_arr = np.array([f"ser_{s:02d}" for s in range(n_series)], dtype=np.str_)
            w_arr = np.full(n_series, float(per_s), dtype=np.float64)
            v4_script.save_series_scores(
                root / "base" / "series_scores.npz",
                {"b4c_k0_brier": (s_arr, np.full(n_series, 0.24), w_arr)},
            )
            v4_script.save_series_scores(
                root / "cand" / "series_scores.npz",
                {"b4c_k0_brier": (s_arr, np.full(n_series, 0.14), w_arr)},
            )

            # 1. Backward compatibility when raw_predictions.npz is absent
            d7_legacy = v4_script.run_compare_d7(
                root / "base", [root / "cand"], num_permutations=200, bootstrap_resamples=100
            )
            self.assertEqual(d7_legacy["num_hypotheses"], 1)

            # 2. With raw_predictions.npz present -> adds direct B4b Macro AUPRC & B4c AUROC
            v4_script.save_raw_predictions(
                root / "base" / "raw_predictions.npz",
                {
                    "b4b_100_obj": (y_b4b, base_b4b, series_ids),
                    "b4c_k0": (y_b4c, base_b4c, series_ids),
                },
            )
            v4_script.save_raw_predictions(
                root / "cand" / "raw_predictions.npz",
                {
                    "b4b_100_obj": (y_b4b, cand_b4b, series_ids),
                    "b4b_100_att_obj": (y_b4b, cand_b4b, series_ids),
                    "b4c_k0": (y_b4c, cand_b4c, series_ids),
                },
            )
            d7_full = v4_script.run_compare_d7(
                root / "base",
                [root / "cand"],
                num_permutations=400,
                rank_num_permutations=300,
                bootstrap_resamples=100,
                seed=0,
            )
            by_metric = {str(r["metric"]): r for r in d7_full["comparisons"]}
            self.assertIn("b4b_100_macro_auprc", by_metric)
            self.assertIn("b4b_100_att_vs_base_macro_auprc", by_metric)
            self.assertIn("b4c_k0_auroc", by_metric)
            self.assertAlmostEqual(
                float(by_metric["b4b_100_macro_auprc"]["mean_candidate"]),
                fast_macro_auprc(y_b4b, cand_b4b),
                places=12,
            )
            self.assertAlmostEqual(
                float(by_metric["b4c_k0_auroc"]["mean_candidate"]),
                fast_binary_auroc(y_b4c, cand_b4c),
                places=12,
            )
            self.assertTrue(bool(by_metric["b4b_100_macro_auprc"]["significant_improvement"]))
            self.assertTrue(bool(by_metric["b4c_k0_auroc"]["significant_improvement"]))


if __name__ == "__main__":
    unittest.main()
