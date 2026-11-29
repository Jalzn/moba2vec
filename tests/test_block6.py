"""Block 6 unit tests: Stage 1A baselines, training loops, experiment runner, and table reporter."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from moba2vec.baselines_neural import FlatSTMAE, FlatSTMAEConfig
from moba2vec.baselines_tabular import (
    extract_confounder_features,
    extract_window_tabular_features,
    fit_eval_lgbm_b4b_vaep,
    fit_eval_lgbm_binary,
    fit_pca_retrieval_embeddings,
    tabular_feature_dim,
)
from moba2vec.config import load_toml, write_json
from moba2vec.dataset import ShardedMatchStore, WindowArrays
from moba2vec.determinism import seed_everything
from moba2vec.model import MOBA2VecConfig, MOBA2VecStage1
from moba2vec.schema import (
    EDGE_CL_DIM,
    GLOBAL_DIM,
    GLOBAL_INDEX,
    HERO_DIM,
    HERO_INDEX,
    MAP_TOKEN_DIM,
    MAX_MAP_TOKENS,
    NUM_HEROES,
    PREHORN_SECONDS,
)
from moba2vec.train import (
    Stage1TrainConfig,
    extract_window_embeddings,
    load_checkpoint_safetensors,
    save_checkpoint_safetensors,
    train_flat_stmae,
    train_moba2vec_stage1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_storage(root: Path, n_train: int = 4, n_val: int = 2) -> Path:
    """Create a minimal valid MOBA2VEC_STORAGE_ROOT with synthetic sharded matches & manifest."""
    rng = np.random.default_rng(123)
    num_frames = PREHORN_SECONDS + 720  # 12 min match -> covers B4a 5m/10m, B4b, B4c, B1
    total_matches = n_train + n_val

    shard_root = root / "shards" / "tiny_test"
    shard0 = shard_root / "shard_0000"
    shard0.mkdir(parents=True, exist_ok=True)

    tot_frames = total_matches * num_frames
    hero_x = np.zeros((tot_frames, NUM_HEROES, HERO_DIM), dtype=np.float16)
    map_x = np.zeros((tot_frames, MAX_MAP_TOKENS, MAP_TOKEN_DIM), dtype=np.float16)
    map_mask = np.zeros((tot_frames, MAX_MAP_TOKENS), dtype=np.bool_)
    edges_cl = np.zeros((tot_frames, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=np.float16)
    global_x = np.zeros((tot_frames, GLOBAL_DIM), dtype=np.float16)

    index_matches: dict[str, object] = {}
    train_entries: list[dict[str, object]] = []
    val_entries: list[dict[str, object]] = []

    for m_idx in range(total_matches):
        mid = 9000 + m_idx
        o0 = m_idx * num_frames
        o1 = o0 + num_frames
        r_win = (m_idx % 2) == 0

        # Populate realistic synthetic signals so B1 archetypes and B4a/b/c all trigger
        hx = rng.normal(0.0, 0.25, size=(num_frames, NUM_HEROES, HERO_DIM)).astype(np.float32)
        hx[:, :, HERO_INDEX["pos_x"]] = np.clip(hx[:, :, HERO_INDEX["pos_x"]], -0.9, 0.9)
        hx[:, :, HERO_INDEX["pos_y"]] = np.clip(hx[:, :, HERO_INDEX["pos_y"]], -0.9, 0.9)
        hx[:, :, HERO_INDEX["cl_deaths_1s"]] = 0.0
        hx[:, :, HERO_INDEX["cl_dmg_dealt_heroes"]] = 0.0
        hx[:, :, HERO_INDEX["cl_dmg_taken_heroes"]] = 0.0
        hx[:, :, HERO_INDEX["buff_smoke"]] = 0.0

        # Inject a major teamfight at game_s = 200..220 and a smoke gank at game_s = 400..420
        f_tf = PREHORN_SECONDS + 200
        hx[f_tf : f_tf + 15, :6, HERO_INDEX["cl_dmg_dealt_heroes"]] = 1.5
        hx[f_tf : f_tf + 15, :6, HERO_INDEX["cl_dmg_taken_heroes"]] = 1.2
        if r_win:
            hx[f_tf + 8, 5:8, HERO_INDEX["cl_deaths_1s"]] = 1.0
        else:
            hx[f_tf + 8, 0:3, HERO_INDEX["cl_deaths_1s"]] = 1.0

        f_smk = PREHORN_SECONDS + 400
        hx[f_smk : f_smk + 10, :3, HERO_INDEX["buff_smoke"]] = 1.0
        hx[f_smk + 6, 5, HERO_INDEX["cl_deaths_1s"]] = 1.0
        hx[f_smk + 5 : f_smk + 9, :4, HERO_INDEX["cl_dmg_dealt_heroes"]] = 0.8

        gx = np.zeros((num_frames, GLOBAL_DIM), dtype=np.float32)
        t_grid = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
        sign = 1.0 if r_win else -1.0
        gx[:, GLOBAL_INDEX["diff_net_worth"]] = sign * t_grid * 0.8
        gx[:, GLOBAL_INDEX["diff_total_xp"]] = sign * t_grid * 0.6
        gx[:, GLOBAL_INDEX["diff_towers_alive"]] = np.where(t_grid > 0.5, sign * 0.2, 0.0)
        gx[:, GLOBAL_INDEX["roshan_alive"]] = 1.0
        gx[:, GLOBAL_INDEX["log_game_time"]] = np.log1p(np.arange(num_frames, dtype=np.float32))

        mx = rng.normal(0.0, 0.1, size=(num_frames, MAX_MAP_TOKENS, MAP_TOKEN_DIM)).astype(
            np.float32
        )
        mk = np.zeros((num_frames, MAX_MAP_TOKENS), dtype=np.bool_)
        mk[:, :4] = True

        hero_x[o0:o1] = hx.astype(np.float16)
        map_x[o0:o1] = mx.astype(np.float16)
        map_mask[o0:o1] = mk
        global_x[o0:o1] = gx.astype(np.float16)

        index_matches[str(mid)] = {
            "match_id": mid,
            "shard_id": 0,
            "offset": o0,
            "num_frames": num_frames,
            "duration_s": num_frames - PREHORN_SECONDS,
            "hero_ids": [1 + (m_idx * 10 + p) % 120 for p in range(10)],
            "num_pauses": 0,
            "max_death_error_s": 0.0,
            "creepdeath_missing_frac": 0.0,
        }

        entry = {
            "match_id": mid,
            "series_group_id": f"series_{100 + m_idx}",
            "major_patch": "7.40",
            "league_id": 18988,
            "league_tier": "tier1_lan",
            "start_time_utc": f"2026-01-{10 + m_idx:02d} 12:00:00",
            "duration_s": num_frames - PREHORN_SECONDS,
            "radiant_win": r_win,
        }
        if m_idx < n_train:
            train_entries.append(entry)
        else:
            val_entries.append(entry)

    np.save(shard0 / "hero_x.npy", hero_x)
    np.save(shard0 / "map_x.npy", map_x)
    np.save(shard0 / "map_mask.npy", map_mask)
    np.save(shard0 / "edges_cl.npy", edges_cl)
    np.save(shard0 / "global_x.npy", global_x)
    write_json(shard_root / "index.json", {"matches": index_matches})

    manifest = {
        "schema_version": 1,
        "embargo_hours": 48,
        "splits": {
            "split_b_cross_patch": {
                "train": train_entries,
                "val": val_entries,
                "test": [],
            }
        },
    }
    write_json(root / "splits" / "splits_manifest.json", manifest)
    return shard_root


class TestBlock6(unittest.TestCase):
    def test_tabular_baselines_and_confounders(self) -> None:
        rng = np.random.default_rng(7)
        win = WindowArrays(
            hero_x=rng.normal(size=(30, NUM_HEROES, HERO_DIM)).astype(np.float32),
            map_x=rng.normal(size=(30, MAX_MAP_TOKENS, MAP_TOKEN_DIM)).astype(np.float32),
            map_mask=np.ones((30, MAX_MAP_TOKENS), dtype=np.bool_),
            edges_cl=np.zeros((30, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM), dtype=np.float32),
            global_x=rng.normal(size=(30, GLOBAL_DIM)).astype(np.float32),
        )
        feat = extract_window_tabular_features(win)
        self.assertEqual(feat.shape, (tabular_feature_dim(),))
        self.assertTrue(np.all(np.isfinite(feat)))

        d_vec = extract_confounder_features(win, list(range(1, 11)), "draft_only")
        e_vec = extract_confounder_features(win, list(range(1, 11)), "economy_only")
        s_vec = extract_confounder_features(win, list(range(1, 11)), "duration_score")
        self.assertEqual(d_vec.shape, (400,))
        self.assertAlmostEqual(float(d_vec.sum()), 10.0, places=5)
        self.assertEqual(e_vec.shape, (17,))
        self.assertEqual(s_vec.shape, (4,))

        x_tr = rng.normal(size=(40, 16)).astype(np.float32)
        y_tr = (x_tr[:, 0] > 0.0).astype(np.int64)
        s_tr = [f"s{i // 4}" for i in range(40)]
        x_va = rng.normal(size=(20, 16)).astype(np.float32)
        y_va = (x_va[:, 0] > 0.0).astype(np.int64)
        x_ev = rng.normal(size=(24, 16)).astype(np.float32)
        y_ev = (x_ev[:, 0] > 0.0).astype(np.int64)
        s_ev = [f"ev{i // 4}" for i in range(24)]

        z_pca = fit_pca_retrieval_embeddings(x_tr, x_ev, n_components=8, seed=0)
        self.assertEqual(z_pca.shape, (24, 8))
        norms = np.linalg.norm(z_pca, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-5))

        res_bin = fit_eval_lgbm_binary(
            x_tr,
            y_tr,
            s_tr,
            x_va,
            y_va,
            x_ev,
            y_ev,
            s_ev,
            n_estimators=20,
            bootstrap_resamples=100,
        )
        auroc = res_bin["auroc"]
        assert isinstance(auroc, float)
        self.assertGreater(auroc, 0.70)

        y_obj_tr = np.tile(y_tr[:, None], (1, 8))
        y_obj_va = np.tile(y_va[:, None], (1, 8))
        y_obj_ev = np.tile(y_ev[:, None], (1, 8))
        res_vaep = fit_eval_lgbm_b4b_vaep(
            x_tr,
            y_obj_tr,
            x_tr[:, 0],
            s_tr,
            x_va,
            y_obj_va,
            x_va[:, 0],
            x_ev,
            y_obj_ev,
            x_ev[:, 0],
            s_ev,
            n_estimators=20,
            bootstrap_resamples=100,
        )
        self.assertIn("macro_objective_auprc", res_vaep)
        self.assertIn("delta_nw_rmse", res_vaep)

    def test_flat_stmae_causality_and_grad(self) -> None:
        seed_everything(0)
        model = FlatSTMAE(FlatSTMAEConfig.tiny())
        hx = torch.randn(2, 12, NUM_HEROES, HERO_DIM)
        mx = torch.randn(2, 12, MAX_MAP_TOKENS, MAP_TOKEN_DIM)
        mk = torch.ones(2, 12, MAX_MAP_TOKENS, dtype=torch.bool)
        ex = torch.zeros(2, 12, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)
        gx = torch.randn(2, 12, GLOBAL_DIM)

        # Strict causal invariance: altering future frames > t cannot change seq[:, t]
        model.eval()
        flat_a = model.flatten_frame_inputs(hx, mx, mk, gx)
        hx2 = hx.clone()
        hx2[:, 7:, :, :] = 5.0
        flat_b = model.flatten_frame_inputs(hx2, mx, mk, gx)
        out_a = model.encode_sequence(flat_a, causal=True)
        out_b = model.encode_sequence(flat_b, causal=True)
        self.assertAlmostEqual(
            float((out_a[:, :7] - out_b[:, :7]).abs().max().item()), 0.0, places=5
        )

        # Training forward + backward grad flow
        model.train()
        loss, emb = model(hx, mx, mk, ex, gx, mask_ratio=0.5)
        self.assertEqual(emb.shape, (2, 64))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")

    def test_stage1_training_checkpoint_and_extraction(self) -> None:
        seed_everything(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_root = _make_synthetic_storage(root)
            store = ShardedMatchStore(shard_root)
            device = torch.device("cpu")

            train_cfg = Stage1TrainConfig(
                epochs=1,
                batch_matches=2,
                segments_per_match=2,
                window_s=10,
                lr=1e-3,
                warmup_epochs=0,
                causal_prob=0.5,
                unmasked_contrastive=True,
                lambda_recon=1.0,
                macro_dropout_p=0.5,
                use_amp_bf16=False,
                seed=1,
            )

            # 1. MOBA2VecStage1 1-epoch train + checkpoint round-trip (with state_recon_head)
            tiny_recon_cfg = MOBA2VecConfig(
                d_frame=64,
                l0_layers=2,
                l0_heads=4,
                d_seg=96,
                l1_layers=2,
                l1_heads=4,
                predictor_layers=1,
                proj_dim=64,
                d_match=96,
                l2_layers=2,
                l2_heads=4,
                match_queries=2,
                dropout=0.0,
                use_state_recon=True,
            )
            moba = MOBA2VecStage1(tiny_recon_cfg)
            ckpt_dir = root / "ckpts_moba"
            hist = train_moba2vec_stage1(
                moba,
                store,
                [9000, 9001, 9002, 9003],
                [9004, 9005],
                train_cfg,
                device=device,
                checkpoint_dir=ckpt_dir,
            )
            self.assertEqual(len(hist), 1)
            self.assertGreater(hist[0]["val_rankme"], 1.0)
            self.assertGreater(hist[0]["train_recon"], 0.0)
            online_ckpt = ckpt_dir / "stage1_online.safetensors"
            self.assertTrue(online_ckpt.exists())
            with self.assertRaises(FileExistsError):
                save_checkpoint_safetensors(moba, online_ckpt)

            moba_loaded = MOBA2VecStage1(tiny_recon_cfg)
            load_checkpoint_safetensors(moba_loaded, online_ckpt, device)
            items = [(9004, 100), (9005, 120)]
            z_orig = extract_window_embeddings(
                moba, store, items, window_s=10, device=device, causal=False, use_amp_bf16=False
            )
            z_re = extract_window_embeddings(
                moba_loaded,
                store,
                items,
                window_s=10,
                device=device,
                causal=False,
                use_amp_bf16=False,
            )
            self.assertEqual(z_orig.shape, (2, 96))
            self.assertTrue(np.allclose(z_orig, z_re, atol=1e-6))

            # 2. FlatSTMAE 1-epoch train + causal extraction
            flat = FlatSTMAE(FlatSTMAEConfig.tiny())
            f_hist = train_flat_stmae(
                flat,
                store,
                [9000, 9001, 9002, 9003],
                [9004, 9005],
                train_cfg,
                device=device,
                checkpoint_dir=root / "ckpts_flat",
            )
            self.assertEqual(len(f_hist), 1)
            z_flat = extract_window_embeddings(
                flat,
                store,
                items,
                window_s=10,
                device=device,
                causal=True,
                event_tag_masked=True,
                use_amp_bf16=False,
            )
            self.assertEqual(z_flat.shape, (2, 64))

    def test_run_experiment_and_report_end_to_end(self) -> None:
        run_mod = _load_script_module("moba2vec_run_exp", "scripts/run_experiment.py")
        rep_mod = _load_script_module("moba2vec_report", "scripts/report.py")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_synthetic_storage(root, n_train=4, n_val=2)
            results_root = root / "results"
            tables_dir = root / "tables"

            for arm, extra_toml in (
                ("confounders", ""),
                ("lgbm", "[model]\nn_estimators = 15\n"),
                (
                    "flat_stmae",
                    '[model]\npreset = "tiny"\n[train]\nepochs = 1\nbatch_matches = 2\n'
                    "segments_per_match = 2\nwarmup_epochs = 0\nuse_amp_bf16 = false\n",
                ),
                (
                    "moba2vec_stage1",
                    '[model]\npreset = "tiny"\n[train]\nepochs = 1\nbatch_matches = 2\n'
                    "segments_per_match = 2\nwarmup_epochs = 0\nuse_amp_bf16 = false\n",
                ),
            ):
                cfg_path = root / f"{arm}.toml"
                cfg_path.write_text(
                    f"""[experiment]
arm = "{arm}"
stage = 1
stage_dir = "stage1_test"
run_name = "{arm}_tiny"
seed = 0

[data]
shard_profile = "tiny_test"
split_name = "split_b_cross_patch"
eval_partition = "val"
window_s = 15
stride_s = 15

[eval]
b4b_step_s = 60
bootstrap_resamples = 50
label_fractions = [1.0, 0.5]
batch_size = 16

{extra_toml}
""",
                    encoding="utf-8",
                )
                out_dir = run_mod.run_experiment_from_config(
                    cfg_path,
                    storage_root=root,
                    results_root=results_root,
                    device_str="cpu",
                )
                self.assertTrue((out_dir / "summary.json").exists())
                self.assertTrue((out_dir / "manifest.json").exists())

                # Non-overwrite guard
                with self.assertRaises(FileExistsError):
                    run_mod.run_experiment_from_config(
                        cfg_path,
                        storage_root=root,
                        results_root=results_root,
                        device_str="cpu",
                    )

            written = rep_mod.generate_tables(results_root, tables_dir)
            b1_md = written["stage1_b1_md"].read_text(encoding="utf-8")
            b4_tex = written["stage1_b4_tex"].read_text(encoding="utf-8")
            self.assertIn("Full mAP", b1_md)
            self.assertIn("Masked mAP", b1_md)
            self.assertIn("moba2vec_stage1_tiny", b1_md)
            self.assertIn("\\begin{table}", b4_tex)

    def test_stage1_configs_respect_740_dev_protocol(self) -> None:
        cfg_files = [
            "configs/stage1a_confounders.toml",
            "configs/stage1a_lgbm_1hz.toml",
            "configs/stage1a_lgbm_60s.toml",
            "configs/stage1a_flat_stmae.toml",
            "configs/stage15_moba2vec_mvp.toml",
            "configs/stage15b_moba2vec_v2.toml",
            "configs/stage15c_moba2vec_v3.toml",
        ]
        for rel in cfg_files:
            cfg = load_toml(REPO_ROOT / rel)
            exp = cfg["experiment"]
            data = cfg["data"]
            assert isinstance(exp, dict) and isinstance(data, dict)
            self.assertEqual(exp["stage"], 1)
            self.assertEqual(data["split_name"], "split_b_cross_patch")
            self.assertEqual(data["eval_partition"], "val")
            self.assertEqual(data["shard_profile"], "pro_740")
            self.assertTrue(data["core_pro_only"])


if __name__ == "__main__":
    unittest.main()
