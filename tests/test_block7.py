"""Block 7 unit tests: Stage 2 MatchEncoder training, B2 robustness, B3 fingerprinting, and B5a."""

from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from test_block6 import make_synthetic_storage

from moba2vec.config import read_json
from moba2vec.dataset import ShardedMatchStore
from moba2vec.determinism import seed_everything
from moba2vec.model import MatchEncoder, MOBA2VecConfig, MOBA2VecStage1
from moba2vec.train import save_checkpoint_safetensors
from moba2vec.train_match import (
    Stage2TrainConfig,
    encode_match_embeddings,
    extract_match_trajectories,
    train_match_encoder,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_matches_csv(root: Path, total_matches: int = 8) -> Path:
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    csv_path = meta_dir / "matches.csv"
    fieldnames = [
        "match_id",
        "major_patch",
        "patch_id",
        "start_time_utc",
        "leagueid",
        "league",
        "tier",
        "series_id",
        "radiant_team_id",
        "dire_team_id",
        "radiant_win",
        "duration_s",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i in range(total_matches):
            w.writerow(
                {
                    "match_id": 9000 + i,
                    "major_patch": "7.40",
                    "patch_id": 59,
                    "start_time_utc": f"2026-01-{10 + i:02d} 12:00:00",
                    "leagueid": 18988,
                    "league": "DreamLeague",
                    "tier": "professional",
                    "series_id": 100 + i,
                    "radiant_team_id": 500 + (i % 2),
                    "dire_team_id": 500 + ((i + 1) % 2),
                    "radiant_win": "t" if (i % 2 == 0) else "f",
                    "duration_s": 720,
                }
            )
    return csv_path


class TestBlock7Stage2(unittest.TestCase):
    def test_match_encoder_trajectory_training_and_stage2_suite(self) -> None:
        seed_everything(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard_root = make_synthetic_storage(root, n_train=4, n_val=4)
            _write_synthetic_matches_csv(root, total_matches=8)
            store = ShardedMatchStore(shard_root)
            device = torch.device("cpu")

            cfg = MOBA2VecConfig.tiny()
            s1 = MOBA2VecStage1(cfg)
            ckpt_path = root / "s1_tiny.safetensors"
            save_checkpoint_safetensors(s1, ckpt_path)

            trajs = extract_match_trajectories(
                s1,
                store,
                [9000, 9001, 9002, 9003],
                device=device,
                include_t_swap_dire=True,
                use_amp_bf16=False,
            )
            self.assertEqual(len(trajs), 8)  # 4 matches * 2 perspectives (Radiant + T_swap Dire)
            self.assertEqual(trajs[0].seg_embs.shape[1], cfg.d_seg)

            m_enc = MatchEncoder(cfg)
            hist = train_match_encoder(
                m_enc,
                trajs[:4],
                trajs[4:],
                Stage2TrainConfig(epochs=2, batch_size=2, max_segments=64, use_amp_bf16=False),
                device=device,
                checkpoint_dir=root / "s2_ckpt",
            )
            self.assertEqual(len(hist), 2)
            self.assertTrue((root / "s2_ckpt" / "stage2_match_encoder.safetensors").exists())
            z_m = encode_match_embeddings(
                m_enc, trajs[4:], max_segments=64, device=device, use_amp_bf16=False
            )
            self.assertEqual(z_m.shape, (4, cfg.d_match))
            self.assertTrue(np.all(np.isfinite(z_m)))

            # End-to-end Stage 2 suite script (B2 + B3a/B3b + CKA + B5a)
            s2_mod = _load_script("moba2vec_s2_eval", "scripts/run_stage2_eval.py")
            out_dir = s2_mod.run_stage2_suite(
                arm="moba2vec_stage1",
                stage1_ckpt=ckpt_path,
                run_name="moba2vec_s2_tiny",
                storage_root=root,
                results_root=root / "results",
                shard_profile="tiny_test",
                preset="tiny",
                s2_epochs=2,
                max_b2_gallery=30,
                max_b2_queries=10,
                b4b_step_s=60,
                bootstrap_resamples=30,
                batch_size=16,
                device_str="cpu",
                seed=0,
            )
            summary = read_json(out_dir / "summary.json")
            self.assertIn("b2_noise_robustness", summary)
            self.assertIn("b3_match_encoder", summary)
            self.assertIn("b3_mean_pool", summary)
            self.assertIn("b5a_label_efficiency", summary)


if __name__ == "__main__":
    unittest.main()
