"""Block 5 CPU unit tests: metrics, retrieval (B1/B2/B3), linear probes (B4), and Stage 0 gate."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from moba2vec.archetypes import ArchetypeWindow
from moba2vec.config import write_json
from moba2vec.etl import MatchETLResult, write_sharded_dataset
from moba2vec.metrics import (
    average_precision_from_relevances,
    binary_prob_metrics,
    cluster_bootstrap_ci,
    compute_alignment_uniformity,
    compute_linear_cka,
    compute_rankme,
    holm_bonferroni,
    ndcg_at_k,
    paired_series_permutation_pvalue,
    recall_at_k,
    reciprocal_rank,
    sinkhorn_ot_distance,
    soft_dtw_divergence,
)
from moba2vec.probes import fit_eval_b4b_vaep_probe, fit_eval_binary_linear_probe
from moba2vec.retrieval import (
    MatchStyleRecord,
    evaluate_b1_dual_mode,
    evaluate_b2_perturbation_retrieval,
    evaluate_b3_team_fingerprinting,
)
from moba2vec.schema import EDGE_CL_DIM, GLOBAL_DIM, HERO_DIM, MAP_TOKEN_DIM, MAX_MAP_TOKENS
from moba2vec.splits import build_splits_manifest

# Allow importing tests helper & scripts/stage0_gate.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
if str(_REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "tests"))

from stage0_gate import run_cpu_gate  # noqa: E402
from test_block1 import _write_synthetic_matches_csv  # noqa: E402


class TestMetricsAndStats(unittest.TestCase):
    def test_ranking_and_calibration_metrics(self) -> None:
        rels = [0.0, 2.0, 1.0, 0.0]
        self.assertEqual(recall_at_k(rels, 1), 0.0)
        self.assertEqual(recall_at_k(rels, 2), 1.0)
        self.assertAlmostEqual(reciprocal_rank(rels), 0.5)
        self.assertAlmostEqual(average_precision_from_relevances(rels), (0.5 + 2.0 / 3.0) / 2.0)
        self.assertGreater(ndcg_at_k(rels, 4), 0.5)

        y_true = np.array([0, 0, 1, 1], dtype=np.int64)
        y_prob = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        m = binary_prob_metrics(y_true, y_prob)
        self.assertEqual(m["auroc"], 1.0)
        self.assertEqual(m["auprc"], 1.0)
        self.assertLess(m["brier"], 0.05)
        self.assertLess(m["ece"], 0.20)

    def test_latent_diagnostics_rankme_align_cka(self) -> None:
        rng = np.random.default_rng(0)
        full_rank = torch.from_numpy(rng.standard_normal((128, 32)).astype(np.float32))
        collapsed = torch.ones((128, 32), dtype=torch.float32) + 1e-6 * full_rank
        self.assertGreater(compute_rankme(full_rank), 20.0)
        self.assertLess(compute_rankme(collapsed), 32.0)

        align, unif = compute_alignment_uniformity(full_rank, full_rank + 0.01)
        self.assertLess(align, 0.05)
        self.assertLess(unif, 0.0)

        x = rng.standard_normal((40, 16))
        self.assertAlmostEqual(compute_linear_cka(x, x * 2.5 + 1.0), 1.0, places=5)

    def test_series_bootstrap_and_holm_bonferroni(self) -> None:
        vals_a = [0.8, 0.82, 0.78, 0.85, 0.81, 0.79, 0.83, 0.84]
        vals_b = [0.5, 0.51, 0.49, 0.52, 0.48, 0.50, 0.51, 0.49]
        series = ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"]
        ci = cluster_bootstrap_ci(vals_a, series, num_resamples=500, seed=0)
        self.assertEqual(ci.n_series, 4)
        self.assertLessEqual(ci.ci_low, ci.mean)
        self.assertGreaterEqual(ci.ci_high, ci.mean)

        pval = paired_series_permutation_pvalue(vals_a, vals_b, series, num_permutations=500)
        self.assertLess(pval, 0.2)

        adj = holm_bonferroni([0.005, 0.04, 0.5], alpha=0.05)
        self.assertTrue(adj[0][1])
        self.assertFalse(adj[2][1])

    def test_soft_dtw_and_sinkhorn_ot(self) -> None:
        torch.manual_seed(0)
        a = torch.randn(6, 16)
        b = torch.randn(8, 16)
        self.assertAlmostEqual(soft_dtw_divergence(a, a, gamma=0.1), 0.0, places=4)
        self.assertGreater(soft_dtw_divergence(a, b, gamma=0.1), 0.0)
        self.assertLess(sinkhorn_ot_distance(a, a, eps=0.05), sinkhorn_ot_distance(a, b, eps=0.05))


class TestRetrievalAndProbes(unittest.TestCase):
    def test_b1_dual_mode_b2_and_b3(self) -> None:
        # 6 windows across 3 distinct series: 2 roshan, 2 smoke, 2 neutral
        windows = [
            ArchetypeWindow(1, "s1", 60, 30, "roshan_contest", 0, 1),
            ArchetypeWindow(2, "s2", 60, 30, "roshan_contest", 0, 1),
            ArchetypeWindow(3, "s3", 60, 30, "smoke_gank", 1, -1),
            ArchetypeWindow(4, "s4", 60, 30, "smoke_gank", 1, -1),
            ArchetypeWindow(5, "s5", 60, 30, "neutral", 6, 0),
            ArchetypeWindow(6, "s6", 60, 30, "neutral", 6, 0),
        ]
        # Clean class-separated embeddings -> perfect retrieval
        embs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.01, 0.0],
                [0.0, 1.0, 0.0],
                [0.01, 0.99, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.01, 0.99],
            ],
            dtype=np.float32,
        )
        b1 = evaluate_b1_dual_mode(embs, embs, windows, bootstrap_resamples=100)
        self.assertIn("full_stream", b1)
        self.assertIn("event_tag_masked", b1)
        self.assertAlmostEqual(float(b1["event_tag_masked"]["mAP"]), 1.0, places=5)  # type: ignore[index]

        b2 = evaluate_b2_perturbation_retrieval(
            embs, embs[:4] + 0.001, [0, 1, 2, 3], ["s1", "s2", "s3", "s4"], bootstrap_resamples=100
        )
        self.assertEqual(b2["recall_at_1"], 1.0)

        recs = [
            MatchStyleRecord(1, "s1", 10, 1.0, 2000, True, frozenset({1, 2, 3, 4, 5})),
            MatchStyleRecord(2, "s2", 10, 10.0, 2100, True, frozenset({6, 7, 8, 9, 10})),
            MatchStyleRecord(3, "s3", 20, 5.0, 2050, True, frozenset({11, 12, 13, 14, 15})),
            MatchStyleRecord(4, "s4", 20, 15.0, 2080, True, frozenset({16, 17, 18, 19, 20})),
        ]
        b3 = evaluate_b3_team_fingerprinting(
            embs[:4],
            recs,
            draft_embeddings=embs[:4],
            economy_embeddings=embs[:4],
            bootstrap_resamples=100,
        )
        self.assertAlmostEqual(float(b3["b3b_confounder_controlled"]["mAP"]), 1.0, places=5)  # type: ignore[index]
        self.assertIn("linear_cka_vs_draft", b3)

    def test_b4_linear_probes(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.standard_normal((60, 8))
        y = (x[:, 0] > 0.0).astype(np.int64)
        s_ids = [f"s{i // 3}" for i in range(60)]
        res = fit_eval_binary_linear_probe(
            x[:30],
            y[:30],
            s_ids[:30],
            x[30:45],
            y[30:45],
            x[45:],
            y[45:],
            s_ids[45:],
            label_fraction=0.5,
            bootstrap_resamples=100,
        )
        self.assertGreater(float(res["auroc"]), 0.85)  # type: ignore[arg-type]

        y_obj = np.stack([(x[:, i] > 0.2).astype(np.int64) for i in range(8)], axis=1)
        y_nw = x[:, 0] * 2.0 + 0.1 * rng.standard_normal(60)
        res_vaep = fit_eval_b4b_vaep_probe(
            x[:30],
            y_obj[:30],
            y_nw[:30],
            s_ids[:30],
            x[30:45],
            y_obj[30:45],
            y_nw[30:45],
            x[45:],
            y_obj[45:],
            y_nw[45:],
            s_ids[45:],
            bootstrap_resamples=100,
        )
        self.assertGreater(float(res_vaep["macro_objective_auprc"]), 0.7)  # type: ignore[arg-type]
        self.assertGreater(float(res_vaep["delta_nw_r2"]), 0.7)  # type: ignore[arg-type]


class TestStage0CPUGate(unittest.TestCase):
    def test_stage0_cpu_gate_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "meta").mkdir()
            (root / "splits").mkdir()
            (root / "shards").mkdir()
            csv_path = root / "meta" / "matches.csv"
            _write_synthetic_matches_csv(csv_path)
            manifest = build_splits_manifest(csv_path)
            write_json(root / "splits" / "splits_manifest.json", manifest)

            rng = np.random.default_rng(7)
            n_f = 120
            hero = rng.uniform(-0.8, 0.8, size=(n_f, 10, HERO_DIM)).astype(np.float16)
            map_x = rng.uniform(-0.8, 0.8, size=(n_f, MAX_MAP_TOKENS, MAP_TOKEN_DIM)).astype(
                np.float16
            )
            map_mask = np.zeros((n_f, MAX_MAP_TOKENS), dtype=np.uint8)
            map_mask[:, :8] = 1
            edges = rng.uniform(0.0, 0.5, size=(n_f, 10, 10, EDGE_CL_DIM)).astype(np.float16)
            glob = rng.uniform(-0.5, 0.5, size=(n_f, GLOBAL_DIM)).astype(np.float16)
            res = MatchETLResult(
                match_id=1001,
                quarantined=False,
                quarantine_reason="",
                num_frames=n_f,
                duration_s=59,
                alignment=None,
                hero_x=hero,
                map_x=map_x,
                map_mask=map_mask,
                edges_cl=edges,
                global_x=glob,
                hero_ids=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
                creepdeath_missing_frac=0.1,
            )
            write_sharded_dataset([res], root / "shards" / "sample")

            report = run_cpu_gate(root, profile="sample", seed=0)
            self.assertTrue(report["passed"], msg=str(report))


if __name__ == "__main__":
    unittest.main()
