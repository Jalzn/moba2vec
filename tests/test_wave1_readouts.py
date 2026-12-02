"""CPU unit tests for Wave 1 zero-retrain readouts, invariances, causality, and edge cases."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from moba2vec.archetypes import (
    ARCHETYPE_TO_ID,
    B4B_OBJECTIVE_NAMES,
    ArchetypeWindow,
    B4BVaepSample,
)
from moba2vec.config import write_json
from moba2vec.dataset import ShardedMatchStore
from moba2vec.determinism import seed_everything
from moba2vec.metrics import compute_linear_cka
from moba2vec.model import MOBA2VecConfig, MOBA2VecStage1
from moba2vec.readouts import (
    AttentiveVAEPProbe,
    ConfounderProjector,
    VLADTransitionAggregator,
    WhiteningTransform,
    _RichWindowDataset,
    _series_bootstrap_auprc_samples,
    aggregate_phase_gem,
    build_multiscale_b1_embedding,
    build_multiscale_b4_features,
    build_t_sym_embedding,
    combine_b3_representations,
    compute_mirror_max_similarity,
    evaluate_b1_mirror_max_retrieval,
    evaluate_b1_retrieval_with_breakdown,
    evaluate_b3_suite_entry,
    evaluate_b4b_multiscale_linear,
    extract_rich_window_features,
    train_eval_b4b_attentive_probe,
    train_eval_b4b_resmlp_probe,
)
from moba2vec.retrieval import MatchStyleRecord, evaluate_b1_retrieval
from moba2vec.schema import (
    B1_MASKED_EDGE_CL_INDICES,
    B1_MASKED_GLOBAL_INDICES,
    B1_MASKED_HERO_INDICES,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    HERO_DIM,
    MAP_INDEX,
    MAP_TOKEN_DIM,
    MAX_MAP_TOKENS,
    NUM_HEROES,
    PREHORN_SECONDS,
    apply_t_swap_window,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_store_from_arrays(
    root: Path,
    matches: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> ShardedMatchStore:
    shard0 = root / "shard_0000"
    shard0.mkdir(parents=True, exist_ok=True)
    h_list, m_list, mk_list, e_list, g_list = [], [], [], [], []
    meta: dict[str, object] = {}
    offset = 0
    for mid, (hx, mx, mk, ex, gx) in matches.items():
        nf = int(hx.shape[0])
        h_list.append(hx.astype(np.float32))
        m_list.append(mx.astype(np.float32))
        mk_list.append(mk.astype(np.bool_))
        e_list.append(ex.astype(np.float32))
        g_list.append(gx.astype(np.float32))
        meta[str(mid)] = {
            "match_id": mid,
            "shard_id": 0,
            "offset": offset,
            "num_frames": nf,
            "duration_s": max(0, nf - PREHORN_SECONDS),
            "hero_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "num_pauses": 0,
            "max_death_error_s": 0.0,
            "creepdeath_missing_frac": 0.0,
        }
        offset += nf

    np.save(shard0 / "hero_x.npy", np.concatenate(h_list, axis=0))
    np.save(shard0 / "map_x.npy", np.concatenate(m_list, axis=0))
    np.save(shard0 / "map_mask.npy", np.concatenate(mk_list, axis=0))
    np.save(shard0 / "edges_cl.npy", np.concatenate(e_list, axis=0))
    np.save(shard0 / "global_x.npy", np.concatenate(g_list, axis=0))
    write_json(root / "index.json", {"matches": meta})
    return ShardedMatchStore(root)


def _random_match_arrays(
    num_frames: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    hx = rng.uniform(-0.8, 0.8, size=(num_frames, NUM_HEROES, HERO_DIM)).astype(np.float32)
    mx = rng.uniform(-0.8, 0.8, size=(num_frames, MAX_MAP_TOKENS, MAP_TOKEN_DIM)).astype(np.float32)
    # Mark explicit building and Roshan tokens with non-zero HP to test Event-Tag-Masking
    mx[:, 0, MAP_INDEX["is_building"]] = 1.0
    mx[:, 0, MAP_INDEX["is_roshan"]] = 0.0
    mx[:, 0, MAP_INDEX["hp_or_density"]] = 0.75
    mx[:, 1, MAP_INDEX["is_building"]] = 0.0
    mx[:, 1, MAP_INDEX["is_roshan"]] = 1.0
    mx[:, 1, MAP_INDEX["hp_or_density"]] = 0.90
    mx[:, 2:, MAP_INDEX["is_building"]] = 0.0
    mx[:, 2:, MAP_INDEX["is_roshan"]] = 0.0
    mk = np.zeros((num_frames, MAX_MAP_TOKENS), dtype=np.bool_)
    mk[:, :8] = True
    ex = rng.uniform(0.0, 1.0, size=(num_frames, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(
        np.float32
    )
    gx = rng.uniform(-0.8, 0.8, size=(num_frames, GLOBAL_DIM)).astype(np.float32)
    return hx, mx, mk, ex, gx


class TestWave1Readouts(unittest.TestCase):
    def test_exact_online_causality_rich_extractor_and_attentive_probe(self) -> None:
        seed_everything(11)
        cfg = MOBA2VecConfig.tiny()
        model = MOBA2VecStage1(cfg).eval()
        win_s = 16
        nf = 40
        hx, mx, mk, ex, gx = _random_match_arrays(nf, seed=3)

        # Create future-perturbed match (perturb all frames > t_query)
        t_query = 24
        hx_fut = hx.copy()
        mx_fut = mx.copy()
        ex_fut = ex.copy()
        gx_fut = gx.copy()
        hx_fut[t_query + 1 :] = 2.5
        mx_fut[t_query + 1 :] = -1.5
        ex_fut[t_query + 1 :] = 3.0
        gx_fut[t_query + 1 :] = -2.0

        # Create past-perturbed match (perturb t_query itself)
        hx_past = hx.copy()
        hx_past[t_query] += 1.5

        with tempfile.TemporaryDirectory() as tmp:
            store_orig = _make_store_from_arrays(Path(tmp) / "orig", {1: (hx, mx, mk, ex, gx)})
            store_fut = _make_store_from_arrays(
                Path(tmp) / "fut", {1: (hx_fut, mx_fut, mk, ex_fut, gx_fut)}
            )
            store_past = _make_store_from_arrays(Path(tmp) / "past", {1: (hx_past, mx, mk, ex, gx)})

            # 1. Causal window ending at t_query: future frames > t_query produce 0.0 change.
            item_q = [(1, t_query - win_s + 1)]
            f_orig = extract_rich_window_features(
                model,
                store_orig,
                item_q,
                window_s=win_s,
                device=torch.device("cpu"),
                causal=True,
                return_sequences=True,
                use_amp_bf16=False,
            )
            f_fut = extract_rich_window_features(
                model,
                store_fut,
                item_q,
                window_s=win_s,
                device=torch.device("cpu"),
                causal=True,
                return_sequences=True,
                use_amp_bf16=False,
            )
            f_past = extract_rich_window_features(
                model,
                store_past,
                item_q,
                window_s=win_s,
                device=torch.device("cpu"),
                causal=True,
                return_sequences=True,
                use_amp_bf16=False,
            )

            self.assertEqual(float(np.max(np.abs(f_orig.u_last - f_fut.u_last))), 0.0)
            self.assertEqual(float(np.max(np.abs(f_orig.seq_mean - f_fut.seq_mean))), 0.0)
            self.assertEqual(float(np.max(np.abs(f_orig.seq_max - f_fut.seq_max))), 0.0)
            self.assertEqual(float(np.max(np.abs(f_orig.seq_delta - f_fut.seq_delta))), 0.0)
            self.assertEqual(float(np.max(np.abs(f_orig.f_frame_last - f_fut.f_frame_last))), 0.0)
            self.assertGreater(float(np.max(np.abs(f_orig.u_last - f_past.u_last))), 1e-4)

            # 2. Within a window spanning across t_query, prefix 0..rel_q has EXACT 0.0 diff!
            start_across = t_query - 7
            rel_q = t_query - start_across  # index 7 inside window [0..15]
            fa_orig = extract_rich_window_features(
                model,
                store_orig,
                [(1, start_across)],
                window_s=win_s,
                device=torch.device("cpu"),
                causal=True,
                return_sequences=True,
                use_amp_bf16=False,
            )
            fa_fut = extract_rich_window_features(
                model,
                store_fut,
                [(1, start_across)],
                window_s=win_s,
                device=torch.device("cpu"),
                causal=True,
                return_sequences=True,
                use_amp_bf16=False,
            )
            assert fa_orig.seq_u is not None and fa_fut.seq_u is not None
            assert fa_orig.frame_f is not None and fa_fut.frame_f is not None
            self.assertEqual(
                float(np.max(np.abs(fa_orig.seq_u[:, : rel_q + 1] - fa_fut.seq_u[:, : rel_q + 1]))),
                0.0,
            )
            self.assertEqual(
                float(
                    np.max(np.abs(fa_orig.frame_f[:, : rel_q + 1] - fa_fut.frame_f[:, : rel_q + 1]))
                ),
                0.0,
            )

            # 3. AttentiveVAEPProbe strict causality at query_step = rel_q
            probe = AttentiveVAEPProbe(
                cfg.d_seg, cfg.d_frame, d_probe=32, num_queries=2, num_heads=4
            ).eval()
            u_a = torch.from_numpy(fa_orig.seq_u.astype(np.float32))
            f_a = torch.from_numpy(fa_orig.frame_f.astype(np.float32))
            u_b = torch.from_numpy(fa_fut.seq_u.astype(np.float32))
            f_b = torch.from_numpy(fa_fut.frame_f.astype(np.float32))
            u_c = u_a.clone()
            u_c[:, rel_q, :] += 1.5

            with torch.inference_mode():
                obj_a, nw_a = probe(u_a, f_a, query_step=rel_q)
                obj_b, nw_b = probe(u_b, f_b, query_step=rel_q)
                obj_c, nw_c = probe(u_c, f_a, query_step=rel_q)

            self.assertEqual(float((obj_a - obj_b).abs().max().item()), 0.0)
            self.assertEqual(float((nw_a - nw_b).abs().max().item()), 0.0)
            self.assertGreater(float((obj_a - obj_c).abs().max().item()), 1e-4)
            self.assertGreater(float((nw_a - nw_c).abs().max().item()), 1e-4)

    def test_exact_s5_x_s5_permutation_invariance(self) -> None:
        seed_everything(19)
        cfg = MOBA2VecConfig.tiny()
        model = MOBA2VecStage1(cfg).eval()
        win_s = 10
        hx, mx, mk, ex, gx = _random_match_arrays(20, seed=5)
        perm = np.array([3, 0, 4, 1, 2, 8, 5, 9, 6, 7], dtype=np.int64)
        hx_p = hx[:, perm, :]
        ex_p = ex[:, perm, :, :][:, :, perm, :]

        with tempfile.TemporaryDirectory() as tmp:
            store_a = _make_store_from_arrays(Path(tmp) / "a", {1: (hx, mx, mk, ex, gx)})
            store_b = _make_store_from_arrays(Path(tmp) / "b", {1: (hx_p, mx, mk, ex_p, gx)})
            items = [(1, 0), (1, 5)]

            fa = extract_rich_window_features(
                model,
                store_a,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                use_amp_bf16=False,
            )
            fb = extract_rich_window_features(
                model,
                store_b,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                use_amp_bf16=False,
            )
            fa_sw = extract_rich_window_features(
                model,
                store_a,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                apply_t_swap=True,
                use_amp_bf16=False,
            )
            fb_sw = extract_rich_window_features(
                model,
                store_b,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                apply_t_swap=True,
                use_amp_bf16=False,
            )

            for arr_a, arr_b in (
                (fa.z_attn, fb.z_attn),
                (fa.seq_mean, fb.seq_mean),
                (fa.seq_max, fb.seq_max),
                (fa.seq_delta, fb.seq_delta),
                (fa.f_sym_mean, fb.f_sym_mean),
                (fa.f_sym_max, fb.f_sym_max),
                (fa.q_proj, fb.q_proj),
                (build_multiscale_b1_embedding(fa), build_multiscale_b1_embedding(fb)),
                (
                    build_t_sym_embedding(fa.z_attn, fa_sw.z_attn),
                    build_t_sym_embedding(fb.z_attn, fb_sw.z_attn),
                ),
            ):
                self.assertLess(float(np.max(np.abs(arr_a - arr_b))), 1e-5)

            # Check mirror_max similarity S_5 x S_5 invariance
            qa = torch.nn.functional.normalize(torch.from_numpy(fa.z_attn), dim=-1)
            qas = torch.nn.functional.normalize(torch.from_numpy(fa_sw.z_attn), dim=-1)
            qb = torch.nn.functional.normalize(torch.from_numpy(fb.z_attn), dim=-1)
            qbs = torch.nn.functional.normalize(torch.from_numpy(fb_sw.z_attn), dim=-1)
            sim_a = compute_mirror_max_similarity(qa, qas, qa, qas)
            sim_b = compute_mirror_max_similarity(qb, qbs, qb, qbs)
            self.assertLess(float((sim_a - sim_b).abs().max().item()), 1e-5)

    def test_exact_t180_invariance_and_event_tag_mask_consistency(self) -> None:
        seed_everything(23)
        cfg = MOBA2VecConfig.tiny()
        model = MOBA2VecStage1(cfg).eval()
        win_s = 10
        hx, mx, mk, ex, gx = _random_match_arrays(20, seed=7)
        hx_sw, mx_sw, ex_sw, gx_sw = apply_t_swap_window(hx, mx, ex, gx)

        with tempfile.TemporaryDirectory() as tmp:
            store_orig = _make_store_from_arrays(Path(tmp) / "orig", {1: (hx, mx, mk, ex, gx)})
            store_swap = _make_store_from_arrays(
                Path(tmp) / "swap", {1: (hx_sw, mx_sw, mk, ex_sw, gx_sw)}
            )
            items = [(1, 0), (1, 4)]

            # 1. Verify Event-Tag-Masked channels stay strictly 0.0 in BOTH orig and T_swap views
            for do_swap in (False, True):
                ds = _RichWindowDataset(
                    store_orig,
                    items,
                    window_s=win_s,
                    mask_event_tags=True,
                    apply_t_swap=do_swap,
                )
                sample = ds[0]
                h_t = sample["hero_x"].numpy()
                m_t = sample["map_x"].numpy()
                mk_t = sample["map_mask"].numpy()
                e_t = sample["edges_cl"].numpy()
                g_t = sample["global_x"].numpy()
                self.assertEqual(
                    float(np.max(np.abs(h_t[:, :, list(B1_MASKED_HERO_INDICES)]))), 0.0
                )
                self.assertEqual(float(np.max(np.abs(g_t[:, list(B1_MASKED_GLOBAL_INDICES)]))), 0.0)
                self.assertEqual(
                    float(np.max(np.abs(e_t[:, :, :, list(B1_MASKED_EDGE_CL_INDICES)]))), 0.0
                )
                orig_b_or_r = (mx[:win_s, :, MAP_INDEX["is_building"]] > 0.5) | (
                    mx[:win_s, :, MAP_INDEX["is_roshan"]] > 0.5
                )
                self.assertTrue(bool(np.any(orig_b_or_r)))
                self.assertFalse(bool(np.any(mk_t[orig_b_or_r])))
                self.assertEqual(float(np.max(np.abs(m_t[orig_b_or_r]))), 0.0)

            # 2. Verify exact T_180 invariance (< 1e-5) of z_sym and mirror_max
            fo = extract_rich_window_features(
                model,
                store_orig,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=False,
                use_amp_bf16=False,
            )
            fo_sw = extract_rich_window_features(
                model,
                store_orig,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=True,
                use_amp_bf16=False,
            )
            fs = extract_rich_window_features(
                model,
                store_swap,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=False,
                use_amp_bf16=False,
            )
            fs_sw = extract_rich_window_features(
                model,
                store_swap,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=True,
                use_amp_bf16=False,
            )

            z_sym_o = build_t_sym_embedding(fo.z_attn, fo_sw.z_attn)
            z_sym_s = build_t_sym_embedding(fs.z_attn, fs_sw.z_attn)
            self.assertLess(float(np.max(np.abs(z_sym_o - z_sym_s))), 1e-5)

            qo = torch.nn.functional.normalize(torch.from_numpy(fo.z_attn), dim=-1)
            qos = torch.nn.functional.normalize(torch.from_numpy(fo_sw.z_attn), dim=-1)
            qs = torch.nn.functional.normalize(torch.from_numpy(fs.z_attn), dim=-1)
            qss = torch.nn.functional.normalize(torch.from_numpy(fs_sw.z_attn), dim=-1)

            sim_oo = compute_mirror_max_similarity(qo, qos, qo, qos)
            sim_so = compute_mirror_max_similarity(qs, qss, qo, qos)
            sim_os = compute_mirror_max_similarity(qo, qos, qs, qss)
            self.assertLess(float((sim_oo - sim_so).abs().max().item()), 1e-5)
            self.assertLess(float((sim_oo - sim_os).abs().max().item()), 1e-5)

    def test_whitening_confounder_projector_phase_gem_and_vlad_edge_cases(self) -> None:
        rng = np.random.default_rng(42)

        # 1. WhiteningTransform on rank-deficient (N < D) and constant matrices -> 0 NaNs
        x_rank_def = rng.normal(0.0, 1.0, size=(6, 24)).astype(np.float32)
        x_rank_def[3:] = x_rank_def[:3]  # exact duplicates -> rank <= 3
        x_const = np.ones((8, 24), dtype=np.float32) * 3.0
        for mode in ("none", "center", "abtt", "soft_whiten"):
            wt = WhiteningTransform(mode=mode, abtt_remove_top_r=2, whiten_alpha=0.5).fit(
                x_rank_def
            )
            out = wt.transform(x_rank_def)
            self.assertTrue(bool(np.all(np.isfinite(out))))

            wt_c = WhiteningTransform(mode=mode, abtt_remove_top_r=2, whiten_alpha=0.5).fit(x_const)
            out_c = wt_c.transform(x_const)
            self.assertTrue(bool(np.all(np.isfinite(out_c))))

        # 2. ConfounderProjector reduces held-out Linear CKA without NaNs
        n_tr, n_va, d, k = 300, 300, 32, 4
        a_mat = rng.normal(0.0, 2.5, size=(k, d))
        c_tr = rng.normal(0.0, 1.0, size=(n_tr, k))
        x_tr = (c_tr @ a_mat + rng.normal(0.0, 0.5, size=(n_tr, d))).astype(np.float32)
        c_va = rng.normal(0.0, 1.0, size=(n_va, k))
        x_va = (c_va @ a_mat + rng.normal(0.0, 0.5, size=(n_va, d))).astype(np.float32)

        cka_before = compute_linear_cka(x_va, c_va)
        proj = ConfounderProjector(ridge_alpha=1e-2, max_proj_dims=8).fit(x_tr, c_tr)
        x_va_proj = proj.transform(x_va)
        self.assertTrue(bool(np.all(np.isfinite(x_va_proj))))
        cka_after = compute_linear_cka(x_va_proj, c_va)
        self.assertGreater(cka_before, 0.5)
        self.assertLess(cka_after, 0.10)
        self.assertLess(cka_after, cka_before * 0.20)

        # Constant confounders -> 0 NaNs
        proj_const = ConfounderProjector().fit(x_tr, np.zeros((n_tr, k), dtype=np.float32))
        self.assertTrue(bool(np.all(np.isfinite(proj_const.transform(x_va)))))

        # 3. aggregate_phase_gem on short (<10m, <25m) and full (>25m) matches
        segs_short = rng.normal(0.0, 1.0, size=(5, 16)).astype(np.float32)
        t_lt10 = np.array([60.0, 120.0, 240.0, 360.0, 480.0], dtype=np.float32)
        v_lt10 = aggregate_phase_gem(segs_short, t_lt10, p=3.0)
        self.assertEqual(v_lt10.shape, (48,))
        self.assertTrue(bool(np.all(np.isfinite(v_lt10))))
        self.assertAlmostEqual(float(np.linalg.norm(v_lt10)), 1.0, places=4)
        self.assertEqual(float(np.linalg.norm(v_lt10[16:])), 0.0)

        t_lt25 = np.array([100.0, 400.0, 700.0, 1000.0, 1400.0], dtype=np.float32)
        v_lt25 = aggregate_phase_gem(segs_short, t_lt25, p=3.0)
        self.assertTrue(bool(np.all(np.isfinite(v_lt25))))
        self.assertAlmostEqual(float(np.linalg.norm(v_lt25)), 1.0, places=4)
        self.assertEqual(float(np.linalg.norm(v_lt25[32:])), 0.0)

        # 4. VLADTransitionAggregator on single-segment and normal matches
        tr_clouds = [rng.normal(0.0, 1.0, size=(12, 16)).astype(np.float32) for _ in range(8)]
        agg = VLADTransitionAggregator(n_clusters=6, seed=0).fit(tr_clouds)
        v1, t1 = agg.transform_match(rng.normal(0.0, 1.0, size=(1, 16)).astype(np.float32))
        self.assertEqual(v1.shape, (6 * 16,))
        self.assertEqual(t1.shape, (6 * 6,))
        self.assertTrue(bool(np.all(np.isfinite(v1))))
        self.assertEqual(float(np.linalg.norm(t1)), 0.0)

        vm, tm = agg.transform_all(tr_clouds[:3])
        self.assertEqual(vm.shape, (3, 6 * 16))
        self.assertEqual(tm.shape, (3, 6 * 6))
        self.assertTrue(bool(np.all(np.isfinite(vm))))
        self.assertTrue(bool(np.all(np.isfinite(tm))))
        comb = combine_b3_representations([vm, tm])
        self.assertEqual(comb.shape, (3, 6 * 16 + 6 * 6))
        self.assertTrue(bool(np.all(np.isfinite(comb))))

    def test_b1_b4b_b3_end_to_end_smoke_and_governance_guard(self) -> None:
        rng = np.random.default_rng(77)

        # 1. B1 standard & mirror_max retrieval smoke test
        windows: list[ArchetypeWindow] = []
        for s_i in range(6):
            for arch in ("roshan_contest", "smoke_gank", "neutral"):
                windows.append(
                    ArchetypeWindow(
                        match_id=100 + s_i,
                        series_group_id=f"ser_{s_i}",
                        start_frame=60,
                        window_s=30,
                        archetype=arch,
                        archetype_id=ARCHETYPE_TO_ID[arch],
                        outcome_bucket=1 if arch != "neutral" else 0,
                    )
                )
        embs = rng.normal(0.0, 1.0, size=(len(windows), 16)).astype(np.float32)
        embs_sw = rng.normal(0.0, 1.0, size=(len(windows), 16)).astype(np.float32)
        res_std = evaluate_b1_retrieval_with_breakdown(
            embs, windows, mode_name="event_tag_masked", bootstrap_resamples=50, seed=0
        )
        res_mm = evaluate_b1_mirror_max_retrieval(
            embs, embs_sw, windows, mode_name="event_tag_masked", bootstrap_resamples=50, seed=0
        )
        self.assertGreater(int(res_std["num_queries"]), 0)  # type: ignore[arg-type]
        self.assertGreater(int(res_mm["num_queries"]), 0)  # type: ignore[arg-type]
        self.assertIn("roshan_contest", res_mm["per_archetype"])  # type: ignore[operator]

        # 2. B4b multi-scale linear, ResMLP, and AttentiveVAEPProbe smoke test
        n_tr, n_tu, n_ev = 80, 30, 40
        win_s, d_seg, d_frame = 8, 12, 8
        u_tr = rng.normal(0.0, 1.0, size=(n_tr, win_s, d_seg)).astype(np.float16)
        f_tr = rng.normal(0.0, 1.0, size=(n_tr, win_s, d_frame)).astype(np.float16)
        u_tu = rng.normal(0.0, 1.0, size=(n_tu, win_s, d_seg)).astype(np.float16)
        f_tu = rng.normal(0.0, 1.0, size=(n_tu, win_s, d_frame)).astype(np.float16)
        u_ev = rng.normal(0.0, 1.0, size=(n_ev, win_s, d_seg)).astype(np.float16)
        f_ev = rng.normal(0.0, 1.0, size=(n_ev, win_s, d_frame)).astype(np.float16)

        y_obj_tr = (rng.random((n_tr, len(B4B_OBJECTIVE_NAMES))) < 0.35).astype(np.int64)
        y_obj_tu = (rng.random((n_tu, len(B4B_OBJECTIVE_NAMES))) < 0.35).astype(np.int64)
        y_obj_ev = (rng.random((n_ev, len(B4B_OBJECTIVE_NAMES))) < 0.35).astype(np.int64)
        # Ensure every column has both classes
        for y_arr in (y_obj_tr, y_obj_tu, y_obj_ev):
            y_arr[0, :] = 0
            y_arr[1, :] = 1
        y_nw_tr = rng.normal(0.0, 0.4, size=(n_tr,)).astype(np.float32)
        y_nw_tu = rng.normal(0.0, 0.4, size=(n_tu,)).astype(np.float32)
        y_nw_ev = rng.normal(0.0, 0.4, size=(n_ev,)).astype(np.float32)
        ser_tr = [f"tr_s{i % 10}" for i in range(n_tr)]
        ser_ev = [f"ev_s{i % 6}" for i in range(n_ev)]

        x_tr = u_tr[:, -1, :].astype(np.float32)
        x_tu = u_tu[:, -1, :].astype(np.float32)
        x_ev = u_ev[:, -1, :].astype(np.float32)

        lin_res = evaluate_b4b_multiscale_linear(
            x_tr,
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            x_tu,
            y_obj_tu,
            y_nw_tu,
            x_ev,
            y_obj_ev,
            y_nw_ev,
            ser_ev,
            c_grid=(0.01, 1.0),
            alpha_grid=(1.0, 100.0),
            bootstrap_resamples=50,
            seed=0,
        )
        self.assertTrue(np.isfinite(float(lin_res["macro_objective_auprc"])))  # type: ignore[arg-type]
        self.assertIn("macro_objective_auprc_ci95", lin_res)
        self.assertIn("delta_nw_rmse_ci95", lin_res)

        mlp_res = train_eval_b4b_resmlp_probe(
            x_tr,
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            x_tu,
            y_obj_tu,
            y_nw_tu,
            x_ev,
            y_obj_ev,
            y_nw_ev,
            ser_ev,
            device=torch.device("cpu"),
            hidden_dim=16,
            hp_grid=((1e-3, 1e-2, 0.1),),
            epochs=2,
            batch_size=32,
            bootstrap_resamples=50,
            seed=0,
        )
        self.assertTrue(np.isfinite(float(mlp_res["macro_objective_auprc"])))  # type: ignore[arg-type]

        attn_res = train_eval_b4b_attentive_probe(
            u_tr,
            f_tr,
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            u_tu,
            f_tu,
            y_obj_tu,
            y_nw_tu,
            u_ev,
            f_ev,
            y_obj_ev,
            y_nw_ev,
            ser_ev,
            device=torch.device("cpu"),
            d_probe=16,
            num_queries=2,
            num_heads=4,
            hp_grid=((1e-3, 1e-2, 0.1),),
            epochs=2,
            batch_size=32,
            bootstrap_resamples=50,
            seed=0,
        )
        self.assertTrue(np.isfinite(float(attn_res["macro_objective_auprc"])))  # type: ignore[arg-type]
        self.assertIn("delta_nw_r2", attn_res)

        # Verify build_multiscale_b4_features shape via tiny extractor
        cfg = MOBA2VecConfig.tiny()
        model = MOBA2VecStage1(cfg).eval()
        hx, mx, mk, ex, gx = _random_match_arrays(20, seed=9)
        with tempfile.TemporaryDirectory() as tmp:
            st = _make_store_from_arrays(Path(tmp) / "m", {1: (hx, mx, mk, ex, gx)})
            feats = extract_rich_window_features(
                model, st, [(1, 0), (1, 2)], window_s=8, device=torch.device("cpu"), causal=True
            )
            ms = build_multiscale_b4_features(feats)
            self.assertEqual(ms.shape, (2, 4 * cfg.d_seg + 2 * cfg.d_frame))

        # 3. B3 suite entry smoke test
        recs = [
            MatchStyleRecord(
                match_id=200 + i,
                series_group_id=f"b3_s{i}",
                team_id=10 + (i % 3),
                start_ts_days=100.0 + float(i),
                duration_s=2000,
                won=True,
                hero_ids=frozenset({i * 5 + h for h in range(5)}),
            )
            for i in range(9)
        ]
        b3_out = evaluate_b3_suite_entry(
            rng.normal(0.0, 1.0, size=(9, 16)).astype(np.float32),
            recs,
            draft_embeddings=rng.normal(0.0, 1.0, size=(9, 10)).astype(np.float32),
            economy_embeddings=rng.normal(0.0, 1.0, size=(9, 2)).astype(np.float32),
            bootstrap_resamples=50,
            seed=0,
        )
        self.assertIn("recall_at_5_ci95", b3_out["b3b_confounder_controlled"])  # type: ignore[operator]
        self.assertIn("mAP_ci95", b3_out["b3b_confounder_controlled"])  # type: ignore[operator]
        self.assertIn("linear_cka_vs_draft", b3_out)
        self.assertIn("linear_cka_vs_economy", b3_out)

        # 4. Governance guard rejects test / Patch 7.41
        w1 = _load_script("run_wave1_zero_retrain_test", "scripts/run_wave1_zero_retrain.py")
        w1._enforce_wave1_governance("split_b_cross_patch", "pro_740", "val")
        with self.assertRaises(ValueError):
            w1._enforce_wave1_governance("split_b_cross_patch", "pro_740", "test")
        with self.assertRaises(ValueError):
            w1._enforce_wave1_governance("split_b_cross_patch", "pro_v1", "val")
        with self.assertRaises(ValueError):
            w1._enforce_wave1_governance("split_a_temporal", "pro_740", "val")

    def test_bootstrap_auprc_exact_parity_with_sklearn_ties_and_zero_top_weights(self) -> None:
        # Tied probabilities and zero-weight top ranks must match sklearn average_precision_score
        y_true = np.array([1, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        y_prob = np.array([0.95, 0.80, 0.80, 0.80, 0.60, 0.50, 0.50, 0.20], dtype=np.float64)
        series_idx = np.array([0, 1, 1, 2, 2, 3, 3, 3], dtype=np.int64)
        # Draw 0: series 0 (top rank!) has weight 0; Draw 1: fractional & integer weights
        series_weights = np.array(
            [
                [0.0, 2.0, 1.0, 1.0],
                [0.0, 0.0, 3.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.5, 1.5, 0.0, 2.0],
            ],
            dtype=np.float64,
        )
        got = _series_bootstrap_auprc_samples(y_true, y_prob, series_idx, series_weights)
        for b in range(series_weights.shape[0]):
            sw = series_weights[b, series_idx]
            expected = float(average_precision_score(y_true, y_prob, sample_weight=sw))
            self.assertAlmostEqual(float(got[b]), expected, places=12)

    def test_t180_invariance_after_whitening_and_multiscale_and_b1_parity(self) -> None:
        seed_everything(31)
        cfg = MOBA2VecConfig.tiny()
        model = MOBA2VecStage1(cfg).eval()
        win_s = 8
        hx, mx, mk, ex, gx = _random_match_arrays(30, seed=13)
        hx_sw, mx_sw, ex_sw, gx_sw = apply_t_swap_window(hx, mx, ex, gx)

        with tempfile.TemporaryDirectory() as tmp:
            store_orig = _make_store_from_arrays(Path(tmp) / "orig", {1: (hx, mx, mk, ex, gx)})
            store_swap = _make_store_from_arrays(
                Path(tmp) / "swap", {1: (hx_sw, mx_sw, mk, ex_sw, gx_sw)}
            )
            items = [(1, 0), (1, 4), (1, 8), (1, 12), (1, 16)]

            fo = extract_rich_window_features(
                model,
                store_orig,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=False,
                use_amp_bf16=False,
            )
            fo_sw = extract_rich_window_features(
                model,
                store_orig,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=True,
                use_amp_bf16=False,
            )
            fs = extract_rich_window_features(
                model,
                store_swap,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=False,
                use_amp_bf16=False,
            )
            fs_sw = extract_rich_window_features(
                model,
                store_swap,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=True,
                use_amp_bf16=False,
            )

            # Verify z_only=True matches z_attn from z_only=False identically
            fo_zonly = extract_rich_window_features(
                model,
                store_orig,
                items,
                window_s=win_s,
                device=torch.device("cpu"),
                mask_event_tags=True,
                apply_t_swap=False,
                z_only=True,
                use_amp_bf16=False,
            )
            self.assertLess(float(np.max(np.abs(fo.z_attn - fo_zonly.z_attn))), 1e-6)

            # Fit WhiteningTransform on symmetrized multi-scale train views
            ms_o = build_multiscale_b1_embedding(fo)
            ms_os = build_multiscale_b1_embedding(fo_sw)
            ms_s = build_multiscale_b1_embedding(fs)
            ms_ss = build_multiscale_b1_embedding(fs_sw)

            wt = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(
                np.concatenate([ms_o, ms_os], axis=0)
            )
            w_o, w_os = wt.transform(ms_o), wt.transform(ms_os)
            w_s, w_ss = wt.transform(ms_s), wt.transform(ms_ss)

            # Exact T_180 invariance after whitening + multiscale for BOTH z_sym and mirror_max
            zsym_o = build_t_sym_embedding(w_o, w_os)
            zsym_s = build_t_sym_embedding(w_s, w_ss)
            self.assertLess(float(np.max(np.abs(zsym_o - zsym_s))), 1e-5)

            qo, qos = torch.from_numpy(w_o), torch.from_numpy(w_os)
            qs, qss = torch.from_numpy(w_s), torch.from_numpy(w_ss)
            sim_oo = compute_mirror_max_similarity(qo, qos, qo, qos)
            sim_so = compute_mirror_max_similarity(qs, qss, qo, qos)
            sim_os = compute_mirror_max_similarity(qo, qos, qs, qss)
            self.assertLess(float((sim_oo - sim_so).abs().max().item()), 1e-5)
            self.assertLess(float((sim_oo - sim_os).abs().max().item()), 1e-5)

        # Verify exact numerical parity between evaluate_b1_retrieval_with_breakdown & retrieval.py
        rng = np.random.default_rng(101)
        wins = [
            ArchetypeWindow(
                match_id=10 + i,
                series_group_id=f"p_s{i}",
                start_frame=60,
                window_s=30,
                archetype=("roshan_contest", "smoke_gank", "neutral")[j],
                archetype_id=ARCHETYPE_TO_ID[("roshan_contest", "smoke_gank", "neutral")[j]],
                outcome_bucket=1 if j < 2 else 0,
            )
            for i in range(8)
            for j in range(3)
        ]
        e_mat = rng.normal(0.0, 1.0, size=(len(wins), 24)).astype(np.float32)
        ref = evaluate_b1_retrieval(
            e_mat, wins, mode_name="event_tag_masked", bootstrap_resamples=100, seed=7
        )
        got = evaluate_b1_retrieval_with_breakdown(
            e_mat, wins, mode_name="event_tag_masked", bootstrap_resamples=100, seed=7
        )
        for key in (
            "num_queries",
            "num_series",
            "recall_at_1",
            "recall_at_5",
            "recall_at_10",
            "recall_at_20",
            "mAP",
            "mrr",
            "ndcg_at_10",
        ):
            self.assertAlmostEqual(float(ref[key]), float(got[key]), places=6)  # type: ignore[arg-type]

    def test_high_dim_cka_qr_confounder_projector_and_whitening_eigh_exactness(self) -> None:
        rng = np.random.default_rng(55)

        # 1. compute_linear_cka exactness for N < D vs explicit xc.T @ xc formula
        x_hd = rng.normal(0.0, 1.0, size=(16, 128))
        y_hd = rng.normal(0.0, 1.0, size=(16, 96))
        y_ld = rng.normal(0.0, 1.0, size=(16, 6))
        for y_mat in (y_hd, y_ld):
            xc = x_hd - x_hd.mean(axis=0, keepdims=True)
            yc = y_mat - y_mat.mean(axis=0, keepdims=True)
            explicit = float(np.sum((xc.T @ yc) ** 2)) / np.sqrt(
                float(np.sum((xc.T @ xc) ** 2)) * float(np.sum((yc.T @ yc) ** 2))
            )
            fast = compute_linear_cka(x_hd, y_mat)
            self.assertAlmostEqual(fast, explicit, places=12)

        # High-D smoke test (N << D) runs cleanly without RAM blowup
        cka_big = compute_linear_cka(
            rng.normal(0.0, 1.0, size=(64, 4096)).astype(np.float32),
            rng.normal(0.0, 1.0, size=(64, 400)).astype(np.float32),
        )
        self.assertTrue(np.isfinite(cka_big))

        # 2. ConfounderProjector reduced QR+SVD matches direct SVD of cs @ coef identically
        n_s, d_s, k_s = 40, 120, 8
        c_mat = np.concatenate(
            [
                rng.normal(0.0, 1.0, size=(n_s, 4)),
                (rng.random((n_s, 4)) < 0.2).astype(np.float64),
            ],
            axis=1,
        )
        x_mat = rng.normal(0.0, 1.0, size=(n_s, d_s))
        proj = ConfounderProjector(ridge_alpha=5.0, max_proj_dims=6, scale_binary=False).fit(
            x_mat, c_mat
        )
        out_qr = proj.transform(x_mat)

        # Direct reference computation with same unscaled binary & ridge_alpha=5.0
        xc = x_mat - x_mat.mean(axis=0, keepdims=True)
        c_centered = c_mat - c_mat.mean(axis=0, keepdims=True)
        c_std = c_mat.std(axis=0, keepdims=True)
        is_bin = np.all((np.abs(c_mat) <= 1e-6) | (np.abs(c_mat - 1.0) <= 1e-6), axis=0)
        scale = np.where(is_bin[None, :], 1.0, np.where(c_std > 1e-12, c_std, 1.0))
        cs = np.where(c_std > 1e-12, c_centered / scale, 0.0)
        coef = np.linalg.solve(cs.T @ cs + 5.0 * np.eye(k_s), cs.T @ xc)
        _, _, vt_ref = np.linalg.svd(cs @ coef, full_matrices=False)
        basis_ref = vt_ref[:6]
        out_ref = xc - (xc @ basis_ref.T) @ basis_ref
        out_ref /= np.maximum(np.linalg.norm(out_ref, axis=1, keepdims=True), 1e-12)
        self.assertLess(float(np.max(np.abs(out_qr - out_ref.astype(np.float32)))), 1e-5)

        # 3. WhiteningTransform N >= D (eigh) vs explicit SVD cosine parity
        x_tall = rng.normal(0.0, 1.0, size=(60, 16))
        wt = WhiteningTransform(mode="soft_whiten", whiten_alpha=0.5).fit(x_tall)
        z_eigh = wt.transform(x_tall)
        xc_t = x_tall - x_tall.mean(axis=0, keepdims=True)
        _, sv_t, vt_t = np.linalg.svd(xc_t, full_matrices=False)
        sig_t = sv_t / np.sqrt(59.0)
        z_svd = xc_t @ (vt_t.T * np.power(sig_t + 1e-4, -0.5)[None, :])
        z_svd /= np.linalg.norm(z_svd, axis=1, keepdims=True)
        # Cosine similarity matrices must be identical (invariant to eigenvector sign flips)
        self.assertLess(float(np.max(np.abs((z_eigh @ z_eigh.T) - (z_svd @ z_svd.T)))), 1e-5)

    def test_additional_coverage_frac10_b3_team0_soft_vlad_and_script_helpers(self) -> None:
        rng = np.random.default_rng(88)

        # 1. B4b probes at label_fraction=0.1
        n_tr, n_tu, n_ev = 120, 30, 40
        u_tr = rng.normal(0.0, 1.0, size=(n_tr, 6, 8)).astype(np.float16)
        f_tr = rng.normal(0.0, 1.0, size=(n_tr, 6, 6)).astype(np.float16)
        u_tu = rng.normal(0.0, 1.0, size=(n_tu, 6, 8)).astype(np.float16)
        f_tu = rng.normal(0.0, 1.0, size=(n_tu, 6, 6)).astype(np.float16)
        u_ev = rng.normal(0.0, 1.0, size=(n_ev, 6, 8)).astype(np.float16)
        f_ev = rng.normal(0.0, 1.0, size=(n_ev, 6, 6)).astype(np.float16)
        y_obj_tr = (rng.random((n_tr, 8)) < 0.4).astype(np.int64)
        y_obj_tu = (rng.random((n_tu, 8)) < 0.4).astype(np.int64)
        y_obj_ev = (rng.random((n_ev, 8)) < 0.4).astype(np.int64)
        for y_arr in (y_obj_tr, y_obj_tu, y_obj_ev):
            y_arr[0, :] = 0
            y_arr[1, :] = 1
        ser_tr = [f"s{i % 20}" for i in range(n_tr)]
        ser_ev = [f"ev{i % 6}" for i in range(n_ev)]
        y_nw_tr = rng.normal(0.0, 0.3, size=(n_tr,)).astype(np.float32)
        y_nw_tu = rng.normal(0.0, 0.3, size=(n_tu,)).astype(np.float32)
        y_nw_ev = rng.normal(0.0, 0.3, size=(n_ev,)).astype(np.float32)

        lin10 = evaluate_b4b_multiscale_linear(
            u_tr[:, -1, :].astype(np.float32),
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            u_tu[:, -1, :].astype(np.float32),
            y_obj_tu,
            y_nw_tu,
            u_ev[:, -1, :].astype(np.float32),
            y_obj_ev,
            y_nw_ev,
            ser_ev,
            label_fraction=0.1,
            c_grid=(0.01, 1.0),
            alpha_grid=(1.0, 100.0),
            bootstrap_resamples=30,
            seed=0,
        )
        self.assertLess(int(lin10["n_train"]), n_tr)  # type: ignore[arg-type]
        attn10 = train_eval_b4b_attentive_probe(
            u_tr,
            f_tr,
            y_obj_tr,
            y_nw_tr,
            ser_tr,
            u_tu,
            f_tu,
            y_obj_tu,
            y_nw_tu,
            u_ev,
            f_ev,
            y_obj_ev,
            y_nw_ev,
            ser_ev,
            label_fraction=0.1,
            device=torch.device("cpu"),
            d_probe=16,
            num_queries=2,
            num_heads=4,
            hp_grid=((1e-3, 1e-2, 0.1),),
            epochs=2,
            batch_size=16,
            bootstrap_resamples=30,
            seed=0,
        )
        self.assertLess(int(attn10["n_train"]), n_tr)  # type: ignore[arg-type]

        # 2. team_id <= 0 exclusion in B3 (team_id=0 must produce 0 queries, never match 0==0)
        zero_recs = [
            MatchStyleRecord(
                match_id=300 + i,
                series_group_id=f"z_s{i}",
                team_id=0,
                start_ts_days=100.0 + float(i),
                duration_s=2000,
                won=True,
                hero_ids=frozenset({i * 5 + h for h in range(5)}),
            )
            for i in range(6)
        ]
        b3_zero = evaluate_b3_suite_entry(
            rng.normal(0.0, 1.0, size=(6, 12)).astype(np.float32),
            zero_recs,
            draft_embeddings=rng.normal(0.0, 1.0, size=(6, 8)).astype(np.float32),
            economy_embeddings=rng.normal(0.0, 1.0, size=(6, 2)).astype(np.float32),
            extra_cka_matrices={
                "linear_cka_vs_end_econ_2d": rng.normal(0.0, 1.0, size=(6, 2)).astype(np.float32)
            },
            bootstrap_resamples=20,
            seed=0,
        )
        self.assertEqual(b3_zero["b3a_cross_series"]["num_queries"], 0)  # type: ignore[index]
        self.assertEqual(b3_zero["b3b_confounder_controlled"]["num_queries"], 0)  # type: ignore[index]
        self.assertIn("linear_cka_vs_end_econ_2d", b3_zero)

        # 3. Soft-assignment VLAD differs from hard-assignment VLAD and stays finite
        clouds = [rng.normal(0.0, 1.0, size=(10, 12)).astype(np.float32) for _ in range(6)]
        agg_hard = VLADTransitionAggregator(n_clusters=4, soft_temp=None, seed=0).fit(clouds)
        agg_soft = VLADTransitionAggregator(n_clusters=4, soft_temp=0.2, seed=0).fit(clouds)
        vh, th = agg_hard.transform_match(clouds[0])
        vs, ts = agg_soft.transform_match(clouds[0])
        self.assertTrue(bool(np.all(np.isfinite(vs))))
        self.assertTrue(bool(np.all(np.isfinite(ts))))
        self.assertGreater(float(np.max(np.abs(vh - vs))), 1e-3)
        self.assertGreater(float(np.max(np.abs(th - ts))), 1e-3)

        # 4. Script helpers: chronological series split, Patch 7.40 guard, strict _causal_items
        w1 = _load_script("run_wave1_zero_retrain_helpers", "scripts/run_wave1_zero_retrain.py")
        fake_entries = [
            {
                "match_id": 1000 + i,
                "series_group_id": f"sg_{i // 2}",
                "major_patch": "7.40",
                "league_id": 1,
                "league_tier": "tier1_lan",
                "start_time_utc": f"2026-01-{10 + (i // 2):02d} 12:00:00",
                "duration_s": 2000,
                "radiant_win": True,
            }
            for i in range(20)
        ]
        tr_e, tu_e = w1._split_train_chronological_by_series(fake_entries, tune_fraction=0.2)
        tr_sg = {e["series_group_id"] for e in tr_e}
        tu_sg = {e["series_group_id"] for e in tu_e}
        self.assertEqual(len(tr_sg & tu_sg), 0)
        self.assertLess(
            max(e["start_time_utc"] for e in tr_e),
            min(e["start_time_utc"] for e in tu_e),
        )
        w1._assert_patch_740_only(fake_entries, "train")
        bad_entry = dict(fake_entries[0])
        bad_entry["major_patch"] = "7.41"
        with self.assertRaises(ValueError):
            w1._assert_patch_740_only([bad_entry], "val")

        bad_sample = B4BVaepSample(
            match_id=1,
            series_group_id="s1",
            query_frame=10,
            objective_labels=(0, 0, 0, 0, 0, 0, 0, 0),
            delta_nw_60s=0.0,
        )
        with self.assertRaises(ValueError):
            w1._causal_items([bad_sample], window_s=30)


if __name__ == "__main__":
    unittest.main()
