"""CPU unit tests for Stage 3 MOBA2Vec v4, SSL losses, Schema v2 compatibility, and D7 suite."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from moba2vec.archetypes import _classify_window_archetype
from moba2vec.baselines_tabular import (
    extract_window_tabular_features,
    fit_eval_lgbm_b4b_vaep,
    fit_eval_lgbm_binary,
    tabular_feature_dim,
)
from moba2vec.config import write_json
from moba2vec.dataset import ShardedMatchStore, WindowArrays
from moba2vec.determinism import seed_everything
from moba2vec.etl import MatchETLResult, ShardedDatasetWriter
from moba2vec.losses import sample_contiguous_block_mask, st_jepa_loss
from moba2vec.model_v4 import (
    MOBA2VecV4,
    MOBA2VecV4Config,
    SupervisedE2EModelV4,
    build_v4_future_delta_target,
    build_v4_state_recon_target,
    get_v4_recon_dim,
)
from moba2vec.schema import (
    COORD_SCALE,
    COORD_SCALE_V2,
    EDGE_CL_DIM,
    GLOBAL_DIM,
    GLOBAL_DIM_V2,
    GLOBAL_EVENT_TAG_MASK_INDICES_V2,
    GLOBAL_INDEX,
    HERO_DIM,
    HERO_DIM_V2,
    HERO_EVENT_TAG_MASK_INDICES_V2,
    HERO_INDEX,
    MAP_DIM_V2,
    MAP_INDEX,
    MAP_TOKEN_TYPES,
    MAP_TYPE_INDEX,
    MAX_MAP_TOKENS_V2,
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    apply_t_swap_window,
    get_schema_dims,
)
from moba2vec.ssl_v4 import (
    CrossWindowSSLDataset,
    V4TrainConfig,
    _V4EvalWindowDataset,
    build_adamw_param_groups,
    build_v4_b1_multiscale_sym,
    dino_prototype_loss,
    dino_teacher_temp,
    extract_v4_window_features,
    future_global_delta_loss,
    koleo_uniformity_loss,
    multi_horizon_causal_jepa_loss,
    signed_diff_alignment_loss,
    train_eval_supervised_e2e_v4,
    train_moba2vec_v4,
    zscored_recon_loss,
)
from moba2vec.train import load_checkpoint_safetensors, save_checkpoint_safetensors

# Import Stage 3 script helpers cleanly for governance & D7 comparator tests.
_SCRIPTS_DIR = str((Path(__file__).resolve().parent.parent / "scripts").resolve())
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import run_v4_experiment as v4_script  # noqa: E402


def _make_synthetic_batch(
    bsz: int = 2,
    win_s: int = 12,
    *,
    schema_version: int = SCHEMA_VERSION_V2,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate rich valid synthetic tensors with all map types (incl. wave_top/mid/bot)."""
    rng = np.random.default_rng(seed)
    h_dim, m_dim, g_dim, k_max = get_schema_dims(schema_version)

    hero_x = rng.normal(0.0, 0.4, size=(bsz, win_s, 10, h_dim)).astype(np.float32)
    hero_x[:, :, :, HERO_INDEX["pos_x"]] = rng.uniform(-0.9, 0.9, size=(bsz, win_s, 10))
    hero_x[:, :, :, HERO_INDEX["pos_y"]] = rng.uniform(-0.9, 0.9, size=(bsz, win_s, 10))
    hero_x[:, :, :, HERO_INDEX["hp_frac"]] = rng.uniform(0.1, 1.0, size=(bsz, win_s, 10))
    hero_x[:, :, :, HERO_INDEX["is_alive"]] = (rng.random((bsz, win_s, 10)) > 0.1).astype(
        np.float32
    )
    hero_x[:, :, :, HERO_INDEX["cl_deaths_1s"]] = (rng.random((bsz, win_s, 10)) > 0.92).astype(
        np.float32
    )

    map_x = np.zeros((bsz, win_s, k_max, m_dim), dtype=np.float32)
    map_mask = np.zeros((bsz, win_s, k_max), dtype=np.bool_)
    denom = float(len(MAP_TOKEN_TYPES) - 1)
    sample_types = [
        MAP_TYPE_INDEX["tower"],
        MAP_TYPE_INDEX["barracks"],
        MAP_TYPE_INDEX["roshan"],
        MAP_TYPE_INDEX["obs_ward"],
        MAP_TYPE_INDEX["wave_top"],
        MAP_TYPE_INDEX["wave_mid"],
        MAP_TYPE_INDEX["wave_bot"],
        MAP_TYPE_INDEX["rune"],
        MAP_TYPE_INDEX["farm_or_ping_centroid"],
    ]
    for b in range(bsz):
        for t in range(win_s):
            # Leave one frame empty on b=1, t=0 to test empty-map safety too!
            if b == 1 and t == 0:
                continue
            for idx, tid in enumerate(sample_types):
                map_mask[b, t, idx] = True
                map_x[b, t, idx, MAP_INDEX["type_id_norm"]] = float(tid) / denom
                map_x[b, t, idx, MAP_INDEX["side"]] = float(rng.choice([-1.0, 0.0, 1.0]))
                map_x[b, t, idx, MAP_INDEX["pos_x"]] = float(rng.uniform(-0.85, 0.85))
                map_x[b, t, idx, MAP_INDEX["pos_y"]] = float(rng.uniform(-0.85, 0.85))
                map_x[b, t, idx, MAP_INDEX["hp_or_density"]] = float(rng.uniform(0.1, 1.0))
                map_x[b, t, idx, MAP_INDEX["is_building"]] = 1.0 if tid in (0, 1, 2, 3) else 0.0
                map_x[b, t, idx, MAP_INDEX["is_roshan"]] = 1.0 if tid == 4 else 0.0
                map_x[b, t, idx, MAP_INDEX["is_ward"]] = 1.0 if tid in (5, 6) else 0.0
                map_x[b, t, idx, MAP_INDEX["is_wave"]] = 1.0 if tid in (7, 8, 9) else 0.0
                map_x[b, t, idx, MAP_INDEX["wave_balance_signed"]] = float(rng.uniform(-1.0, 1.0))

    edges_cl = rng.uniform(0.0, 0.5, size=(bsz, win_s, 10, 10, EDGE_CL_DIM)).astype(np.float32)
    global_x = rng.normal(0.0, 0.4, size=(bsz, win_s, g_dim)).astype(np.float32)
    global_x[:, :, GLOBAL_INDEX["roshan_alive"]] = 1.0
    return (
        torch.from_numpy(hero_x),
        torch.from_numpy(map_x),
        torch.from_numpy(map_mask),
        torch.from_numpy(edges_cl),
        torch.from_numpy(global_x),
    )


def _apply_t_swap_batch(
    hx: torch.Tensor, mx: torch.Tensor, ex: torch.Tensor, gx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h_l, m_l, e_l, g_l = [], [], [], []
    for b in range(hx.shape[0]):
        hs, ms, es, gs = apply_t_swap_window(
            hx[b].numpy(), mx[b].numpy(), ex[b].numpy(), gx[b].numpy()
        )
        h_l.append(torch.from_numpy(hs.astype(np.float32)))
        m_l.append(torch.from_numpy(ms.astype(np.float32)))
        e_l.append(torch.from_numpy(es.astype(np.float32)))
        g_l.append(torch.from_numpy(gs.astype(np.float32)))
    return torch.stack(h_l), torch.stack(m_l), torch.stack(e_l), torch.stack(g_l)


def _build_synthetic_v2_shard_store(
    root: Path,
    match_ids: list[int],
    *,
    num_frames: int = 220,
    seed: int = 123,
) -> ShardedMatchStore:
    rng = np.random.default_rng(seed)
    writer = ShardedDatasetWriter(
        root, shard_size=8, overwrite=True, schema_version=SCHEMA_VERSION_V2
    )
    for mid in match_ids:
        hx = rng.normal(0.0, 0.3, size=(num_frames, 10, HERO_DIM_V2)).astype(np.float16)
        mx = np.zeros((num_frames, MAX_MAP_TOKENS_V2, MAP_DIM_V2), dtype=np.float16)
        mk = np.zeros((num_frames, MAX_MAP_TOKENS_V2), dtype=np.uint8)
        mk[:, :6] = 1
        mx[:, 0, MAP_INDEX["is_building"]] = 1.0
        mx[:, 0, MAP_INDEX["side"]] = -1.0
        mx[:, 0, MAP_INDEX["hp_or_density"]] = 0.8
        mx[:, 1, MAP_INDEX["is_roshan"]] = 1.0
        mx[:, 1, MAP_INDEX["hp_or_density"]] = 1.0
        ex = rng.uniform(0.0, 0.2, size=(num_frames, 10, 10, EDGE_CL_DIM)).astype(np.float16)
        gx = rng.normal(0.0, 0.3, size=(num_frames, GLOBAL_DIM_V2)).astype(np.float16)
        gx[:, GLOBAL_INDEX["roshan_alive"]] = 1.0
        writer.add(
            MatchETLResult(
                match_id=mid,
                quarantined=False,
                quarantine_reason="",
                num_frames=num_frames,
                duration_s=num_frames - 60,
                alignment=None,
                hero_x=hx,
                map_x=mx,
                map_mask=mk,
                edges_cl=ex,
                global_x=gx,
                hero_ids=tuple(range(1, 11)),
                creepdeath_missing_frac=0.0,
                schema_version=SCHEMA_VERSION_V2,
            )
        )
    writer.finalize()
    return ShardedMatchStore(root)


class TestMOBA2VecV4SymmetryAndCausality(unittest.TestCase):
    def test_exact_end_to_end_z2_equivariance_causal_and_bidir(self) -> None:
        seed_everything(0, deterministic_algorithms=False)
        for schema_ver in (SCHEMA_VERSION_V2, SCHEMA_VERSION_V1):
            cfg = MOBA2VecV4Config.tiny(schema_version=schema_ver)
            model = MOBA2VecV4(cfg).eval()
            hx, mx, mk, ex, gx = _make_synthetic_batch(
                bsz=2, win_s=10, schema_version=schema_ver, seed=10 + schema_ver
            )
            hx_s, mx_s, ex_s, gx_s = _apply_t_swap_batch(hx, mx, ex, gx)

            with torch.no_grad():
                for causal in (False, True):
                    out = model(hx, mx, mk, ex, gx, causal=causal)
                    out_s = model(hx_s, mx_s, mk, ex_s, gx_s, causal=causal)

                    err_z_sym = float((out["z_sym"] - out_s["z_sym"]).abs().max().item())
                    err_z_diff = float((out["z_diff"] + out_s["z_diff"]).abs().max().item())
                    err_r_own = float((out_s["r_own"] - out["r_dir"]).abs().max().item())
                    err_r_dir = float((out_s["r_dir"] - out["r_own"]).abs().max().item())

                    self.assertLess(
                        err_z_sym,
                        1e-5,
                        f"schema v{schema_ver} causal={causal} z_sym Z_2 err={err_z_sym}",
                    )
                    self.assertLess(
                        err_z_diff,
                        1e-5,
                        f"schema v{schema_ver} causal={causal} z_diff Z_2 err={err_z_diff}",
                    )
                    self.assertLess(
                        err_r_own,
                        1e-5,
                        f"v{schema_ver} causal={causal} r_own(T(X)) != r_dir(X): {err_r_own}",
                    )
                    self.assertLess(err_r_dir, 1e-5)

                    # Non-trivial odd representation check (z_diff must not be identically zero)
                    self.assertGreater(float(out["z_diff"].abs().max().item()), 1e-3)

    def test_exact_s5_x_s5_permutation_invariance(self) -> None:
        seed_everything(1, deterministic_algorithms=False)
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        model = MOBA2VecV4(cfg).eval()
        hx, mx, mk, ex, gx = _make_synthetic_batch(bsz=2, win_s=10, seed=21)

        perm = torch.tensor([3, 0, 4, 1, 2, 8, 5, 9, 6, 7], dtype=torch.long)
        hx_p = hx[:, :, perm, :]
        ex_p = ex[:, :, perm, :, :][:, :, :, perm, :]

        with torch.no_grad():
            for causal in (False, True):
                out = model(hx, mx, mk, ex, gx, causal=causal)
                out_p = model(hx_p, mx, mk, ex_p, gx, causal=causal)
                self.assertLess(float((out["z_sym"] - out_p["z_sym"]).abs().max().item()), 1e-5)
                self.assertLess(float((out["z_diff"] - out_p["z_diff"]).abs().max().item()), 1e-5)
                self.assertLess(float((out["r_own"] - out_p["r_own"]).abs().max().item()), 1e-5)
                self.assertLess(float((out["r_dir"] - out_p["r_dir"]).abs().max().item()), 1e-5)

            rt = build_v4_state_recon_target(hx, mx, mk, gx)
            rt_p = build_v4_state_recon_target(hx_p, mx, mk, gx)
            self.assertEqual(rt.shape[-1], get_v4_recon_dim(SCHEMA_VERSION_V2))
            self.assertLess(float((rt - rt_p).abs().max().item()), 1e-5)

    def test_exact_online_causality_and_zero_conv1d_boundary_leakage(self) -> None:
        seed_everything(2, deterministic_algorithms=False)
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        model = MOBA2VecV4(cfg).eval()
        hx, mx, mk, ex, gx = _make_synthetic_batch(bsz=2, win_s=14, seed=31)

        # 1. Exact online causality: perturb frames t > t_q
        t_q = 6
        hx_fut = hx.clone()
        mx_fut = mx.clone()
        gx_fut = gx.clone()
        hx_fut[:, t_q + 1 :, :, :] += 5.0
        mx_fut[:, t_q + 1 :, :, :] -= 3.0
        gx_fut[:, t_q + 1 :, :] += 4.0

        with torch.no_grad():
            out_a = model(hx, mx, mk, ex, gx, causal=True)
            out_b = model(hx_fut, mx_fut, mk, ex, gx_fut, causal=True)
            leak_sym = float(
                (out_a["u_sym"][:, : t_q + 1] - out_b["u_sym"][:, : t_q + 1]).abs().max().item()
            )
            leak_diff = float(
                (out_a["u_diff"][:, : t_q + 1] - out_b["u_diff"][:, : t_q + 1]).abs().max().item()
            )
            self.assertEqual(leak_sym, 0.0)
            self.assertEqual(leak_diff, 0.0)

        # 2. Exact zero Conv1d boundary leakage when masked frames are perturbed
        mask = torch.zeros((2, 14), dtype=torch.bool)
        mask[:, 4:9] = True  # masked contiguous block
        visible = ~mask

        with torch.no_grad():
            f_s, f_d, _, _ = model.encode_frames(hx, mx, mk, ex, gx)
            f_s_pert = f_s.clone()
            f_d_pert = f_d.clone()
            f_s_pert[mask] = 999.0
            f_d_pert[mask] = -999.0

            us_a, ud_a = model.segment_encoder.encode_sequence(
                f_s, f_d, causal=False, visible_mask=visible
            )
            us_b, ud_b = model.segment_encoder.encode_sequence(
                f_s_pert, f_d_pert, causal=False, visible_mask=visible
            )
            self.assertEqual(float((us_a - us_b).abs().max().item()), 0.0)
            self.assertEqual(float((ud_a - ud_b).abs().max().item()), 0.0)


class TestMOBA2VecV4SSLAndSupervised(unittest.TestCase):
    def test_v4_losses_gradients_overfit_and_safetensors_roundtrip(self) -> None:
        seed_everything(7, deterministic_algorithms=False)
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "shards"
            store = _build_synthetic_v2_shard_store(shard_dir, [101, 102, 103, 104], num_frames=160)

            cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
            model = MOBA2VecV4(cfg)
            target = copy.deepcopy(model).eval()
            for p in target.parameters():
                p.requires_grad_(False)

            ds = CrossWindowSSLDataset(
                store,
                [101, 102],
                window_s=12,
                segments_per_match=3,
                horizons_s=(10, 30, 60),
                seed=5,
            )
            ds.set_epoch(0)
            item0 = ds[0]
            # Verify deterministic epoch seeding
            ds_copy = CrossWindowSSLDataset(
                store,
                [101, 102],
                window_s=12,
                segments_per_match=3,
                horizons_s=(10, 30, 60),
                seed=5,
            )
            ds_copy.set_epoch(0)
            self.assertTrue(torch.equal(item0["start_frame"], ds_copy[0]["start_frame"]))

            v_c = item0["v_clean"]
            v_a = item0["v_aug"]
            v_f = item0["v_fut"]
            f_valid = item0["fut_valid"]
            assert isinstance(v_c, dict) and isinstance(v_a, dict) and isinstance(v_f, dict)
            assert isinstance(f_valid, torch.Tensor)
            h1, m1, mk1, e1, g1 = (
                v_c["hero_x"],
                v_c["map_x"],
                v_c["map_mask"],
                v_c["edges_cl"],
                v_c["global_x"],
            )
            h2, m2, mk2, e2, g2 = (
                v_a["hero_x"],
                v_a["map_x"],
                v_a["map_mask"],
                v_a["edges_cl"],
                v_a["global_x"],
            )
            fh, fm, fmk, fe, fg = (
                v_f["hero_x"],
                v_f["map_x"],
                v_f["map_mask"],
                v_f["edges_cl"],
                v_f["global_x"],
            )

            # KoLeo gradient non-zero check
            z_probe = torch.randn(6, 32, requires_grad=True)
            k_loss = koleo_uniformity_loss(z_probe)
            k_loss.backward()
            assert z_probe.grad is not None
            self.assertTrue(torch.isfinite(z_probe.grad).all())
            self.assertGreater(float(z_probe.grad.abs().sum().item()), 0.0)

            # DINO center update check
            old_center = target.dino_head.get_buffer("center").clone()
            target.dino_head.update_center(torch.ones(4, cfg.n_prototypes), momentum=0.9)
            self.assertGreater(
                float((target.dino_head.get_buffer("center") - old_center).abs().max().item()), 0.05
            )

            # 5-step 1-batch overfit + 100% parameter gradient coverage
            opt = torch.optim.AdamW(build_adamw_param_groups(model, 0.01), lr=2e-3)
            r_mean = torch.zeros(cfg.effective_recon_dim)
            r_std = torch.ones(cfg.effective_recon_dim)
            f_mean = torch.zeros(cfg.future_delta_dim)
            f_std = torch.ones(cfg.future_delta_dim)
            n_h = len(cfg.horizons_s)
            bsz, win_s = h1.shape[0], h1.shape[1]
            h_idx = torch.arange(n_h, dtype=torch.long).unsqueeze(0).expand(bsz, n_h)
            mask = sample_contiguous_block_mask(bsz, win_s, mask_ratio=0.45, suffix_prob=0.5)

            losses_seen: list[float] = []
            for step in range(5):
                opt.zero_grad(set_to_none=True)
                f_s1, f_d1, _, _ = model.encode_frames(h1, m1, mk1, e1, g1)
                z_s1, z_d1, _, _ = model.segment_encoder(f_s1, f_d1, causal=False)
                z_sc, z_dc, _, _ = model.segment_encoder(f_s1, f_d1, causal=True)
                z_ctx = torch.cat([z_sc, z_dc], dim=-1)
                _, _, us_c, ud_c = model.segment_encoder(
                    f_s1, f_d1, causal=False, visible_mask=~mask
                )
                seq_ctx = torch.cat([us_c, ud_c], dim=-1)
                out2 = model(h2, m2, mk2, e2, g2, causal=False)

                with torch.no_grad():
                    t1 = target(h1, m1, mk1, e1, g1, causal=False)
                    t2 = target(h2, m2, mk2, e2, g2, causal=False)
                    td1 = target.dino_head(t1["z_sym"])
                    td2 = target.dino_head(t2["z_sym"])
                    ft = target(
                        fh.reshape(bsz * n_h, win_s, 10, fh.shape[-1]),
                        fm.reshape(bsz * n_h, win_s, fm.shape[3], fm.shape[-1]),
                        fmk.reshape(bsz * n_h, win_s, fmk.shape[-1]),
                        fe.reshape(bsz * n_h, win_s, 10, 10, fe.shape[-1]),
                        fg.reshape(bsz * n_h, win_s, fg.shape[-1]),
                        causal=False,
                    )
                    ts = ft["z_sym"].reshape(bsz, n_h, -1)
                    td = ft["z_diff"].reshape(bsz, n_h, -1)

                z_ctx_h = z_ctx.unsqueeze(1).expand(bsz, n_h, -1)
                ps, pd = model.cw_jepa_predictor(z_ctx_h, h_idx)
                l_cw = multi_horizon_causal_jepa_loss(ps, pd, ts, td, f_valid)
                pred_seq = model.ww_jepa_predictor(seq_ctx, mask)
                l_ww = st_jepa_loss(pred_seq, t1["seq_full"], mask)
                l_rec = zscored_recon_loss(
                    model.state_recon_head(pred_seq),
                    build_v4_state_recon_target(h1, m1, mk1, g1),
                    mask,
                    r_mean,
                    r_std,
                )
                l_fd = future_global_delta_loss(
                    model.future_delta_head(z_ctx_h, h_idx),
                    build_v4_future_delta_target(g1[:, -1, :], fh, fg),
                    f_valid,
                    f_mean,
                    f_std,
                )
                l_dino, _ = dino_prototype_loss(
                    model.dino_head(z_s1),
                    model.dino_head(out2["z_sym"]),
                    td1,
                    td2,
                    target.dino_head.get_buffer("center"),
                )
                l_ko = koleo_uniformity_loss(z_s1) + koleo_uniformity_loss(
                    torch.cat([z_s1, z_d1], dim=-1)
                )
                total = l_cw + l_ww + l_rec + l_fd + l_dino + 0.1 * l_ko
                total.backward()

                if step == 0:
                    # 100% of trainable parameters receive finite gradients!
                    for name, param in model.named_parameters():
                        if param.requires_grad:
                            self.assertIsNotNone(param.grad, f"Missing grad on {name}")
                            assert param.grad is not None
                            self.assertTrue(
                                torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
                            )
                opt.step()
                losses_seen.append(float(total.item()))

            self.assertLess(losses_seen[-1], losses_seen[0])

            # Train loop + immutable safetensors bitwise round-trip + feature extractor smoke
            ckpt_dir = Path(tmp) / "ckpts"
            t_cfg = V4TrainConfig(
                epochs=1,
                batch_matches=2,
                segments_per_match=2,
                window_s=12,
                stat_sample_matches=2,
                stat_windows_per_match=2,
                use_amp_bf16=False,
                seed=3,
            )
            hist = train_moba2vec_v4(
                model,
                store,
                [101, 102],
                [103, 104],
                t_cfg,
                device=torch.device("cpu"),
                checkpoint_dir=ckpt_dir,
            )
            self.assertEqual(len(hist), 1)
            self.assertTrue((ckpt_dir / "stage1_online.safetensors").exists())
            self.assertTrue((ckpt_dir / "stage1_ema_target.safetensors").exists())

            reloaded = MOBA2VecV4(cfg)
            load_checkpoint_safetensors(
                reloaded, ckpt_dir / "stage1_online.safetensors", torch.device("cpu")
            )
            for k, v in model.state_dict().items():
                self.assertTrue(
                    torch.equal(v.cpu(), reloaded.state_dict()[k].cpu()), f"Mismatch {k}"
                )

            with self.assertRaises(FileExistsError):
                save_checkpoint_safetensors(model, ckpt_dir / "stage1_online.safetensors")

            feats = extract_v4_window_features(
                reloaded,
                store,
                [(103, 60), (104, 70)],
                window_s=12,
                device=torch.device("cpu"),
                causal=True,
                return_sequences=True,
            )
            self.assertEqual(feats.z_sym.shape, (2, cfg.d_seg_sym))
            self.assertEqual(feats.r_own_mean.shape, (2, cfg.d_frame))
            assert feats.seq_u is not None and feats.frame_f is not None
            self.assertEqual(feats.seq_u.shape, (2, 12, cfg.d_seg))
            self.assertEqual(feats.frame_f.shape, (2, 12, 2 * cfg.d_frame))

    def test_supervised_e2e_v4_forward_backward_and_train_eval(self) -> None:
        seed_everything(9, deterministic_algorithms=False)
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        net = SupervisedE2EModelV4(cfg, num_binary_targets=8, predict_continuous=True)
        hx, mx, mk, ex, gx = _make_synthetic_batch(bsz=2, win_s=10, seed=9)
        logits, reg = net(hx, mx, mk, ex, gx)
        self.assertEqual(logits.shape, (2, 8))
        assert reg is not None
        self.assertEqual(reg.shape, (2,))
        (logits.pow(2).mean() + reg.pow(2).mean()).backward()
        bidir_only = (
            "conv_sym_bidir",
            "conv_diff_bidir",
            "pool_queries",
            "pool_k_proj",
            "pool_out_",
        )
        for name, p in net.named_parameters():
            if any(tok in name for tok in bidir_only):
                continue
            self.assertIsNotNone(p.grad, f"Missing grad on SupervisedE2E {name}")
            assert p.grad is not None
            self.assertTrue(
                torch.isfinite(p.grad).all(), f"Non-finite grad on SupervisedE2E {name}"
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _build_synthetic_v2_shard_store(
                Path(tmp) / "shards", [201, 202, 203, 204], num_frames=120
            )
            items = [(201, 60), (201, 70), (202, 60), (202, 70)]
            y_bin = np.array([0, 1, 1, 0], dtype=np.int64)
            s_tr = ["s1", "s1", "s2", "s2"]
            preds: dict[str, np.ndarray] = {}
            res = train_eval_supervised_e2e_v4(
                cfg,
                store,
                items,
                y_bin,
                s_tr,
                [(203, 60), (203, 70)],
                np.array([0, 1], dtype=np.int64),
                [(204, 60), (204, 70)],
                np.array([1, 0], dtype=np.int64),
                ["s4", "s4"],
                window_s=10,
                epochs=1,
                batch_size=2,
                lr_grid=(1e-3,),
                use_amp_bf16=False,
                device=torch.device("cpu"),
                bootstrap_resamples=20,
                out_preds=preds,
            )
            self.assertIn("log_loss", res)
            self.assertEqual(preds["eval_probs"].shape, (2,))


class TestSchemaV2CompatibilityAndD7(unittest.TestCase):
    def test_archetypes_v1_v2_physical_distance_parity(self) -> None:
        # Test exact boundary at Roshan distance (0.35 * 8192 = 2867.2 raw units):
        # 2700 raw units -> inside (0.3296 in v1, 0.28125 in v2); 3000 raw units -> outside!
        for raw_dist, expected in ((2700.0, "roshan_contest"), (3000.0, "neutral")):
            results: list[str] = []
            for sv, c_scale in (
                (SCHEMA_VERSION_V1, COORD_SCALE),
                (SCHEMA_VERSION_V2, COORD_SCALE_V2),
            ):
                h_dim, m_dim, g_dim, k_max = get_schema_dims(sv)
                hw = np.zeros((30, 10, h_dim), dtype=np.float32)
                mw = np.zeros((30, k_max, m_dim), dtype=np.float32)
                mk = np.zeros((30, k_max), dtype=np.uint8)
                gw = np.zeros((30, g_dim), dtype=np.float32)

                # Roshan at raw offset (0, 0), HP drops 1.0 -> 0.5
                gw[:, GLOBAL_INDEX["roshan_alive"]] = 1.0
                gw[:15, GLOBAL_INDEX["roshan_hp_frac"]] = 1.0
                gw[15:, GLOBAL_INDEX["roshan_hp_frac"]] = 0.5
                mk[:, 0] = 1
                mw[:, 0, MAP_INDEX["is_roshan"]] = 1.0
                mw[:, 0, MAP_INDEX["pos_x"]] = 0.0
                mw[:, 0, MAP_INDEX["pos_y"]] = 0.0

                # Place 5 heroes at exact raw_dist along +x
                hw[:, :5, HERO_INDEX["pos_x"]] = raw_dist / c_scale
                hw[:, 5:, HERO_INDEX["pos_x"]] = 5000.0 / c_scale
                results.append(_classify_window_archetype(hw, mw, mk, gw, start_game_s=1200))

            self.assertEqual(results[0], expected)
            self.assertEqual(results[1], expected)

        # Also test High-Ground Siege dist_enemy_base parity (threshold 0.30 * 8192 = 2457.6 raw)
        for raw_base_d, expected in ((2300.0, "high_ground_siege"), (2600.0, "neutral")):
            results = []
            for sv, c_scale in (
                (SCHEMA_VERSION_V1, COORD_SCALE),
                (SCHEMA_VERSION_V2, COORD_SCALE_V2),
            ):
                h_dim, m_dim, g_dim, k_max = get_schema_dims(sv)
                hw = np.zeros((30, 10, h_dim), dtype=np.float32)
                mw = np.zeros((30, k_max, m_dim), dtype=np.float32)
                mk = np.zeros((30, k_max), dtype=np.uint8)
                gw = np.zeros((30, g_dim), dtype=np.float32)
                hw[:5, :3, HERO_INDEX["cl_dmg_dealt_buildings"]] = 1.0
                hw[:, :3, HERO_INDEX["dist_enemy_base"]] = raw_base_d / c_scale
                hw[:, 3:, HERO_INDEX["dist_enemy_base"]] = 1.5
                results.append(_classify_window_archetype(hw, mw, mk, gw, start_game_s=1500))
            self.assertEqual(results[0], expected)
            self.assertEqual(results[1], expected)

    def test_baselines_tabular_v2_and_lgbm_reg_smoke(self) -> None:
        self.assertEqual(tabular_feature_dim(), 3 * GLOBAL_DIM + 3 * HERO_DIM + 3)
        self.assertEqual(tabular_feature_dim(SCHEMA_VERSION_V1), 267)
        self.assertEqual(
            tabular_feature_dim(SCHEMA_VERSION_V2), 3 * GLOBAL_DIM_V2 + 3 * HERO_DIM_V2 + 3
        )
        self.assertEqual(tabular_feature_dim(SCHEMA_VERSION_V2), 339)

        rng = np.random.default_rng(11)
        win_v2 = WindowArrays(
            hero_x=rng.normal(0.0, 0.5, size=(10, 10, HERO_DIM_V2)).astype(np.float32),
            map_x=np.zeros((10, MAX_MAP_TOKENS_V2, MAP_DIM_V2), dtype=np.float32),
            map_mask=np.ones((10, MAX_MAP_TOKENS_V2), dtype=np.bool_),
            edges_cl=np.zeros((10, 10, 10, EDGE_CL_DIM), dtype=np.float32),
            global_x=rng.normal(0.0, 0.5, size=(10, GLOBAL_DIM_V2)).astype(np.float32),
        )
        feat_v2 = extract_window_tabular_features(win_v2)
        self.assertEqual(feat_v2.shape, (339,))
        # Last entry = active_map_mean / 80.0 == 1.0 when all 80 map tokens are active
        self.assertAlmostEqual(float(feat_v2[-1]), 1.0, places=5)

        # LightGBM-Reg binary + B4b smoke test
        n_tr, n_va, n_ev, d = 60, 20, 20, 16
        x_tr = rng.normal(0.0, 1.0, size=(n_tr, d)).astype(np.float32)
        y_tr = (x_tr[:, 0] > 0.0).astype(np.int64)
        x_va = rng.normal(0.0, 1.0, size=(n_va, d)).astype(np.float32)
        y_va = (x_va[:, 0] > 0.0).astype(np.int64)
        x_ev = rng.normal(0.0, 1.0, size=(n_ev, d)).astype(np.float32)
        y_ev = (x_ev[:, 0] > 0.0).astype(np.int64)
        s_tr = [f"s{i // 5}" for i in range(n_tr)]
        s_ev = [f"e{i // 5}" for i in range(n_ev)]

        preds: dict[str, np.ndarray] = {}
        res_bin = fit_eval_lgbm_binary(
            x_tr,
            y_tr,
            s_tr,
            x_va,
            y_va,
            x_ev,
            y_ev,
            s_ev,
            n_estimators=15,
            bootstrap_resamples=20,
            regularized=True,
            out_preds=preds,
        )
        self.assertTrue(bool(res_bin["regularized"]))
        self.assertIn("best_reg_lambda", res_bin)
        self.assertEqual(preds["eval_probs"].shape, (n_ev,))

        y_obj_tr = np.tile(y_tr[:, None], (1, 8))
        y_obj_va = np.tile(y_va[:, None], (1, 8))
        y_obj_ev = np.tile(y_ev[:, None], (1, 8))
        y_nw_tr = x_tr[:, 0].astype(np.float32)
        y_nw_va = x_va[:, 0].astype(np.float32)
        y_nw_ev = x_ev[:, 0].astype(np.float32)
        b4b_preds: dict[str, np.ndarray] = {}
        res_b4b = fit_eval_lgbm_b4b_vaep(
            x_tr,
            y_obj_tr,
            y_nw_tr,
            s_tr,
            x_va,
            y_obj_va,
            y_nw_va,
            x_ev,
            y_obj_ev,
            y_nw_ev,
            s_ev,
            n_estimators=15,
            bootstrap_resamples=20,
            regularized=True,
            out_preds=b4b_preds,
        )
        self.assertTrue(bool(res_b4b["regularized"]))
        self.assertEqual(b4b_preds["eval_obj_probs"].shape, (n_ev, 8))
        self.assertEqual(b4b_preds["eval_nw_pred"].shape, (n_ev,))

    def test_stage3_governance_guards_series_filter_and_compare_d7(self) -> None:
        # Governance rejects test and Patch 7.41 / non-7.40 profiles
        v4_script.enforce_stage3_governance("split_b_cross_patch", "full_740_v2", "val")
        v4_script.enforce_stage3_governance("split_b_cross_patch", "pro_740_v2", "val")
        with self.assertRaises(PermissionError):
            v4_script.enforce_stage3_governance("split_b_cross_patch", "full_740_v2", "test")
        with self.assertRaises(ValueError):
            v4_script.enforce_stage3_governance("split_a_chronological", "full_740_v2", "val")
        with self.assertRaises(ValueError):
            v4_script.enforce_stage3_governance("split_b_cross_patch", "pro_v1_v2", "val")

        # Series collision filter on dev_train_excluded
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = _build_synthetic_v2_shard_store(
                root / "shards", [1, 2, 3, 4, 5], num_frames=100
            )
            manifest_path = root / "splits_manifest.json"
            write_json(
                manifest_path,
                {
                    "splits": {
                        "split_b_cross_patch": {
                            "train": [
                                {
                                    "match_id": 1,
                                    "series_group_id": "s_tr_1",
                                    "major_patch": "7.40",
                                    "league_id": 19269,
                                    "league_tier": "tier1_lan",
                                    "start_time_utc": "2026-01-01 00:00:00",
                                    "duration_s": 2000,
                                    "radiant_win": True,
                                },
                                {
                                    "match_id": 2,
                                    "series_group_id": "s_tr_2",
                                    "major_patch": "7.40",
                                    "league_id": 16251,
                                    "league_tier": "open_national_qualifier",
                                    "start_time_utc": "2026-01-02 00:00:00",
                                    "duration_s": 2000,
                                    "radiant_win": False,
                                },
                            ],
                            "val": [
                                {
                                    "match_id": 3,
                                    "series_group_id": "s_val_shared",
                                    "major_patch": "7.40",
                                    "league_id": 19269,
                                    "league_tier": "tier1_lan",
                                    "start_time_utc": "2026-02-01 00:00:00",
                                    "duration_s": 2000,
                                    "radiant_win": True,
                                }
                            ],
                            "test": [
                                {
                                    "match_id": 999,
                                    "series_group_id": "s_test_1",
                                    "major_patch": "7.41",
                                    "league_id": 19269,
                                    "league_tier": "tier1_lan",
                                    "start_time_utc": "2026-04-01 00:00:00",
                                    "duration_s": 2000,
                                    "radiant_win": True,
                                }
                            ],
                        },
                        "split_c1_excluded_ssl": {
                            "dev_train_excluded": [
                                {
                                    "match_id": 4,
                                    "series_group_id": "s_excl_clean",
                                    "major_patch": "7.40",
                                },
                                {
                                    "match_id": 5,
                                    "series_group_id": "s_val_shared",  # collision -> must filter!
                                    "major_patch": "7.40",
                                },
                            ]
                        },
                    }
                },
            )
            pro_ids, pro_cnt = v4_script.select_v4_ssl_train_match_ids(
                manifest_path, store, "v4_pro"
            )
            self.assertEqual(pro_ids, [1])
            self.assertEqual(pro_cnt["core_pro_train"], 1)

            full_ids, full_cnt = v4_script.select_v4_ssl_train_match_ids(
                manifest_path, store, "v4_full740"
            )
            self.assertEqual(full_ids, [1, 2, 4])
            self.assertEqual(full_cnt["dropped_series_collisions"], 1)

            # D7 Holm-Bonferroni comparator test
            s_ids = np.array([f"series_{i:02d}" for i in range(25)], dtype=np.str_)
            base_dir = root / "base"
            cand_dir = root / "cand"
            v4_script.save_series_scores(
                base_dir / "series_scores.npz",
                {
                    "b1_masked_map": (s_ids, np.full(25, 0.15, dtype=np.float64)),
                    "b4a_100_nll": (s_ids, np.full(25, 0.48, dtype=np.float64)),
                },
            )
            v4_script.save_series_scores(
                cand_dir / "series_scores.npz",
                {
                    "b1_masked_map": (s_ids, np.full(25, 0.22, dtype=np.float64)),  # huge real gain
                    "b4a_100_nll": (s_ids, np.full(25, 0.48, dtype=np.float64)),  # exact tie
                },
            )
            d7 = v4_script.run_compare_d7(
                base_dir, [cand_dir], num_permutations=500, alpha=0.05, seed=0
            )
            self.assertEqual(d7["num_hypotheses"], 2)
            self.assertEqual(d7["num_rejected"], 1)
            comps = {row["metric"]: row for row in d7["comparisons"]}
            self.assertTrue(bool(comps["b1_masked_map"]["reject_h0"]))
            self.assertFalse(bool(comps["b4a_100_nll"]["reject_h0"]))
            self.assertAlmostEqual(float(comps["b1_masked_map"]["delta"]), 0.07, places=6)


class TestAuditRound1RegressionsV4(unittest.TestCase):
    def test_exact_symmetric_frame_zero_nan_grad_and_grad_checkpointing_parity(self) -> None:
        """BLOCKER-1 & BLOCKER-2: X == T_swap(X) (raw_diff == 0) has 0 NaN grads + ckpt parity."""
        seed_everything(101, deterministic_algorithms=False)
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        model_ref = MOBA2VecV4(cfg).train()
        model_ckpt = copy.deepcopy(model_ref).train()
        model_ckpt.set_grad_checkpointing(True)

        # Build an exact T_180-symmetric input X_sym = 0.5 * (X + T_swap(X)) where raw_diff == 0!
        hx, mx, mk, ex, gx = _make_synthetic_batch(bsz=2, win_s=8, seed=77)
        hx_s, mx_s, ex_s, gx_s = _apply_t_swap_batch(hx, mx, ex, gx)
        hx_sym = 0.5 * (hx + hx_s)
        ex_sym = 0.5 * (ex + ex_s)
        gx_sym = 0.5 * (gx + gx_s)
        # Zero map tokens for exact map symmetry as well (tests empty-map + raw_diff==0 together!)
        mx_sym = torch.zeros_like(mx)
        mk_sym = torch.zeros_like(mk)

        out_ref = model_ref(hx_sym, mx_sym, mk_sym, ex_sym, gx_sym, causal=False)
        self.assertLess(float(out_ref["z_diff"].abs().max().item()), 1e-5)
        loss_ref = out_ref["z_sym"].pow(2).mean() + out_ref["z_diff"].pow(2).mean()
        loss_ref.backward()

        for name, p in model_ref.named_parameters():
            if p.grad is not None:
                self.assertTrue(
                    torch.isfinite(p.grad).all(), f"NaN/Inf grad on symmetric frame for {name}"
                )

        # Also verify exact bit-for-bit zero input (literal raw_diff == 0.0) has 0 NaN grads!
        model_ref.zero_grad(set_to_none=True)
        out_zero = model_ref(
            torch.zeros_like(hx),
            torch.zeros_like(mx),
            torch.zeros_like(mk),
            torch.zeros_like(ex),
            torch.zeros_like(gx),
            causal=False,
        )
        self.assertLess(float(out_zero["z_diff"].abs().max().item()), 1e-6)
        (out_zero["z_sym"].pow(2).mean() + out_zero["z_diff"].pow(2).mean()).backward()
        for name, p in model_ref.named_parameters():
            if p.grad is not None:
                self.assertTrue(
                    torch.isfinite(p.grad).all(), f"NaN/Inf grad on all-zero frame for {name}"
                )

        # Now verify grad_checkpointing=True matches grad_checkpointing=False on non-symmetric batch
        model_ref.zero_grad(set_to_none=True)
        model_ckpt.zero_grad(set_to_none=True)
        out_a = model_ref(hx, mx, mk, ex, gx, causal=False)
        out_b = model_ckpt(hx, mx, mk, ex, gx, causal=False)
        self.assertLess(float((out_a["z_full"] - out_b["z_full"]).abs().max().item()), 1e-5)

        (out_a["z_full"].pow(2).mean()).backward()
        (out_b["z_full"].pow(2).mean()).backward()
        for (na, pa), (_, pb) in zip(
            model_ref.named_parameters(), model_ckpt.named_parameters(), strict=True
        ):
            if pa.grad is not None:
                assert pb.grad is not None
                self.assertTrue(torch.isfinite(pb.grad).all(), f"Non-finite ckpt grad on {na}")
                self.assertLess(
                    float((pa.grad - pb.grad).abs().max().item()),
                    1e-5,
                    f"grad_checkpointing mismatch on {na}",
                )

    def test_b1_multiscale_sym_invariance_and_v2_event_tag_masking(self) -> None:
        """MAJOR-8: build_v4_b1_multiscale_sym exact T_180 invariance in Full & Event-Tag-Masked."""
        seed_everything(102, deterministic_algorithms=False)
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        model = MOBA2VecV4(cfg).eval()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Construct a pair of matches: match 301 (orig) and match 302 (exact T_swap of 301)
            rng = np.random.default_rng(55)
            nf = 80
            hx = rng.normal(0.0, 0.4, size=(nf, 10, HERO_DIM_V2)).astype(np.float32)
            hx[:, :, list(HERO_EVENT_TAG_MASK_INDICES_V2)] = 1.5
            mx = np.zeros((nf, MAX_MAP_TOKENS_V2, MAP_DIM_V2), dtype=np.float32)
            mk = np.zeros((nf, MAX_MAP_TOKENS_V2), dtype=np.uint8)
            mk[:, :4] = 1
            mx[:, 0, MAP_INDEX["is_building"]] = 1.0
            mx[:, 0, MAP_INDEX["hp_or_density"]] = 0.75
            mx[:, 0, MAP_INDEX["side"]] = -1.0
            mx[:, 1, MAP_INDEX["is_roshan"]] = 1.0
            mx[:, 1, MAP_INDEX["hp_or_density"]] = 0.90
            mx[:, 2, MAP_INDEX["is_wave"]] = 1.0
            mx[:, 2, MAP_INDEX["type_id_norm"]] = float(MAP_TYPE_INDEX["wave_top"]) / 11.0
            mx[:, 3, MAP_INDEX["is_ward"]] = 1.0
            mx[:, 3, MAP_INDEX["hp_or_density"]] = 0.50
            ex = rng.uniform(0.0, 0.3, size=(nf, 10, 10, EDGE_CL_DIM)).astype(np.float32)
            gx = rng.normal(0.0, 0.4, size=(nf, GLOBAL_DIM_V2)).astype(np.float32)
            gx[:, list(GLOBAL_EVENT_TAG_MASK_INDICES_V2)] = 1.25

            hx_sw, mx_sw, ex_sw, gx_sw = apply_t_swap_window(hx, mx, ex, gx)
            writer = ShardedDatasetWriter(
                root / "shards", shard_size=8, overwrite=True, schema_version=SCHEMA_VERSION_V2
            )
            for mid, h_a, m_a, e_a, g_a in (
                (301, hx, mx, ex, gx),
                (302, hx_sw, mx_sw, ex_sw, gx_sw),
            ):
                writer.add(
                    MatchETLResult(
                        match_id=mid,
                        quarantined=False,
                        quarantine_reason="",
                        num_frames=nf,
                        duration_s=nf - 60,
                        alignment=None,
                        hero_x=h_a.astype(np.float16),
                        map_x=m_a.astype(np.float16),
                        map_mask=mk,
                        edges_cl=e_a.astype(np.float16),
                        global_x=g_a.astype(np.float16),
                        hero_ids=tuple(range(1, 11)),
                        creepdeath_missing_frac=0.0,
                        schema_version=SCHEMA_VERSION_V2,
                    )
                )
            writer.finalize()
            store = ShardedMatchStore(root / "shards")

            # Verify _V4EvalWindowDataset(mask_event_tags=True) zeroes all Schema v2 event-tag cols
            ds_masked = _V4EvalWindowDataset(store, [(301, 20)], window_s=12, mask_event_tags=True)
            sample = ds_masked[0]
            self.assertEqual(
                float(
                    sample["hero_x"][:, :, list(HERO_EVENT_TAG_MASK_INDICES_V2)].abs().max().item()
                ),
                0.0,
            )
            self.assertEqual(
                float(
                    sample["global_x"][:, list(GLOBAL_EVENT_TAG_MASK_INDICES_V2)].abs().max().item()
                ),
                0.0,
            )
            # Building & Roshan HP zeroed, while ward hp_or_density stays untouched
            self.assertEqual(
                float(sample["map_x"][:, 0, MAP_INDEX["hp_or_density"]].abs().max().item()), 0.0
            )
            self.assertEqual(
                float(sample["map_x"][:, 1, MAP_INDEX["hp_or_density"]].abs().max().item()), 0.0
            )
            self.assertGreater(
                float(sample["map_x"][:, 3, MAP_INDEX["hp_or_density"]].abs().max().item()), 0.1
            )

            # Verify build_v4_b1_multiscale_sym is exact T_180 invariant in BOTH modes
            for mask_tags in (False, True):
                feats = extract_v4_window_features(
                    model,
                    store,
                    [(301, 20), (302, 20)],
                    window_s=12,
                    device=torch.device("cpu"),
                    causal=False,
                    mask_event_tags=mask_tags,
                )
                ms = build_v4_b1_multiscale_sym(feats)
                err = float(np.max(np.abs(ms[0] - ms[1])))
                self.assertLess(err, 1e-4, f"mask_event_tags={mask_tags} T_180 err={err}")

    def test_cross_window_dataset_disjointness_orientation_and_signed_diff_loss(self) -> None:
        """MAJOR-1 & MAJOR-8: future disjointness, same_orientation & signed_diff_alignment_loss."""
        with tempfile.TemporaryDirectory() as tmp:
            store = _build_synthetic_v2_shard_store(
                Path(tmp) / "shards", [401], num_frames=220, seed=401
            )
            horizons = (10, 30, 60)
            win_s = 20
            ds = CrossWindowSSLDataset(
                store,
                [401],
                window_s=win_s,
                segments_per_match=6,
                horizons_s=horizons,
                enable_t_swap=True,
                seed=17,
            )
            ds.set_epoch(0)
            item = ds[0]
            starts = item["start_frame"]
            f_starts = item["fut_starts"]
            f_valid = item["fut_valid"]
            same_ori = item["same_orientation"]
            assert isinstance(starts, torch.Tensor)
            assert isinstance(f_starts, torch.Tensor)
            assert isinstance(f_valid, torch.Tensor)
            assert isinstance(same_ori, torch.Tensor)

            self.assertTrue(bool(((same_ori == 1.0) | (same_ori == -1.0)).all().item()))
            for s_i in range(starts.shape[0]):
                for h_i, delta in enumerate(horizons):
                    if bool(f_valid[s_i, h_i].item()):
                        self.assertEqual(
                            int(f_starts[s_i, h_i].item()),
                            int(starts[s_i].item()) + win_s + delta,
                        )
                    else:
                        self.assertEqual(int(f_starts[s_i, h_i].item()), -1)

            # Verify signed_diff_alignment_loss respects exact Z_2 sign flip & warmup schedule
            z_d1 = torch.randn(4, 32, requires_grad=True)
            z_d2 = torch.randn(4, 32, requires_grad=True)
            t_d1 = torch.randn(4, 32)
            t_d2 = torch.randn(4, 32)
            ori = torch.tensor([1.0, -1.0, 1.0, -1.0])
            loss_a = signed_diff_alignment_loss(z_d1, z_d2, t_d1, t_d2, ori)
            loss_b = signed_diff_alignment_loss(z_d1, -z_d2, t_d1, -t_d2, -ori)
            self.assertAlmostEqual(float(loss_a.item()), float(loss_b.item()), places=6)
            loss_a.backward()
            assert z_d1.grad is not None and z_d2.grad is not None
            self.assertGreater(float(z_d1.grad.abs().sum().item()), 0.0)

            self.assertAlmostEqual(dino_teacher_temp(0, 4, 0.07, 0.04), 0.07, places=6)
            self.assertAlmostEqual(dino_teacher_temp(3, 4, 0.07, 0.04), 0.04, places=6)
            self.assertAlmostEqual(dino_teacher_temp(10, 4, 0.07, 0.04), 0.04, places=6)

    def test_supervised_e2e_v4_exact_online_causality(self) -> None:
        """MAJOR-8: SupervisedE2EModelV4 has exact 0.0 sensitivity to future frames t > t_q."""
        seed_everything(103, deterministic_algorithms=False)
        cfg = MOBA2VecV4Config.tiny(schema_version=SCHEMA_VERSION_V2)
        net = SupervisedE2EModelV4(cfg, num_binary_targets=8, predict_continuous=True).eval()
        hx, mx, mk, ex, gx = _make_synthetic_batch(bsz=2, win_s=12, seed=88)

        # Prefix up to t_q = 6: compare full-length prefix frames vs perturbed tail
        t_q = 6
        hx_p = hx[:, : t_q + 1]
        mx_p = mx[:, : t_q + 1]
        mk_p = mk[:, : t_q + 1]
        ex_p = ex[:, : t_q + 1]
        gx_p = gx[:, : t_q + 1]

        hx_fut = hx.clone()
        gx_fut = gx.clone()
        hx_fut[:, t_q + 1 :] += 7.5
        gx_fut[:, t_q + 1 :] -= 4.0

        with torch.no_grad():
            f_s_a, f_d_a, _, _ = net.frame_encoder.forward_with_teams(
                hx.reshape(-1, 10, cfg.hero_dim),
                mx.reshape(-1, mx.shape[2], cfg.map_dim),
                mk.reshape(-1, mk.shape[2]),
                ex.reshape(-1, 10, 10, EDGE_CL_DIM),
                gx.reshape(-1, cfg.global_dim),
            )
            us_a, ud_a = net.segment_encoder.encode_sequence(
                f_s_a.reshape(2, 12, cfg.d_frame),
                f_d_a.reshape(2, 12, cfg.d_frame),
                causal=True,
            )
            f_s_b, f_d_b, _, _ = net.frame_encoder.forward_with_teams(
                hx_fut.reshape(-1, 10, cfg.hero_dim),
                mx.reshape(-1, mx.shape[2], cfg.map_dim),
                mk.reshape(-1, mk.shape[2]),
                ex.reshape(-1, 10, 10, EDGE_CL_DIM),
                gx_fut.reshape(-1, cfg.global_dim),
            )
            us_b, ud_b = net.segment_encoder.encode_sequence(
                f_s_b.reshape(2, 12, cfg.d_frame),
                f_d_b.reshape(2, 12, cfg.d_frame),
                causal=True,
            )
            self.assertEqual(
                float((us_a[:, : t_q + 1] - us_b[:, : t_q + 1]).abs().max().item()), 0.0
            )
            self.assertEqual(
                float((ud_a[:, : t_q + 1] - ud_b[:, : t_q + 1]).abs().max().item()), 0.0
            )

            # Truncated prefix forward matches step t_q of full causal pass (within fp32 BLAS tol)
            logits_p, reg_p = net(hx_p, mx_p, mk_p, ex_p, gx_p)
            z_at_tq = net.head_norm(torch.cat([us_a[:, t_q, :], ud_a[:, t_q, :]], dim=-1))
            self.assertLess(float((logits_p - net.cls_head(z_at_tq)).abs().max().item()), 1e-5)
            assert reg_p is not None and net.reg_head is not None
            self.assertLess(
                float((reg_p - net.reg_head(z_at_tq).squeeze(-1)).abs().max().item()), 1e-5
            )

    def test_compare_d7_directionality_attentive_pairing_and_clean_npz(self) -> None:
        """MAJOR-2/3/8: improvement vs regression, att pairing, and no allow_pickle key."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_ids = np.array([f"series_{i:02d}" for i in range(30)], dtype=np.str_)
            base_dir = root / "lgbm_base"
            cand_dir = root / "v4_cand"

            base_npz = v4_script.save_series_scores(
                base_dir / "series_scores.npz",
                {
                    "b1_masked_map": (s_ids, np.full(30, 0.15, dtype=np.float64)),
                    "b4a_100_nll": (s_ids, np.full(30, 0.48, dtype=np.float64)),
                    "b4b_100_obj_brier": (s_ids, np.full(30, 0.12, dtype=np.float64)),
                    "b4c_k5_brier": (s_ids, np.full(30, 0.20, dtype=np.float64)),
                },
            )
            # Verify NO stray "allow_pickle" key was written into series_scores.npz (MAJOR-3)
            raw_npz = np.load(base_npz, allow_pickle=False)
            self.assertNotIn("allow_pickle", raw_npz.files)

            v4_script.save_series_scores(
                cand_dir / "series_scores.npz",
                {
                    # Higher-is-better improvement (+0.08)
                    "b1_masked_map": (s_ids, np.full(30, 0.23, dtype=np.float64)),
                    # Lower-is-better improvement (-0.06)
                    "b4a_100_nll": (s_ids, np.full(30, 0.42, dtype=np.float64)),
                    # Lower-is-better regression (+0.05)
                    "b4c_k5_brier": (s_ids, np.full(30, 0.25, dtype=np.float64)),
                    # Candidate-only AttentiveVAEPProbe paired against baseline b4b_100_obj_brier
                    "b4b_100_obj_brier": (s_ids, np.full(30, 0.12, dtype=np.float64)),
                    "b4b_100_att_obj_brier": (s_ids, np.full(30, 0.09, dtype=np.float64)),
                },
            )
            d7 = v4_script.run_compare_d7(
                base_dir,
                [cand_dir],
                num_permutations=500,
                bootstrap_resamples=200,
                alpha=0.05,
                seed=0,
            )
            comps = {row["metric"]: row for row in d7["comparisons"]}
            self.assertIn("b4b_100_att_vs_base_obj_brier", comps)
            self.assertEqual(d7["num_significant_improvements"], 3)
            self.assertEqual(d7["num_significant_regressions"], 1)

            self.assertTrue(bool(comps["b1_masked_map"]["significant_improvement"]))
            self.assertTrue(bool(comps["b4a_100_nll"]["significant_improvement"]))
            self.assertTrue(bool(comps["b4b_100_att_vs_base_obj_brier"]["significant_improvement"]))
            self.assertTrue(bool(comps["b4c_k5_brier"]["significant_regression"]))
            self.assertFalse(bool(comps["b4c_k5_brier"]["improvement"]))


if __name__ == "__main__":
    unittest.main()
