"""Block 4 CPU unit tests: exact S_5xS_5 invariance, T_180 equivariance, causality & SSL losses."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from moba2vec.determinism import seed_everything
from moba2vec.losses import (
    sample_contiguous_block_mask,
    st_jepa_loss,
    tactical_infonce_loss,
    update_ema_parameters,
    vicreg_var_cov_loss,
)
from moba2vec.model import (
    FrameEncoder,
    MatchEncoder,
    MOBA2VecConfig,
    MOBA2VecStage1,
    SegmentEncoder,
    count_parameters,
)
from moba2vec.schema import (
    EDGE_CL_DIM,
    GLOBAL_DIM,
    HERO_DIM,
    MAP_TOKEN_DIM,
    MAX_MAP_TOKENS,
    NUM_HEROES,
    apply_t_swap_window,
)


def _random_batch(
    bsz: int,
    win_s: int,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    hero = rng.uniform(-0.8, 0.8, size=(bsz, win_s, NUM_HEROES, HERO_DIM)).astype(np.float32)
    map_x = rng.uniform(-0.8, 0.8, size=(bsz, win_s, MAX_MAP_TOKENS, MAP_TOKEN_DIM)).astype(
        np.float32
    )
    map_mask = np.zeros((bsz, win_s, MAX_MAP_TOKENS), dtype=np.bool_)
    map_mask[:, :, :12] = True
    edges = rng.uniform(0.0, 1.0, size=(bsz, win_s, NUM_HEROES, NUM_HEROES, EDGE_CL_DIM)).astype(
        np.float32
    )
    glob = rng.uniform(-0.8, 0.8, size=(bsz, win_s, GLOBAL_DIM)).astype(np.float32)
    return (
        torch.from_numpy(hero),
        torch.from_numpy(map_x),
        torch.from_numpy(map_mask),
        torch.from_numpy(edges),
        torch.from_numpy(glob),
    )


class TestModelMathematicalProperties(unittest.TestCase):
    def test_exact_s5_x_s5_permutation_invariance(self) -> None:
        seed_everything(42)
        cfg = MOBA2VecConfig.tiny()
        enc = FrameEncoder(cfg).eval()

        hero, map_x, map_mask, edges, glob = _random_batch(bsz=3, win_s=1, seed=11)
        h0 = hero[:, 0]
        m0 = map_x[:, 0]
        mk0 = map_mask[:, 0]
        e0 = edges[:, 0]
        g0 = glob[:, 0]

        perm = torch.tensor([3, 0, 4, 1, 2, 8, 5, 9, 6, 7], dtype=torch.long)
        hp = h0[:, perm, :]
        ep = e0[:, perm, :, :][:, :, perm, :]

        with torch.no_grad():
            f_orig, sym_orig, diff_orig = enc.forward_decomposed(h0, m0, mk0, e0, g0)
            f_perm, sym_perm, diff_perm = enc.forward_decomposed(hp, m0, mk0, ep, g0)

        self.assertLess(float((f_orig - f_perm).abs().max().item()), 1e-5)
        self.assertLess(float((sym_orig - sym_perm).abs().max().item()), 1e-5)
        self.assertLess(float((diff_orig - diff_perm).abs().max().item()), 1e-5)

    def test_exact_t180_swap_equivariance(self) -> None:
        seed_everything(7)
        cfg = MOBA2VecConfig.tiny()
        enc = FrameEncoder(cfg).eval()

        hero, map_x, map_mask, edges, glob = _random_batch(bsz=1, win_s=4, seed=19)
        h_np, m_np, e_np, g_np = apply_t_swap_window(
            hero[0].numpy(), map_x[0].numpy(), edges[0].numpy(), glob[0].numpy()
        )
        with torch.no_grad():
            _, sym_a, diff_a = enc.forward_decomposed(
                hero[0], map_x[0], map_mask[0], edges[0], glob[0]
            )
            _, sym_b, diff_b = enc.forward_decomposed(
                torch.from_numpy(h_np),
                torch.from_numpy(m_np),
                map_mask[0],
                torch.from_numpy(e_np),
                torch.from_numpy(g_np),
            )

        # f_sym(T_swap(X)) == +f_sym(X) and f_diff(T_swap(X)) == -f_diff(X)
        self.assertLess(float((sym_a - sym_b).abs().max().item()), 1e-5)
        self.assertLess(float((diff_a + diff_b).abs().max().item()), 1e-5)

    def test_strict_online_causality_level1(self) -> None:
        seed_everything(3)
        cfg = MOBA2VecConfig.tiny()
        seg = SegmentEncoder(cfg).eval()

        frames = torch.randn(2, 16, cfg.d_frame)
        frames_perturbed = frames.clone()
        t0 = 7
        frames_perturbed[:, t0 + 1 :, :] = torch.randn(2, 16 - (t0 + 1), cfg.d_frame) * 5.0

        with torch.no_grad():
            out_a = seg.encode_sequence(frames, causal=True)
            out_b = seg.encode_sequence(frames_perturbed, causal=True)

        # Perturbing future frames t > t0 must cause EXACTLY 0.0 change at t <= t0
        diff_past = float((out_a[:, : t0 + 1, :] - out_b[:, : t0 + 1, :]).abs().max().item())
        self.assertEqual(diff_past, 0.0)

    def test_match_encoder_shapes_and_saliency(self) -> None:
        seed_everything(5)
        cfg = MOBA2VecConfig.tiny()
        match_enc = MatchEncoder(cfg).eval()

        seg_embs = torch.randn(2, 12, cfg.d_seg)
        seg_times = torch.arange(0, 12 * 15, 15, dtype=torch.float32)[None, :].expand(2, -1)
        durations = torch.tensor([180.0, 120.0])
        valid = torch.ones((2, 12), dtype=torch.bool)
        valid[1, 8:] = False

        with torch.no_grad():
            z_m, traj, saliency = match_enc(seg_embs, seg_times, durations, valid)

        self.assertEqual(tuple(z_m.shape), (2, cfg.d_match))
        self.assertEqual(tuple(traj.shape), (2, 12, cfg.d_match))
        self.assertEqual(tuple(saliency.shape), (2, 12))
        self.assertAlmostEqual(float(saliency[1, :8].sum().item()), 1.0, places=4)
        self.assertLess(float(saliency[1, 8:].abs().max().item()), 1e-3)

    def test_base_parameter_budget_matches_proposal(self) -> None:
        cfg = MOBA2VecConfig()
        s1 = MOBA2VecStage1(cfg)
        s2 = MatchEncoder(cfg)
        total_m = (count_parameters(s1) + count_parameters(s2)) / 1e6
        # Proposal budget: ~20M–30M for Base (target ~23.5M)
        self.assertGreater(total_m, 15.0)
        self.assertLess(total_m, 35.0)


class TestSSLLossesEMAAndSafetensors(unittest.TestCase):
    def test_hybrid_ssl_step_gradients_ema_and_safetensors(self) -> None:
        seed_everything(99)
        cfg = MOBA2VecConfig.tiny()
        online = MOBA2VecStage1(cfg)
        target = copy.deepcopy(online)
        for p in target.parameters():
            p.requires_grad_(False)

        hero, map_x, map_mask, edges, glob = _random_batch(bsz=4, win_s=10, seed=23)
        match_ids = torch.tensor([1, 1, 2, 2], dtype=torch.long)
        start_frames = torch.tensor([60, 240, 60, 90], dtype=torch.long)

        # Forward view 1 & view 2
        z1, q1, seq1 = online(hero, map_x, map_mask, edges, glob)
        z2, q2, _ = online(hero + 0.01, map_x, map_mask, edges, glob)

        # ST-JEPA masked prediction against EMA target
        mask = sample_contiguous_block_mask(4, 10, mask_ratio=0.4, num_blocks=2, device=hero.device)
        frames_v1 = online.encode_frames(hero, map_x, map_mask, edges, glob)
        ctx_seq = online.segment_encoder.encode_sequence(frames_v1, visible_mask=~mask)
        pred_seq = online.jepa_predictor(ctx_seq, mask)
        with torch.no_grad():
            _, _, tgt_seq = target(hero, map_x, map_mask, edges, glob)

        l_jepa = st_jepa_loss(pred_seq, tgt_seq, mask)
        l_nce = tactical_infonce_loss(q1, q2, match_ids, start_frames, false_neg_gap_s=60)
        l_vc = vicreg_var_cov_loss(z1)
        total_loss = l_jepa + 0.5 * l_nce + 0.05 * l_vc

        self.assertTrue(torch.isfinite(total_loss))
        total_loss.backward()

        # Verify every trainable parameter received a finite gradient
        missing_grad = [
            name for name, p in online.named_parameters() if p.requires_grad and p.grad is None
        ]
        self.assertEqual(missing_grad, [], msg=f"Missing gradients in: {missing_grad}")

        # Verify EMA updates target weights without tracking gradients
        before = target.frame_encoder.hero_in[0].weight.detach().clone()
        with torch.no_grad():
            for p in online.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-1e-2)
        update_ema_parameters(online, target, momentum=0.9)
        after = target.frame_encoder.hero_in[0].weight.detach()
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(all(not p.requires_grad for p in target.parameters()))

        # Verify safetensors save/load exact round-trip
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "stage1.safetensors"
            save_file(online.state_dict(), str(ckpt))
            reloaded = MOBA2VecStage1(cfg).eval()
            reloaded.load_state_dict(load_file(str(ckpt)))
            online.eval()
            with torch.no_grad():
                za, _, _ = online(hero, map_x, map_mask, edges, glob)
                zb, _, _ = reloaded(hero, map_x, map_mask, edges, glob)
            self.assertTrue(torch.equal(za, zb))


if __name__ == "__main__":
    unittest.main()
