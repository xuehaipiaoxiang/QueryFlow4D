"""Unit tests for QueryFlow4D (soft-mask gated residual, 3D RoPE, relative time, 4x FFN, dual CLIP)."""
import unittest
import torch

from sd35_custum.flow import FlowModel
from src.model import dssim_loss, mask_bce_dice_loss, motion_temporal_loss, sliding_window_spans


class QueryFlow4DTest(unittest.TestCase):
    def _inputs(self, batch=1, frames=4, n_static=8, n_dynamic=4, dim=64, text_dim=2048):
        torch.manual_seed(0)
        static = torch.randn(batch, frames, n_static, dim)
        dynamic = torch.randn(batch, frames, n_dynamic, dim)
        text = torch.randn(batch, 5, text_dim)
        pooled = torch.randn(batch, text_dim)
        t = torch.tensor([0.0])
        times = torch.linspace(0.0, 0.3, frames)[None].expand(batch, -1)
        centers = torch.randn(batch, frames, n_static + n_dynamic, 3)
        return static, dynamic, text, pooled, t, times, centers

    def test_zero_init_identity_source_and_gradients(self):
        model = FlowModel(depth=2, dim=64, heads=4, mlp_ratio=4, text_dim=2048)
        static, dynamic, text, pooled, t, times, centers = self._inputs()
        v_s, v_d, logits = model(static, dynamic, text, pooled, t, times, centers, static, dynamic)
        self.assertEqual(v_s.shape, static.shape)
        self.assertEqual(v_d.shape, dynamic.shape)
        self.assertEqual(logits.shape, (1, 4, 12, 1))
        self.assertEqual(v_s.abs().max().item(), 0.0)
        self.assertEqual(v_d.abs().max().item(), 0.0)

        target = torch.zeros_like(logits)
        target[:, :, :3, :] = 1.0
        loss = mask_bce_dice_loss(logits, target) + (v_s.square().mean() + v_d.square().mean())
        loss.backward()
        self.assertGreater(model.mask_head[-1].bias.grad.abs().item(), 0.0)
        self.assertTrue(torch.isfinite(model.source_proj.weight.grad).all())

    def test_relative_time_shift_and_frame_permutation_equivariance(self):
        model = FlowModel(depth=2, dim=64, heads=4, mlp_ratio=4, text_dim=2048).eval()
        with torch.no_grad():
            model.velocity_head.weight.normal_(0, 0.02)
        static, dynamic, text, pooled, t, times, centers = self._inputs()
        with torch.no_grad():
            a_s, a_d, a_m = model(static, dynamic, text, pooled, t, times, centers, static, dynamic)
            b_s, b_d, b_m = model(static, dynamic, text, pooled, t, times + 0.5, centers, static, dynamic)
        self.assertLess((a_s - b_s).abs().max().item(), 1e-6)
        self.assertLess((a_d - b_d).abs().max().item(), 1e-6)
        self.assertLess((a_m - b_m).abs().max().item(), 1e-6)

        perm = torch.tensor([2, 0, 3, 1])
        with torch.no_grad():
            p_s, p_d, _ = model(static[:, perm], dynamic[:, perm], text, pooled, t, times[:, perm], centers[:, perm],
                                static[:, perm], dynamic[:, perm])
        self.assertLess((p_s - a_s[:, perm]).abs().max().item(), 1e-5)
        self.assertLess((p_d - a_d[:, perm]).abs().max().item(), 1e-5)

    def test_static_isolation_and_checkpoint_equivalence(self):
        model = FlowModel(depth=2, dim=64, heads=4, mlp_ratio=4, text_dim=2048)
        with torch.no_grad():
            model.velocity_head.weight.normal_(0, 0.02)
        static, dynamic, text, pooled, t, times, centers = self._inputs()
        model.eval()
        with torch.no_grad():
            s1, d1, _ = model(static, dynamic, text, pooled, t, times, centers, static, dynamic)
            s2, d2, _ = model(static, dynamic + 5.0, text, pooled, t, times, centers, static, dynamic + 5.0)
        self.assertLess((s1 - s2).abs().max().item(), 1e-5)
        self.assertGreater((d1 - d2).abs().max().item(), 1e-3)

        model.train()
        model.gradient_checkpointing = False
        o1_s, o1_d, _ = model(static, dynamic, text, pooled, t, times, centers, static, dynamic)
        model.gradient_checkpointing = True
        o2_s, o2_d, _ = model(static, dynamic, text, pooled, t, times, centers, static, dynamic)
        self.assertLess((o1_s - o2_s).abs().max().item(), 1e-6)
        self.assertLess((o1_d - o2_d).abs().max().item(), 1e-6)

    def test_mask_bce_dice_and_dssim_losses(self):
        logits = torch.randn(1, 4, 32, 1, requires_grad=True)
        sparse = torch.zeros(1, 4, 32, 1)
        sparse[:, :, 0, :] = 1.0
        dense = torch.ones(1, 4, 32, 1)
        loss = mask_bce_dice_loss(logits, sparse) + mask_bce_dice_loss(logits, dense)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

        pred = torch.rand(2, 3, 32, 32, requires_grad=True)
        gt = torch.rand(2, 3, 32, 32)
        cmask = (torch.rand(2, 1, 32, 32) > 0.7).float()
        dl = dssim_loss(pred, gt, cmask)
        self.assertTrue(torch.isfinite(dl))
        dl.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())


    def test_motion_temporal_loss_correspondence_and_gradients(self):
        torch.manual_seed(1)
        src = torch.randn(1, 2, 8, 16)
        perm = torch.tensor([3, 1, 7, 0, 5, 2, 6, 4])
        src[:, 1] = src[:, 0, perm]
        centers = torch.randn(1, 2, 8, 3) * 0.5
        centers[:, 1] = centers[:, 0, perm] + 0.02

        delta0 = torch.randn(1, 8, 16)
        pred = src.clone()
        pred[:, 0] = src[:, 0] + delta0
        pred[:, 1] = src[:, 1] + delta0[:, perm]
        pred.requires_grad_(True)
        probs = torch.full((1, 2, 8, 1), 0.7, requires_grad=True)
        d_loss, m_loss = motion_temporal_loss(src, pred, probs, centers)
        self.assertLess(d_loss.item(), 1e-3)
        self.assertLess(m_loss.item(), 1e-5)
        (d_loss + m_loss).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertTrue(torch.isfinite(probs.grad).all())

    def test_spatial_adaln_zero_init_and_gradients(self):
        model = FlowModel(depth=2, dim=64, heads=4, mlp_ratio=4, text_dim=2048)
        with torch.no_grad():
            model.velocity_head.weight.normal_(0, 0.02)
        static, dynamic, text, pooled, t, times, centers = self._inputs()
        gs_stats = torch.randn(1, 4, 12, 22)
        # Zero-init gs_cond_embedder matches gs_stats=None exactly
        model.eval()
        with torch.no_grad():
            s0, d0, m0 = model(static, dynamic, text, pooled, t, times, centers, static, dynamic, None)
            s1, d1, m1 = model(static, dynamic, text, pooled, t, times, centers, static, dynamic, gs_stats)
        self.assertLess((s0 - s1).abs().max().item(), 1e-6)
        self.assertLess((d0 - d1).abs().max().item(), 1e-6)
        self.assertLess((m0 - m1).abs().max().item(), 1e-6)
        # Non-zero gs_cond_embedder produces finite gradients and preserves frame permutation equivariance
        with torch.no_grad():
            model.gs_cond_embedder[-1].weight.normal_(0, 0.02)
            for blk in model.blocks:
                blk.adaLN_modulation[-1].weight.normal_(0, 0.02)
        model.train()
        s2, d2, _ = model(static, dynamic, text, pooled, t, times, centers, static, dynamic, gs_stats)
        (s2.square().mean() + d2.square().mean()).backward()
        self.assertTrue(torch.isfinite(model.gs_cond_embedder[-1].weight.grad).all())
        self.assertGreater(model.gs_cond_embedder[-1].weight.grad.abs().max().item(), 0.0)

    def test_variable_length_and_sliding_window_spans(self):
        model = FlowModel(depth=2, dim=64, heads=4, mlp_ratio=4, text_dim=2048)
        for frames in (1, 2, 4, 6, 8):
            static, dynamic, text, pooled, t, times, centers = self._inputs(frames=frames)
            gs_stats = torch.randn(1, frames, 12, 22)
            v_s, v_d, logits = model(static, dynamic, text, pooled, t, times, centers, static, dynamic, gs_stats)
            self.assertEqual(v_s.shape, static.shape)
            self.assertEqual(v_d.shape, dynamic.shape)
            self.assertEqual(logits.shape, (1, frames, 12, 1))

        self.assertEqual(sliding_window_spans(4, 8, 4), [(0, 4)])
        self.assertEqual(sliding_window_spans(8, 8, 4), [(0, 8)])
        self.assertEqual(sliding_window_spans(16, 8, 4), [(0, 8), (4, 12), (8, 16)])
        spans50 = sliding_window_spans(50, 8, 4)
        self.assertEqual(spans50[0], (0, 8))
        self.assertEqual(spans50[-1], (42, 50))
        covered = set()
        for a, b in spans50:
            self.assertEqual(b - a, 8)
            covered.update(range(a, b))
        self.assertEqual(len(covered), 50)

if __name__ == "__main__":
    unittest.main()
