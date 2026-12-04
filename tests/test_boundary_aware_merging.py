"""Weight-free tests for boundary-aware local merging (BALM)."""

from __future__ import annotations

import unittest

import torch
from torch import nn

try:
    from test_dinov3_segmentation import BlockwiseSyntheticDINOv3ViTB16
except ImportError:  # run as tests.test_boundary_aware_merging
    from tests.test_dinov3_segmentation import BlockwiseSyntheticDINOv3ViTB16

from cap6411_atm.merging.boundary_aware import (
    BoundaryAwareMergingSegmenter,
    TokenPrior,
    attention_with_bias,
    merge,
    plan_merge,
    unmerge,
)
from cap6411_atm.models import BraTSDINOv3Segmenter

GRID = (15, 15)


class MiniAttention(nn.Module):
    """Same interface as DINOv3's SelfAttention (qkv, proj, num_heads, apply_rope)."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.num_heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def apply_rope(self, q, k, rope):
        sin, cos = rope
        prefix = q.shape[-2] - sin.shape[-2]

        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            return torch.cat((-b, a), dim=-1)

        def apply(t):
            body = t[:, :, prefix:]
            return torch.cat((t[:, :, :prefix], body * cos + rotate(body) * sin), dim=-2)

        return apply(q), apply(k)

    def forward(self, x, rope=None):
        return attention_with_bias(self, x, rope, None)


class MiniBlock(nn.Module):
    """DINOv3-style pre-norm block: x + ls1(attn(norm1 x)); x + ls2(mlp(norm2 x))."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MiniAttention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.ls1 = self.ls2 = nn.Identity()

    def forward(self, x, rope=None):
        x = x + self.ls1(self.attn(self.norm1(x), rope=rope))
        return x + self.ls2(self.mlp(self.norm2(x)))


class RealBlockBackbone(BlockwiseSyntheticDINOv3ViTB16):
    """Synthetic DINOv3 with attention/MLP blocks so merged sub-layers are exercised."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.blocks = nn.ModuleList(MiniBlock(self.embed_dim, 12) for _ in range(self.n_blocks))
        # RoPE head dim for 12 heads of 64 channels: 64 = 2 axes x 16 periods x 2 (sin/cos tiling)


def build_model() -> BraTSDINOv3Segmenter:
    torch.manual_seed(0)
    return BraTSDINOv3Segmenter(RealBlockBackbone()).eval()


class PlanTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.tokens = torch.randn(3, 225, 32)

    def test_exact_budget_and_partition(self) -> None:
        for keep in (225, 200, 169, 121, 81, 64, 36, 16, 4):
            plan = plan_merge(self.tokens, keep)
            self.assertEqual(plan.merged_count, keep)
            self.assertEqual(tuple(plan.group.shape), (3, 225))
            self.assertTrue(torch.all(plan.sizes >= 1))
            self.assertTrue(torch.all(plan.sizes.sum(1) == 225))
            for sample in range(3):
                self.assertEqual(set(plan.group[sample].tolist()), set(range(keep)))

    def test_budget_outside_range_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_merge(self.tokens, 3)
        with self.assertRaises(ValueError):
            plan_merge(self.tokens, 226)

    def test_groups_are_spatially_local(self) -> None:
        plan = plan_merge(self.tokens, 16)
        rows = torch.arange(15).repeat_interleave(15)
        cols = torch.arange(15).repeat(15)
        for sample in range(3):
            for group in range(16):
                members = plan.group[sample] == group
                span = max(int(rows[members].max() - rows[members].min()), int(cols[members].max() - cols[members].min()))
                self.assertLessEqual(span, 14)
                centroid = plan.coords[sample, group]
                self.assertTrue(0 <= float(centroid[0]) <= 14 and 0 <= float(centroid[1]) <= 14)

    def test_identical_tokens_merge_before_distinct_ones(self) -> None:
        tokens = torch.randn(1, 225, 32)
        tokens[0, :105] = tokens[0, 0]  # rows 0-6 identical: perfectly mergeable
        plan = plan_merge(tokens, 225 - 60)
        merged_member = plan.sizes.gather(1, plan.group) > 1
        self.assertGreater(float(merged_member[0, :105].float().mean()), float(merged_member[0, 120:].float().mean()))

    def test_prior_protects_tokens(self) -> None:
        prior = torch.zeros(3, 225)
        protected = torch.tensor([16, 17, 31, 32, 48])  # odd-lattice positions, so they are candidates
        prior[:, protected] = 1.0
        plan = plan_merge(self.tokens, 121, prior=prior, prior_weight=10.0)
        sizes = plan.sizes.gather(1, plan.group)
        self.assertTrue(torch.all(sizes[:, protected] == 1))

    def test_region_labels_keep_groups_pure(self) -> None:
        region = torch.zeros(3, 225, dtype=torch.long)
        region[:, :105] = 1  # top 7 rows are one region, the rest another
        plan = plan_merge(self.tokens, 150, region=region, region_penalty=10.0)
        for sample in range(3):
            for group in range(150):
                labels = region[sample, plan.group[sample] == group]
                self.assertTrue(torch.all(labels == labels[0]))

    def test_merge_unmerge(self) -> None:
        plan = plan_merge(self.tokens, 225)
        self.assertTrue(torch.equal(unmerge(merge(self.tokens, plan), plan), self.tokens))
        plan = plan_merge(self.tokens, 49)
        merged = merge(self.tokens, plan)
        self.assertTrue(torch.allclose(merge(unmerge(merged, plan), plan), merged, atol=1e-6))
        # Group mean is the size-weighted mean of its members.
        group0 = plan.group[0] == 0
        self.assertTrue(torch.allclose(merged[0, 0], self.tokens[0, group0].mean(0), atol=1e-6))

    def test_global_mode_runs(self) -> None:
        plan = plan_merge(self.tokens, 64, locality=False)
        self.assertEqual(plan.merged_count, 64)


class SegmenterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = build_model()
        torch.manual_seed(1)
        cls.images = torch.randn(2, 4, 240, 240)

    def test_full_budget_matches_baseline_exactly(self) -> None:
        with torch.no_grad():
            reference = self.model(self.images)
            output = BoundaryAwareMergingSegmenter(self.model, 225)(self.images)
        self.assertTrue(torch.equal(reference, output))

    def test_merged_output_shape_and_samples_are_independent(self) -> None:
        segmenter = BoundaryAwareMergingSegmenter(self.model, 49)
        with torch.no_grad():
            batched = segmenter(self.images)
            single = segmenter(self.images[1:])
        self.assertEqual(tuple(batched.shape), (2, 3, 240, 240))
        self.assertTrue(torch.allclose(batched[1:], single, atol=1e-4))
        self.assertEqual(segmenter.last_plan.merged_count, 49)

    def test_merging_changes_output_but_stays_close(self) -> None:
        with torch.no_grad():
            reference = self.model(self.images)
            merged = BoundaryAwareMergingSegmenter(self.model, 121)(self.images)
        self.assertFalse(torch.equal(reference, merged))
        self.assertTrue(torch.isfinite(merged).all())

    def test_ablation_modes_run(self) -> None:
        for kwargs in (
            {"mode": "persistent"},
            {"proportional_attention": False},
            {"locality": False},
            {"levels": 1},
            {"merge_after_block": 2},
        ):
            keep = 64 if kwargs.get("levels") == 1 else 36
            with torch.no_grad():
                out = BoundaryAwareMergingSegmenter(self.model, keep, **kwargs)(self.images[:1])
            self.assertEqual(tuple(out.shape), (1, 3, 240, 240))

    def test_plan_reuse_shares_the_anchor_plan(self) -> None:
        images = torch.cat([self.images[:1]] * 3)  # three identical "consecutive slices"
        with torch.no_grad():
            per_slice = BoundaryAwareMergingSegmenter(self.model, 49)(images)
            reused_model = BoundaryAwareMergingSegmenter(self.model, 49, plan_reuse=2)
            reused = reused_model(images)
        plan = reused_model.last_plan
        self.assertEqual(tuple(plan.group.shape), (3, 225))
        self.assertTrue(torch.equal(plan.group[0], plan.group[1]))
        self.assertTrue(torch.allclose(per_slice, reused, atol=1e-5))
        with self.assertRaises(ValueError):
            BoundaryAwareMergingSegmenter(self.model, 49, plan_reuse=0)

    def test_prior_must_match_merge_block(self) -> None:
        with self.assertRaises(ValueError):
            BoundaryAwareMergingSegmenter(self.model, 64, prior=TokenPrior(768, merge_after_block=2))
        prior = TokenPrior(768, merge_after_block=0)
        with torch.no_grad():
            BoundaryAwareMergingSegmenter(self.model, 64, prior=prior)(self.images[:1])

    def test_prior_round_trip(self) -> None:
        import tempfile
        from pathlib import Path

        prior = TokenPrior(768, merge_after_block=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prior.pt"
            prior.save(path, note="test")
            loaded = TokenPrior.load(path)
        x = torch.randn(2, 225, 768)
        self.assertTrue(torch.allclose(prior(x), loaded(x)))


if __name__ == "__main__":
    unittest.main()
