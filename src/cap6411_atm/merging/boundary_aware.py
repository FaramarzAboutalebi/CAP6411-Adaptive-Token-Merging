"""Boundary-aware local token merging with per-block unmerge (BALM).

Dense prediction needs every token back, and the tokens that matter most are
the ones on object boundaries. BALM spends a fixed per-image token budget
unevenly: flat regions are merged, edges are protected, and every original
token keeps its own residual stream.

1. **Local bipartite matching.** Tokens on a stride-2 grid (64 of 225 for a
   15x15 map) are destinations; every other token is a source and may only
   merge into a destination in its 3x3 neighbourhood. Groups therefore stay
   spatially compact, so a merged token's RoPE position (the size-weighted
   centroid of its members) remains meaningful.
2. **Boundary protection.** A source's merge score is its best local cosine
   similarity minus ``edge_weight`` times its edge strength (one minus the
   minimum cosine similarity to its 8 neighbours). The ``N - K`` highest-scoring
   sources merge; the rest stay as their own token. The budget ``K`` is fixed
   per image, so batching is unaffected, but *where* tokens are merged is
   decided by image content.
3. **Merge / unmerge around every sub-layer** (ToMe-SD style). After block
   ``merge_after_block`` each attention and MLP sub-layer runs on the ``K``
   merged tokens; its output is copied back to every member and added to that
   member's own residual. Tokens in a group share updates but keep their
   individual pre-merge features, which preserves detail for the decoder.
   ``mode="persistent"`` instead keeps tokens merged (as in ToMe), for ablation.
4. **Size-weighted attention.** Keys of a merged token get a ``log(size)``
   bias so a group counts in proportion to the patches it represents (ToMe's
   proportional attention).

Everything is batched tensor code (no Python loops over samples or tokens).
``locality=False`` and ``edge_weight=0`` reduce the matcher to global
ToMe-style bipartite matching on the same destinations, for ablation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class MergePlan:
    """Per-sample assignment of the N original patch tokens to K merged tokens."""

    group: Tensor  # [B,N] long, merged index of every original token
    sizes: Tensor  # [B,K] float, number of original tokens per merged token
    coords: Tensor  # [B,K,2] float, size-weighted (row, col) centroid
    grid_size: tuple[int, int]

    @property
    def merged_count(self) -> int:
        return int(self.sizes.shape[1])


@lru_cache(maxsize=16)
def _hierarchical_layout(height: int, width: int, levels: int, device_str: str):
    """Merge candidates for ``levels`` rounds of local bipartite matching.

    Round ``r`` (stride ``s = 2**(r-1)``) lets tokens on the stride-``s`` lattice
    that are not on the stride-``2s`` lattice merge into a stride-``2s`` token
    within Chebyshev distance ``s``. Tokens on the coarsest lattice are roots and
    are always kept. Returns candidate positions [C], their up-to-4 target
    positions [C,4] (-1 padded), their stride [C] and the grid coordinates [N,2].
    """

    rows = torch.arange(height).repeat_interleave(width)
    cols = torch.arange(width).repeat(height)
    positions, targets, strides = [], [], []
    for level in range(levels):
        stride = 2**level
        on_level = (rows % stride == 0) & (cols % stride == 0)
        on_next = (rows % (2 * stride) == 0) & (cols % (2 * stride) == 0)
        for index in torch.nonzero(on_level & ~on_next).flatten().tolist():
            r, c = divmod(index, width)
            found = [
                rr * width + cc
                for rr in (r - stride, r, r + stride)
                for cc in (c - stride, c, c + stride)
                if 0 <= rr < height and 0 <= cc < width
                and rr % (2 * stride) == 0 and cc % (2 * stride) == 0
            ]
            positions.append(index)
            targets.append(found + [-1] * (4 - len(found)))
            strides.append(stride)
    device = torch.device(device_str)
    coords = torch.stack((rows, cols), dim=-1).float()
    return (
        torch.tensor(positions, device=device),
        torch.tensor(targets, device=device),
        torch.tensor(strides, device=device),
        coords.to(device),
    )


def edge_strength(features: Tensor, grid_size: tuple[int, int]) -> Tensor:
    """One minus the minimum cosine similarity to the 8 spatial neighbours, [B,N]."""

    batch, tokens, dim = features.shape
    height, width = grid_size
    unit = F.normalize(features.float(), dim=-1).reshape(batch, height, width, dim)
    padded = F.pad(unit.permute(0, 3, 1, 2), (1, 1, 1, 1)).permute(0, 2, 3, 1)
    valid = F.pad(torch.ones(1, 1, height, width, device=features.device), (1, 1, 1, 1))[0, 0]
    minimum = torch.full((batch, height, width), 2.0, device=features.device)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neighbour = padded[:, 1 + dr : 1 + dr + height, 1 + dc : 1 + dc + width]
            inside = valid[1 + dr : 1 + dr + height, 1 + dc : 1 + dc + width] > 0
            cosine = (unit * neighbour).sum(-1)
            cosine = torch.where(inside, cosine, torch.full_like(cosine, 2.0))
            minimum = torch.minimum(minimum, cosine)
    return (1.0 - minimum).reshape(batch, tokens)


def _dilate(prior: Tensor, grid_size: tuple[int, int], radius: int) -> Tensor:
    """Max of ``prior`` over a (2*radius+1)^2 window, [B,N] -> [B,N]."""

    if radius <= 0:
        return prior
    grid = prior.reshape(prior.shape[0], 1, *grid_size)
    pooled = F.max_pool2d(grid, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return pooled.reshape(prior.shape)


def plan_merge(
    tokens: Tensor,
    keep: int,
    *,
    grid_size: tuple[int, int] = (15, 15),
    prior: Tensor | None = None,
    prior_weight: float = 1.0,
    edge_weight: float = 0.0,
    locality: bool = True,
    levels: int = 3,
    region: Tensor | None = None,
    region_penalty: float = 4.0,
) -> MergePlan:
    """Choose which tokens merge, keeping exactly ``keep`` tokens per image.

    A candidate's score is its best cosine similarity to an allowed target,
    minus ``prior_weight`` times the (dilated) token prior (e.g. a learned
    probability that the token touches tumor), minus ``edge_weight`` times its
    edge strength. The ``N - keep`` highest-scoring candidates merge.
    ``locality=False`` allows any coarser-lattice target (global matching).
    ``region`` ([B,N] integer labels, e.g. inside vs outside the head) subtracts
    ``region_penalty`` from the similarity of any candidate/target pair with
    different labels, so groups do not straddle region boundaries unless the
    budget forces it.
    """

    batch, count, _ = tokens.shape
    height, width = grid_size
    if count != height * width:
        raise ValueError(f"grid {grid_size} needs {height * width} tokens, got {count}")
    positions, targets, strides, grid_coords = _hierarchical_layout(height, width, levels, str(tokens.device))
    n_candidates = positions.numel()
    if not count - n_candidates <= keep <= count:
        raise ValueError(f"keep must lie in [{count - n_candidates}, {count}] with {levels} levels, got {keep}")
    merges = count - keep
    device = tokens.device

    with torch.no_grad():
        unit = F.normalize(tokens.float(), dim=-1)
        cand_unit = unit[:, positions]  # [B,C,D]
        if locality:
            valid = targets >= 0
            sim = (cand_unit.unsqueeze(2) * unit[:, targets.clamp(min=0)]).sum(-1)  # [B,C,4]
            if region is not None:
                crosses = region[:, positions].unsqueeze(2) != region[:, targets.clamp(min=0)]
                sim = sim - region_penalty * crosses.float()
            sim = sim.masked_fill(~valid, float("-inf"))
            best, slot = sim.max(dim=-1)
            match = targets.clamp(min=0)[torch.arange(n_candidates, device=device), slot]
        else:
            # Any target on the candidate's next-coarser lattice.
            rows, cols = grid_coords[:, 0].long(), grid_coords[:, 1].long()
            two_s = (2 * strides).unsqueeze(1)
            allowed = ((rows.unsqueeze(0) % two_s) == 0) & ((cols.unsqueeze(0) % two_s) == 0)  # [C,N]
            sim = cand_unit @ unit.transpose(1, 2)
            if region is not None:
                crosses = region[:, positions].unsqueeze(2) != region.unsqueeze(1)
                sim = sim - region_penalty * crosses.float()
            sim = sim.masked_fill(~allowed, float("-inf"))
            best, match = sim.max(dim=-1)
        score = best
        if prior is not None and prior_weight:
            dilated = torch.stack(
                [_dilate(prior.float(), grid_size, int(s)) for s in (1, 2, 4, 8)[:levels]], dim=0
            )  # [L,B,N]
            level_index = torch.log2(strides.float()).long()
            score = score - prior_weight * dilated[level_index, :, positions].transpose(0, 1)
        if edge_weight:
            score = score - edge_weight * edge_strength(tokens, grid_size)[:, positions]

        parent = torch.arange(count, device=device).expand(batch, -1).clone()
        if merges:
            chosen = score.topk(merges, dim=-1).indices  # [B,M]
            parent.scatter_(1, positions[chosen], match.gather(1, chosen))
        representative = parent
        for _ in range(levels):
            representative = parent.gather(1, representative)
        is_rep = representative == torch.arange(count, device=device)
        rank = torch.cumsum(is_rep.long(), dim=1) - 1
        group = rank.gather(1, representative)

        sizes = torch.zeros(batch, keep, device=device)
        sizes.scatter_add_(1, group, torch.ones(batch, count, device=device))
        coords = torch.zeros(batch, keep, 2, device=device)
        coords.scatter_add_(1, group.unsqueeze(-1).expand(-1, -1, 2), grid_coords.expand(batch, -1, -1))
        coords = coords / sizes.unsqueeze(-1)
    return MergePlan(group=group, sizes=sizes, coords=coords, grid_size=grid_size)


def merge(x: Tensor, plan: MergePlan) -> Tensor:
    """Size-weighted mean of each group's tokens: [B,N,D] -> [B,K,D]."""

    out = torch.zeros(x.shape[0], plan.merged_count, x.shape[-1], device=x.device, dtype=x.dtype)
    out.scatter_add_(1, plan.group.unsqueeze(-1).expand_as(x), x)
    return out / plan.sizes.to(x.dtype).unsqueeze(-1)


def unmerge(y: Tensor, plan: MergePlan) -> Tensor:
    """Copy each merged token back to all of its members: [B,K,D] -> [B,N,D]."""

    return y.gather(1, plan.group.unsqueeze(-1).expand(-1, -1, y.shape[-1]))


def _rope_at(rope_embed: nn.Module, coords: Tensor, grid_size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """DINOv3 axial RoPE evaluated at fractional per-sample coordinates, [B,1,K,Dh]."""

    from cap6411_atm.models.dinov3_segmentation import _rope_for_merged_coordinates

    return _rope_for_merged_coordinates(rope_embed, coords, grid_size)


def attention_with_bias(attn: nn.Module, x: Tensor, rope, key_bias: Tensor | None) -> Tensor:
    """DINOv3 SelfAttention forward with an additive per-key bias (log group size)."""

    batch, count, channels = x.shape
    heads = attn.num_heads
    qkv = attn.qkv(x).reshape(batch, count, 3, heads, channels // heads)
    q, k, v = (t.transpose(1, 2) for t in torch.unbind(qkv, 2))
    if rope is not None:
        q, k = attn.apply_rope(q, k, rope)
    mask = None if key_bias is None else key_bias[:, None, None, :].to(q.dtype)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return attn.proj(out.transpose(1, 2).reshape(batch, count, channels))


class TokenPrior(nn.Module):
    """Linear probe giving each patch token a probability of touching the target.

    Trained on frozen, normalized DINOv3 tokens from the *training* split (see
    ``scripts/balm_train_prior.py``); only ``768 + 1`` parameters. Used to steer
    the merge budget away from tumor tokens.
    """

    def __init__(self, dim: int = 768, *, merge_after_block: int = 0) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 1)
        self.merge_after_block = int(merge_after_block)

    def forward(self, normalized_tokens: Tensor) -> Tensor:
        return torch.sigmoid(self.linear(normalized_tokens.float()).squeeze(-1))

    def describe(self) -> dict:
        return {"type": "linear_probe", "merge_after_block": self.merge_after_block}

    @classmethod
    def load(cls, path, map_location="cpu") -> "TokenPrior":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        prior = cls(payload["dim"], merge_after_block=payload["merge_after_block"])
        prior.linear.load_state_dict(payload["state_dict"])
        return prior.eval()

    def save(self, path, **metadata) -> None:
        torch.save(
            {"dim": self.linear.in_features, "merge_after_block": self.merge_after_block,
             "state_dict": self.linear.state_dict(), **metadata},
            path,
        )


class BoundaryAwareMergingSegmenter(nn.Module):
    """Run a trained ``BraTSDINOv3Segmenter`` with BALM inside the frozen encoder.

    Same contract as the baseline: ``[B,4,240,240]`` images to ``[B,3,240,240]``
    logits. ``keep`` is the number of patch tokens per image after merging (down
    to 4 for the 15x15 grid with 3 levels). ``keep=225`` reproduces the
    baseline. ``prior`` is an optional :class:`TokenPrior` whose per-token
    probability (that the token touches tumor) lowers its merge score.
    """

    def __init__(
        self,
        model: nn.Module,
        keep: int,
        *,
        merge_after_block: int = 0,
        prior: "TokenPrior | None" = None,
        prior_weight: float = 1.0,
        edge_weight: float = 0.0,
        locality: bool = True,
        levels: int = 3,
        head_aware: bool = True,
        plan_reuse: int = 1,
        mode: str = "unmerge",
        proportional_attention: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("unmerge", "persistent"):
            raise ValueError(f"mode must be 'unmerge' or 'persistent', got {mode!r}")
        self.base = model
        self.keep = int(keep)
        self.merge_after_block = int(merge_after_block)
        if prior is not None and prior.merge_after_block != merge_after_block:
            raise ValueError(
                f"prior was trained on block {prior.merge_after_block} tokens, "
                f"but merging happens after block {merge_after_block}"
            )
        self.prior = prior
        self.prior_weight = float(prior_weight)
        self.edge_weight = float(edge_weight)
        self.locality = bool(locality)
        self.levels = int(levels)
        self.head_aware = bool(head_aware)
        if plan_reuse < 1:
            raise ValueError("plan_reuse must be >= 1")
        self.plan_reuse = int(plan_reuse)
        self.mode = mode
        self.proportional_attention = bool(proportional_attention)
        self.last_plan: MergePlan | None = None
        self.last_prior: Tensor | None = None
        blocks = model.config.transformer_blocks
        if not 0 <= self.merge_after_block < blocks - 1:
            raise ValueError(f"merge_after_block must be in [0, {blocks - 2}]")

    @property
    def config(self):
        return self.base.config

    def describe(self) -> dict:
        return {
            "method": "balm",
            "keep_tokens": self.keep,
            "merge_after_block": self.merge_after_block,
            "prior": None if self.prior is None else self.prior.describe(),
            "prior_weight": self.prior_weight if self.prior is not None else 0.0,
            "edge_weight": self.edge_weight,
            "locality": self.locality,
            "levels": self.levels,
            "head_aware": self.head_aware,
            "plan_reuse": self.plan_reuse,
            "mode": self.mode,
            "proportional_attention": self.proportional_attention,
        }

    def extract_features(self, images: Tensor) -> tuple[Tensor, ...]:
        model = self.base
        backbone = model.encoder.backbone
        config = model.config
        adapted = model.adapter(images)
        head = None
        if self.head_aware:
            # Skull-stripped MRI: a token is outside the head when its whole input patch is zero.
            inside = (images.abs().sum(1, keepdim=True) > 0).float()
            head = F.max_pool2d(inside, config.patch_size).flatten(1).long()
        x, grid = backbone.prepare_tokens_with_masks(adapted)
        grid = tuple(grid)
        prefix = 1 + int(backbone.n_storage_tokens)
        count = grid[0] * grid[1]
        rope_full = backbone.rope_embed(H=grid[0], W=grid[1])
        taps = set(config.feature_blocks)
        features: list[Tensor] = []
        plan = None
        rope_merged = key_bias = None
        identity = self.keep >= count

        for index, block in enumerate(backbone.blocks):
            if identity or index <= self.merge_after_block:
                x = block(x, rope_full)
            else:
                if plan is None:
                    patch_tokens = x[:, prefix:]
                    # Temporal reuse: plan on every ``plan_reuse``-th slice of the batch and
                    # reuse it for the following slices (batches hold consecutive slices).
                    anchors = torch.arange(0, x.shape[0], self.plan_reuse, device=x.device)
                    anchor_tokens = patch_tokens[anchors]
                    prior = None
                    if self.prior is not None:
                        prior = self.prior(backbone.norm(anchor_tokens))
                    self.last_prior = prior
                    plan = plan_merge(
                        anchor_tokens, self.keep, grid_size=grid, prior=prior,
                        region=None if head is None else head[anchors],
                        prior_weight=self.prior_weight, edge_weight=self.edge_weight,
                        locality=self.locality, levels=self.levels,
                    )
                    if self.plan_reuse > 1:
                        owner = torch.arange(x.shape[0], device=x.device) // self.plan_reuse
                        plan = MergePlan(
                            group=plan.group[owner], sizes=plan.sizes[owner],
                            coords=plan.coords[owner], grid_size=plan.grid_size,
                        )
                    self.last_plan = plan
                    rope_merged = _rope_at(backbone.rope_embed, plan.coords, grid)
                    if self.proportional_attention:
                        prefix_bias = torch.zeros(x.shape[0], prefix, device=x.device)
                        key_bias = torch.cat((prefix_bias, plan.sizes.log()), dim=1)
                    if self.mode == "persistent":
                        x = torch.cat((x[:, :prefix], merge(x[:, prefix:], plan)), dim=1)
                if self.mode == "persistent":
                    x = x + block.ls1(attention_with_bias(block.attn, block.norm1(x), rope_merged, key_bias))
                    x = x + block.ls2(block.mlp(block.norm2(x)))
                else:
                    x = self._merged_sublayers(block, x, plan, prefix, rope_merged, key_bias)
            if index in taps:
                patches = x[:, prefix:]
                if self.mode == "persistent" and plan is not None and index > self.merge_after_block:
                    patches = unmerge(patches, plan)
                patches = backbone.norm(patches)
                features.append(
                    patches.reshape(patches.shape[0], grid[0], grid[1], -1).permute(0, 3, 1, 2).contiguous()
                )
        return tuple(features)

    @staticmethod
    def _merged_sublayers(block, x, plan, prefix, rope, key_bias):
        def squeeze(t):
            return torch.cat((t[:, :prefix], merge(t[:, prefix:], plan)), dim=1)

        def expand(t):
            return torch.cat((t[:, :prefix], unmerge(t[:, prefix:], plan)), dim=1)

        update = block.ls1(attention_with_bias(block.attn, block.norm1(squeeze(x)), rope, key_bias))
        x = x + expand(update)
        update = block.ls2(block.mlp(block.norm2(squeeze(x))))
        return x + expand(update)

    def forward(self, images: Tensor) -> Tensor:
        return self.base.decode_features(self.extract_features(images))


def keep_for_resolution(size: int, patch: int = 16) -> int:
    """Token count of the reduced-resolution baseline at ``size`` (for matched budgets)."""

    return (size // patch) ** 2


__all__ = [
    "BoundaryAwareMergingSegmenter",
    "MergePlan",
    "TokenPrior",
    "attention_with_bias",
    "edge_strength",
    "keep_for_resolution",
    "merge",
    "plan_merge",
    "unmerge",
]
