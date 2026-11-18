"""Qualitative BALM figure: learned prior, token groups and errors vs lower resolution.

Shows MRI, so the output is for private slides only; never commit it.

Usage::

    python scripts/balm_merge_maps.py RUN_DIR --prior PRIOR.pt --out FIG_DIR [--keep 49 --lowres 176]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from _ws4_paths import INSPECTION_CONFIG, MODEL_CONFIG, add_data_args, require  # noqa: E402

from cap6411_atm.benchmark import ReducedResolutionSegmenter  # noqa: E402
from cap6411_atm.evaluation import build_eval_loader  # noqa: E402
from cap6411_atm.merging.boundary_aware import BoundaryAwareMergingSegmenter, TokenPrior  # noqa: E402
from cap6411_atm.models import (  # noqa: E402
    DINOv3SegmentationConfig, build_pretrained_brats_dinov3, load_adapter_decoder_artifact,
)


def group_edges(group: np.ndarray) -> np.ndarray:
    """Pixel mask of borders between merged token groups on a 240x240 canvas."""

    grid = group.reshape(15, 15)
    canvas = np.kron(grid, np.ones((16, 16), dtype=grid.dtype))
    edges = np.zeros_like(canvas, dtype=bool)
    edges[:, 1:] |= canvas[:, 1:] != canvas[:, :-1]
    edges[1:, :] |= canvas[1:, :] != canvas[:-1, :]
    return edges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser)
    parser.add_argument("run_dir", type=Path, help="validation187 folder with baseline/per_patient.csv")
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep", type=int, default=49)
    parser.add_argument("--lowres", type=int, default=176)
    args = parser.parse_args()
    require(args, "archive", "manifest", "artifact", "dinov3_repo", "dinov3_checkpoint")

    device = torch.device("cuda")
    config = DINOv3SegmentationConfig.from_json(MODEL_CONFIG)
    model = build_pretrained_brats_dinov3(args.dinov3_repo, args.dinov3_checkpoint, config)
    load_adapter_decoder_artifact(model, args.artifact)
    model = model.to(device).eval()
    prior = TokenPrior.load(args.prior).to(device)
    balm = BoundaryAwareMergingSegmenter(model, args.keep, prior=prior).eval()
    lowres = ReducedResolutionSegmenter(model, args.lowres).eval()

    frame = pd.read_csv(args.run_dir / "baseline" / "per_patient.csv")
    raw = frame[frame["rule"] == "raw"]
    mean_dice = raw.groupby("patient_id")["dice"].mean().sort_values()
    picks = [mean_dice.index[int(q * (len(mean_dice) - 1))] for q in (0.5, 0.25, 0.08)]
    labels = ["Typical case", "Harder case", "Hard case"]

    columns = ["FLAIR", "Learned tumor prior", f"BALM groups ({args.keep} tokens)",
               "Full model (225)", f"BALM ({args.keep} tokens)", f"Lower res. ({args.lowres}px, {(args.lowres // 16) ** 2} tokens)"]
    fig, axes = plt.subplots(len(picks), len(columns), figsize=(3.0 * len(columns), 3.1 * len(picks)))
    error_cmap = ListedColormap([(0, 0, 0, 0), (1.0, 0.25, 0.6, 0.9), (0.0, 0.9, 1.0, 0.9)])
    for row, (pid, label) in enumerate(zip(picks, labels)):
        loader = build_eval_loader(args.archive, args.manifest, INSPECTION_CONFIG, split="validation",
                                   patients=[pid], batch_size=155, cache_dir=args.cache_dir)
        batch = next(iter(loader))
        wt = batch["target"][:, 0].flatten(1).sum(1)
        z = int(wt.argmax())
        image = batch["image"][z : z + 1].to(device)
        gt = batch["target"][z, 0].numpy() > 0.5
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            outputs = {"full": model(image), "balm": balm(image), "lowres": lowres(image)}
        plan_group = balm.last_plan.group[0].cpu().numpy()
        prior_map = balm.last_prior[0].float().cpu().numpy().reshape(15, 15)
        flair = image[0, 3].float().cpu().numpy()
        brain = image[0].abs().sum(0).cpu().numpy() > 0
        shown = np.where(brain, flair, np.nan)

        axes[row, 0].imshow(shown, cmap="gray")
        axes[row, 0].contour(gt, levels=[0.5], colors=["#E69F00"], linewidths=1.0)
        axes[row, 1].imshow(shown, cmap="gray")
        axes[row, 1].imshow(np.kron(prior_map, np.ones((16, 16))), cmap="magma", alpha=0.55, vmin=0, vmax=1)
        axes[row, 2].imshow(shown, cmap="gray")
        edges = group_edges(plan_group)
        axes[row, 2].imshow(np.ma.masked_where(~edges, edges), cmap=ListedColormap(["#FFD400"]), interpolation="nearest")
        for col, key in ((3, "full"), (4, "balm"), (5, "lowres")):
            pred = (torch.sigmoid(outputs[key].float())[0, 0].cpu().numpy() > 0.5)
            error = np.zeros_like(gt, dtype=int)
            error[pred & ~gt] = 1
            error[~pred & gt] = 2
            dice = 2 * (pred & gt).sum() / max(1, pred.sum() + gt.sum())
            axes[row, col].imshow(np.where(brain, flair, np.nan) * 0.5, cmap="gray", vmin=np.nanmin(flair), vmax=np.nanmax(flair))
            axes[row, col].imshow(error, cmap=error_cmap, vmin=0, vmax=2, interpolation="nearest")
            axes[row, col].text(0.03, 0.03, f"WT Dice {dice:.2f}", transform=axes[row, col].transAxes,
                                color="white", fontsize=10, va="bottom")
        axes[row, 0].text(0.03, 0.97, label, transform=axes[row, 0].transAxes, color="white",
                          fontsize=11, fontweight="bold", va="top")
    for col, title in enumerate(columns):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")
    for ax in axes.flat:
        ax.set_axis_off()
    fig.text(0.5, 0.005, "Orange: true tumor outline. Yellow: borders between merged token groups. "
             "Errors: pink = false positive, cyan = false negative. Slice with the largest tumor area.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "balm_merge_maps_PRIVATE.png", dpi=180)
    print("wrote", args.out / "balm_merge_maps_PRIVATE.png")


if __name__ == "__main__":
    main()
