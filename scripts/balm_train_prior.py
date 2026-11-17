"""Train BALM's token prior: a linear probe predicting "this 16x16 token touches tumor".

Uses only the *training* split (never validation or test). Tokens come from the
frozen DINOv3 encoder after ``--merge-after-block`` (the block where BALM merges),
passed through the backbone's final LayerNorm. The probe has 769 parameters.

Usage::

    python scripts/balm_train_prior.py --out PRIVATE/balm_prior_b0.pt --patients 60
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from _ws4_paths import INSPECTION_CONFIG, MODEL_CONFIG, add_data_args, require

from cap6411_atm.evaluation import build_eval_loader
from cap6411_atm.evaluation.provenance import fingerprint_file
from cap6411_atm.merging.boundary_aware import TokenPrior
from cap6411_atm.models import DINOv3SegmentationConfig, build_pretrained_brats_dinov3, load_adapter_decoder_artifact


@torch.inference_mode()
def collect(model, loader, block, device, negative_fraction, generator):
    backbone = model.encoder.backbone
    prefix = 1 + int(backbone.n_storage_tokens)
    features, labels = [], []
    for batch in loader:
        images = batch["image"].to(device)
        with torch.autocast("cuda", torch.float16, enabled=device.type == "cuda"):
            x, grid = backbone.prepare_tokens_with_masks(model.adapter(images))
            rope = backbone.rope_embed(H=grid[0], W=grid[1])
            for index in range(block + 1):
                x = backbone.blocks[index](x, rope)
            tokens = backbone.norm(x[:, prefix:]).float()
        wt = batch["target"][:, 0].to(device) > 0.5  # [B,240,240]
        touches = F.max_pool2d(wt.float().unsqueeze(1), 16).flatten(1) > 0  # [B,225]
        keep = touches | (torch.rand(touches.shape, generator=generator, device=device) < negative_fraction)
        features.append(tokens[keep].half().cpu())
        labels.append(touches[keep].cpu())
    return torch.cat(features), torch.cat(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser)
    parser.add_argument("--out", type=Path, required=True, help="where to save the probe (private storage)")
    parser.add_argument("--patients", type=int, default=60, help="training patients used (sorted, first N)")
    parser.add_argument("--merge-after-block", type=int, default=0)
    parser.add_argument("--negative-fraction", type=float, default=0.15, help="share of non-tumor tokens kept")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    require(args, "archive", "manifest", "artifact", "dinov3_repo", "dinov3_checkpoint")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = DINOv3SegmentationConfig.from_json(MODEL_CONFIG)
    model = build_pretrained_brats_dinov3(args.dinov3_repo, args.dinov3_checkpoint, config)
    load_adapter_decoder_artifact(model, args.artifact)
    model = model.to(device).eval()

    train_ids = sorted(json.loads(args.manifest.read_text())["splits"]["train"])
    patients = train_ids[: args.patients]
    held_out = patients[-max(1, len(patients) // 6):]  # probe-level check, still training split
    fit_ids = patients[: len(patients) - len(held_out)]
    generator = torch.Generator(device=device).manual_seed(0)

    started = time.perf_counter()
    data = {}
    for name, ids in (("fit", fit_ids), ("check", held_out)):
        loader = build_eval_loader(args.archive, args.manifest, INSPECTION_CONFIG, split="train",
                                   patients=ids, batch_size=32, cache_dir=args.cache_dir)
        data[name] = collect(model, loader, args.merge_after_block, device, args.negative_fraction, generator)
        print(f"{name}: {len(data[name][1])} tokens, {float(data[name][1].float().mean()):.1%} touch tumor", flush=True)

    x, y = (t.to(device) for t in data["fit"])
    x = x.float()
    prior = TokenPrior(x.shape[1], merge_after_block=args.merge_after_block).to(device)
    optimizer = torch.optim.AdamW(prior.parameters(), lr=1e-2, weight_decay=1e-4)
    pos_weight = (y.numel() - y.sum()) / y.sum().clamp(min=1)
    for epoch in range(args.epochs):
        order = torch.randperm(len(y), device=device)
        for start in range(0, len(y), 65536):
            index = order[start : start + 65536]
            logits = prior.linear(x[index]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y[index].float(), pos_weight=pos_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    prior.eval()

    xc, yc = (t.to(device) for t in data["check"])
    with torch.no_grad():
        p = prior(xc.float())
    order = p.argsort(descending=True)
    ranks = torch.empty_like(order); ranks[order] = torch.arange(len(order), device=device)
    positives = yc.bool()
    n_pos, n_neg = positives.sum(), (~positives).sum()
    auc = 1 - ((ranks[positives].float().sum() - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg)).item()
    recall = (p[positives] > 0.5).float().mean().item()
    print(f"held-out training patients: AUC {auc:.3f}, recall@0.5 {recall:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    prior.cpu().save(
        args.out,
        auc_check=auc,
        train_patients=len(fit_ids),
        check_patients=len(held_out),
        split="train",
        artifact_sha256=fingerprint_file(args.artifact)["sha256"],
        negative_fraction=args.negative_fraction,
    )
    print(f"saved {args.out} in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
