"""Stretch goal: light fine-tuning to recover accuracy under aggressive merging.

Fine-tunes only the Workstream 1 decoder (the DINOv3 backbone, the MRI adapter
and BALM's token prior stay frozen) with BALM active at a low token budget, on
*training-split* patients. Uses Workstream 1's BCE + Dice loss. The result is a
decoder state dict saved to private storage; ``ws4_run_merging.py`` evaluates it
with the ``_ft`` variant flag and ``--finetuned-decoder``.

``--method lowres --size S`` runs the same recipe with the reduced-resolution
baseline instead of BALM (evaluated as ``lowres_<S>_ft``). It is the fairness
control: both methods then get the same decoder adaptation budget.

Usage::

    python scripts/balm_finetune_decoder.py --prior PRIOR.pt --out PRIVATE/balm_decoder_ft_k36.pt \\
        --keep 36 --patients 150 --steps 1500
    python scripts/balm_finetune_decoder.py --method lowres --size 160 \\
        --out PRIVATE/lowres_decoder_ft_160.pt --patients 150 --steps 1500
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from _ws4_paths import INSPECTION_CONFIG, MODEL_CONFIG, add_data_args, require

from cap6411_atm.benchmark import ReducedResolutionSegmenter
from cap6411_atm.data.dataset import BraTSAxialSliceDataset
from cap6411_atm.evaluation.provenance import fingerprint_file
from cap6411_atm.merging.boundary_aware import BoundaryAwareMergingSegmenter, TokenPrior
from cap6411_atm.models import DINOv3SegmentationConfig, build_pretrained_brats_dinov3, load_adapter_decoder_artifact
from cap6411_atm.training.losses import MultilabelBCEDiceLoss
from cap6411_atm.training.sampling import PatientLocalBatchSampler, PatientSubset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser)
    parser.add_argument("--method", choices=("balm", "lowres"), default="balm")
    parser.add_argument("--prior", type=Path, default=None, help="BALM token prior (required for --method balm)")
    parser.add_argument("--size", type=int, default=160, help="input size for --method lowres")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep", type=int, default=36)
    parser.add_argument("--patients", type=int, default=150, help="training patients (seeded random subset)")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    require(args, "archive", "manifest", "artifact", "dinov3_repo", "dinov3_checkpoint")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    config = DINOv3SegmentationConfig.from_json(MODEL_CONFIG)
    model = build_pretrained_brats_dinov3(args.dinov3_repo, args.dinov3_checkpoint, config)
    load_adapter_decoder_artifact(model, args.artifact)
    model = model.to(device)
    if args.method == "balm":
        if args.prior is None:
            parser.error("--method balm needs --prior")
        prior = TokenPrior.load(args.prior).to(device)
        wrapper = BoundaryAwareMergingSegmenter(model, args.keep, prior=prior, mode="persistent")
    else:
        wrapper = ReducedResolutionSegmenter(model, args.size)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.decoder.parameters():
        parameter.requires_grad_(True)
    model.eval()
    model.decoder.train()

    train_ids = sorted(json.loads(args.manifest.read_text())["splits"]["train"])
    patients = random.Random(args.seed).sample(train_ids, args.patients)
    dataset = BraTSAxialSliceDataset(args.archive, args.manifest, "train", INSPECTION_CONFIG)
    dataset = PatientSubset(dataset, patients)
    sampler = PatientLocalBatchSampler(dataset, batch_size=args.batch_size, seed=args.seed,
                                       shuffle_patients=True, shuffle_slices=True)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=True)

    loss_fn = MultilabelBCEDiceLoss()
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    step, epoch, started, running = 0, 0, time.perf_counter(), []
    while step < args.steps:
        sampler.set_epoch(epoch)
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            with torch.autocast("cuda", torch.float16):
                with torch.no_grad():
                    features = wrapper.extract_features(images)
                logits = model.decoder([f.detach() for f in features])
                loss = loss_fn(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running.append(float(loss))
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{args.steps} loss {sum(running[-100:]) / len(running[-100:]):.4f} "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
            if step >= args.steps:
                break
        epoch += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "decoder_state_dict": {k: v.detach().cpu() for k, v in model.decoder.state_dict().items()},
        "method": args.method,
        **({"keep": args.keep, "mode": "persistent"} if args.method == "balm" else {"size": args.size}),
        "steps": args.steps, "patients": args.patients,
        "split": "train", "lr": args.lr, "seed": args.seed,
        "base_artifact_sha256": fingerprint_file(args.artifact)["sha256"],
        "prior_sha256": fingerprint_file(args.prior)["sha256"] if args.prior else None,
    }, args.out)
    print(f"saved {args.out} after {step} steps in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
