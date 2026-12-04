"""Measure latency and peak memory of every variant with Workstream 3's benchmark.

All variants run on the same GPU, real validation MRI slices, fp16 autocast,
the same warm-up and iteration counts, one process, one variant at a time.
Writes ``latency.csv`` and ``env.json`` to ``--out``.

Usage::

    python scripts/balm_latency.py --out RESULTS/latency --prior PRIOR.pt \\
        --variants baseline lowres_160 balm_k49 --batch-sizes 1 8 32
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from _ws4_paths import INSPECTION_CONFIG, MODEL_CONFIG, add_data_args, require
from ws4_run_merging import PRESETS, make_builder, parse_variant

from cap6411_atm.benchmark import benchmark, collect_env
from cap6411_atm.evaluation import build_eval_loader
from cap6411_atm.merging.boundary_aware import TokenPrior
from cap6411_atm.models import DINOv3SegmentationConfig, build_pretrained_brats_dinov3, load_adapter_decoder_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="*", default=[])
    parser.add_argument("--preset", nargs="*", default=[], choices=sorted(PRESETS))
    parser.add_argument("--prior", type=Path, nargs="*", default=[])
    parser.add_argument("--finetuned-decoder", type=Path, default=None,
                        help="decoder for _ft variants (same size, so latency matches non-_ft variants)")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3, help="interleaved passes over all variants")
    args = parser.parse_args()
    require(args, "archive", "manifest", "artifact", "dinov3_repo", "dinov3_checkpoint")

    names = list(dict.fromkeys([*args.variants, *(v for p in args.preset for v in PRESETS[p])]))
    device = torch.device("cuda")
    config = DINOv3SegmentationConfig.from_json(MODEL_CONFIG)
    model = build_pretrained_brats_dinov3(args.dinov3_repo, args.dinov3_checkpoint, config)
    load_adapter_decoder_artifact(model, args.artifact)
    model = model.to(device).eval()
    priors = {}
    for path in args.prior:
        prior = TokenPrior.load(path).to(device)
        priors[prior.merge_after_block] = prior
    parser_ft = getattr(args, "finetuned_decoder", None)
    build = make_builder(model, priors, parser_ft)

    # Real MRI slices (latency of BALM does not depend on content, but use real inputs anyway).
    validation = sorted(json.loads(args.manifest.read_text())["splits"]["validation"])
    loader = build_eval_loader(args.archive, args.manifest, INSPECTION_CONFIG, split="validation",
                               patients=validation[:2], batch_size=max(args.batch_sizes), cache_dir=args.cache_dir)
    slices = []
    for batch in loader:
        slices.append(batch["image"])
        if sum(len(s) for s in slices) >= max(args.batch_sizes):
            break
    pool = torch.cat(slices)[: max(args.batch_sizes)].to(device)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "env.json").write_text(json.dumps(collect_env(device), indent=2, default=str))
    rows = []
    for repeat in range(args.repeats):
        for name in names:
            spec = parse_variant(name)
            variant = build(spec)
            for batch_size in args.batch_sizes:
                result = benchmark(variant, pool[:batch_size], warmup=args.warmup, iters=args.iters)
                rows.append({"variant": name, "method": spec.method, "repeat": repeat, **result})
                print(f"[{repeat}] {name:24s} b{batch_size:<3d} median {result['latency_median_ms']:7.2f} ms "
                      f"peak {result['peak_memory_mb']:7.0f} MB", flush=True)
    with (args.out / "latency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", args.out / "latency.csv")


if __name__ == "__main__":
    main()
