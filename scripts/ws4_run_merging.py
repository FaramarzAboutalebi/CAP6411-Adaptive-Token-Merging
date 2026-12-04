"""A3-A6: evaluate token-merging and reduced-resolution variants on the validation split.

Every variant shares one frozen DINOv3 backbone and the Workstream 1 adapter/decoder,
the same 187 validation patients, threshold 0.5 and metrics as the baseline
(``ws4_run_baseline.py``), so all comparisons are paired per patient.

Variant names (``--variants``):

    baseline                      unchanged model
    uniform_t<N>_b<block>         uniform 2D tiles, exactly N of 225 patch tokens after block <block>
    adaptive_t<N>_b<block>        WS2 global similarity clustering, N tokens after block <block>
                                  (k<fraction> instead of t<N> gives the retained fraction)
    lowres_<size>[_ft]            whole image resized to <size>x<size> (Workstream 3 baseline);
                                  _ft uses a decoder fine-tuned at that size (--finetuned-decoder)
    balm_k<K>[_<ablation>...]     boundary-aware local merging (ours), K patch tokens kept after
                                  block 0, with the learned tumor prior (--prior). Ablations:
                                  noprior, global, persistent, noprop, L1 (one level), nohead
                                  (allow merges across the head boundary), b2 (merge after
                                  block 2, needs a block-2 prior or noprior), r<N> (reuse
                                  each merge plan for N consecutive slices), ft (decoder
                                  fine-tuned under BALM, needs --finetuned-decoder)

Every variant records ``VariantSpec.retention_ratio`` = retained patch tokens / 225
(the repository convention since the WS2-WS4 integration; 1.0 = no merging).

Examples::

    python scripts/ws4_run_merging.py --out RESULTS --patients 2 --variants baseline adaptive_k0.50_b2
    python scripts/ws4_run_merging.py --out RESULTS --preset a3
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import torch

from _ws4_paths import INSPECTION_CONFIG, MODEL_CONFIG, add_data_args, require

from cap6411_atm.benchmark import ReducedResolutionSegmenter
from cap6411_atm.evaluation import (
    DEFAULT_RULES,
    POSTPROCESSING_ABLATION,
    VariantSpec,
    build_eval_loader,
    build_provenance,
    global_dice,
    run_ablation,
)
from cap6411_atm.merging.boundary_aware import BoundaryAwareMergingSegmenter, TokenPrior
from cap6411_atm.models import (
    BraTSDINOv3Segmenter,
    DINOv3SegmentationConfig,
    build_pretrained_brats_dinov3,
    load_adapter_decoder_artifact,
)

PRESETS = {
    # A3/A4: merge ratio sweep, uniform vs adaptive, merging after block 2 (the default).
    "a3": ["baseline"]
    + [f"{method}_t{tokens}_b2" for method in ("uniform", "adaptive") for tokens in (169, 112, 74, 56)],
    # Final comparison: uniform tiles at BALM's token budgets and merge block (block 0).
    "uniform_b0": [f"uniform_t{tokens}_b0" for tokens in (169, 144, 121, 100, 81, 64, 49)],
    # Workstream 2's global clustering at a few budgets (slow: CPU-side clustering).
    "adaptive_ws2": ["adaptive_t121_b0", "adaptive_t64_b0", "adaptive_t112_b2"],
    # Reduced-resolution baseline at BALM's token budgets.
    "lowres": ["lowres_208", "lowres_192", "lowres_176", "lowres_160", "lowres_144", "lowres_128", "lowres_112"],
    # Ours, fast mode (tokens kept merged after block 0).
    "balm_persistent": [f"balm_k{k}_persistent" for k in (169, 144, 121, 100, 81, 64, 49, 36, 25)],
    # A5: reduced-resolution baseline at matching token counts.
    "a5": ["lowres_208", "lowres_176", "lowres_144", "lowres_128", "lowres_112"],
    # A6: where to merge (adaptive, keep 0.5).
    "a6": [f"adaptive_k0.50_b{block}" for block in (0, 5, 8)],
    # Ours: BALM budget sweep (token counts match the reduced-resolution grid where possible).
    "balm": [f"balm_k{k}" for k in (169, 144, 121, 100, 81, 64, 49, 36, 25, 16)],
    # Ours: ablations at 49 tokens.
    "balm_ablation": [f"balm_k49_{flag}" for flag in ("noprior", "global", "persistent", "noprop")]
    + ["balm_k64_L1_noprior", "balm_k64_noprior"],
}

_MERGE = re.compile(r"(uniform|adaptive)_(k[0-9.]+|t[0-9]+)_b([0-9]+)")
_LOWRES = re.compile(r"lowres_([0-9]+)(_ft)?")
_BALM = re.compile(r"balm_k([0-9]+)((?:_[A-Za-z0-9]+)*)")
_BALM_FLAGS = {"noprior", "global", "persistent", "noprop", "L1", "b2", "nohead", "ft"}
_REUSE_FLAG = re.compile(r"r([0-9]+)")  # r4: reuse each merge plan for 4 consecutive slices


CLEANUP_RULES = {**DEFAULT_RULES, "nested_cc50": POSTPROCESSING_ABLATION["nested_cc50"]}


def parse_variant(name: str, cleanup: bool = False) -> VariantSpec:
    rules = dict(CLEANUP_RULES if cleanup else DEFAULT_RULES)
    if name == "baseline":
        return VariantSpec(name, method="baseline", rules=rules)
    match = _MERGE.fullmatch(name)
    if match:
        method, budget, block = match.group(1), match.group(2), int(match.group(3))
        # k<fraction> = retained fraction; t<count> = retained token count (of 225).
        keep = float(budget[1:]) if budget[0] == "k" else int(budget[1:]) / 225
        if not 0 < keep < 1:
            raise ValueError(f"{name}: retained fraction must lie in (0, 1)")
        return VariantSpec(
            name, method=method, retention_ratio=round(keep, 6),
            params={"keep": keep, "merge_after_block": block}, rules=rules,
        )
    match = _LOWRES.fullmatch(name)
    if match:
        size = int(match.group(1))
        tokens = (size // 16) ** 2
        return VariantSpec(
            name, method="lowres", retention_ratio=round(tokens / 225, 6),
            params={"size": size, "tokens": tokens, "finetuned": bool(match.group(2))}, rules=rules,
        )
    match = _BALM.fullmatch(name)
    if match:
        keep = int(match.group(1))
        flags = [flag for flag in match.group(2).split("_") if flag]
        unknown = {flag for flag in flags if flag not in _BALM_FLAGS and not _REUSE_FLAG.fullmatch(flag)}
        if unknown:
            raise ValueError(f"{name}: unknown BALM options {sorted(unknown)}")
        return VariantSpec(
            name, method="balm", retention_ratio=round(keep / 225, 6),
            params={"keep": keep, "flags": sorted(flags)}, rules=rules,
        )
    raise ValueError(f"unknown variant {name!r}")


def make_builder(
    model: BraTSDINOv3Segmenter,
    priors: dict[int, TokenPrior] | None = None,
    finetuned_decoder: Path | None = None,
):
    """Variants share one model; the encoder's merge settings are switched per variant.

    ``_ft`` BALM variants use a copy of the model whose decoder was fine-tuned with
    ``balm_finetune_decoder.py`` (loaded once, on first use).
    """

    encoder = model.encoder
    finetuned: dict[str, BraTSDINOv3Segmenter] = {}

    def finetuned_model() -> BraTSDINOv3Segmenter:
        if "model" not in finetuned:
            if finetuned_decoder is None:
                raise SystemExit("_ft variants need --finetuned-decoder")
            import copy

            clone = copy.deepcopy(model)
            payload = torch.load(finetuned_decoder, map_location="cpu", weights_only=True)
            clone.decoder.load_state_dict(payload["decoder_state_dict"])
            finetuned["model"] = clone.eval()
        return finetuned["model"]

    def configure(method, keep=0.5, block=2):
        encoder.merge_method = method
        encoder.retention_ratio = keep  # retained fraction (WS2 convention)
        encoder.merge_ratio = keep  # compatibility alias
        encoder.merge_after_block = block
        if method is not None:
            encoder._validate_blockwise_merge_contract()

    def build(spec: VariantSpec):
        if spec.method in ("uniform", "adaptive"):
            configure(spec.method, spec.params["keep"], spec.params["merge_after_block"])
            return model
        configure(None)
        if spec.method == "balm":
            flags = set(spec.params["flags"])
            block = 2 if "b2" in flags else 0
            prior = None
            if "noprior" not in flags:
                if not priors or block not in priors:
                    raise SystemExit(f"{spec.name}: needs --prior trained after block {block} (or add _noprior)")
                prior = priors[block]
            reuse = next((int(f[1:]) for f in flags if _REUSE_FLAG.fullmatch(f)), 1)
            base = finetuned_model() if "ft" in flags else model
            return BoundaryAwareMergingSegmenter(
                base, spec.params["keep"], merge_after_block=block, prior=prior, plan_reuse=reuse,
                locality="global" not in flags, mode="persistent" if "persistent" in flags else "unmerge",
                proportional_attention="noprop" not in flags, levels=1 if "L1" in flags else 3,
                head_aware="nohead" not in flags,
            ).eval()
        if spec.method == "lowres":
            base = finetuned_model() if spec.params.get("finetuned") else model
            return ReducedResolutionSegmenter(base, spec.params["size"]).eval()
        return model

    return build


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(parser)
    parser.add_argument("--out", type=Path, required=True, help="output directory (private storage)")
    parser.add_argument("--variants", nargs="*", default=[], help="variant names (see module docstring)")
    parser.add_argument("--preset", nargs="*", default=[], choices=sorted(PRESETS), help="named variant groups")
    parser.add_argument("--patients", type=int, default=None, help="first N validation patients (smoke test)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prior", type=Path, nargs="*", default=[], help="BALM token prior(s) (balm_train_prior.py)")
    parser.add_argument("--finetuned-decoder", type=Path, default=None,
                        help="decoder from balm_finetune_decoder.py, for _ft variants (BALM or lowres)")
    parser.add_argument("--cleanup", action="store_true",
                        help="also score the A1 clean-up rule (nesting + remove components < 50 voxels)")
    args = parser.parse_args()
    require(args, "archive", "manifest", "artifact", "dinov3_repo", "dinov3_checkpoint")

    names = list(dict.fromkeys([*args.variants, *(v for p in args.preset for v in PRESETS[p])]))
    if not names:
        raise SystemExit("give --variants and/or --preset")
    variants = [parse_variant(name, cleanup=args.cleanup) for name in names]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = DINOv3SegmentationConfig.from_json(MODEL_CONFIG)
    model = build_pretrained_brats_dinov3(args.dinov3_repo, args.dinov3_checkpoint, config)
    load_adapter_decoder_artifact(model, args.artifact)
    model = model.to(device).eval()
    priors = {}
    for path in args.prior:
        prior = TokenPrior.load(path).to(device)
        priors[prior.merge_after_block] = prior

    import json

    validation = sorted(json.loads(args.manifest.read_text())["splits"]["validation"])
    patients = validation[: args.patients] if args.patients else None
    run_dir = args.out / ("validation187" if patients is None else f"first{len(patients)}")
    loader = build_eval_loader(args.archive, args.manifest, INSPECTION_CONFIG, split="validation",
                               patients=patients, batch_size=args.batch_size, cache_dir=args.cache_dir)
    checkpoint = {"dinov3": args.dinov3_checkpoint, "adapter_decoder": args.artifact}
    checkpoint.update({f"balm_prior_{index}": path for index, path in enumerate(args.prior)})
    if args.finetuned_decoder is not None:
        checkpoint["balm_finetuned_decoder"] = args.finetuned_decoder
    provenance = build_provenance(
        checkpoint=checkpoint,
        dataset=args.archive, manifest=args.manifest, inspection_config=INSPECTION_CONFIG,
        model_config=MODEL_CONFIG.name,
    )
    started = time.perf_counter()
    frame = run_ablation(variants, make_builder(model, priors, args.finetuned_decoder), loader, run_dir, provenance=provenance,
                         device=device, progress=True)
    print(f"done in {time.perf_counter() - started:.0f}s -> {run_dir}")
    print(global_dice(frame).round(4).to_string())


if __name__ == "__main__":
    main()
