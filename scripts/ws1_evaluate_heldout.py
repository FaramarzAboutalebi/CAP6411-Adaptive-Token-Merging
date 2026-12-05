"""Evaluate the frozen final WS1 checkpoint on the original held-out split.

This is a one-time, aggregate-only evaluation. It never trains, changes the
checkpoint, regenerates the split, or writes patient-level rows or predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch.utils.data import DataLoader

from cap6411_atm.data.dataset import BraTSAxialSliceDataset
from cap6411_atm.data.splitting import load_json_manifest, validate_splits
from cap6411_atm.models import DINOv3SegmentationConfig, build_pretrained_brats_dinov3
from cap6411_atm.training.metrics import StreamingDice


EXPECTED_CHECKPOINT_SHA256 = (
    "fab5c152a5e9adc7d53f020e413b8255e24ed50ed4636620316e59361dff7fec"
)
EXPECTED_CHECKPOINT_SIZE = 358743595
MISSING_BEST_CHECKPOINT_SHA256 = (
    "f229f2bbc7d9b953926d665bfa2b3876f869513ad445d8f573a8da2e21d42c60"
)
EXPECTED_CHECKPOINT_ROLE = "recovered_epoch8_last"
EXPECTED_COUNTS = {"train": 876, "validation": 187, "test": 188}
EXPECTED_SEED = 42
EXPECTED_EPOCHS = 8
EXPECTED_THRESHOLD = 0.5
EXPECTED_DEPTH = 155
FINAL_TEST_CONFIRMATION = "evaluate-the-untouched-188-patient-test-split"
EXPECTED_FINAL_VALIDATION = {
    "WT": 0.8788256492784942,
    "TC": 0.8833396650141636,
    "ET": 0.7700261015796215,
    "macro_dice": 0.8440638052907596,
}


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint_file(
    path: str | Path,
    *,
    expected_sha256: str = EXPECTED_CHECKPOINT_SHA256,
    expected_size: int = EXPECTED_CHECKPOINT_SIZE,
) -> str:
    """Verify the recovered Epoch 8 file before deserializing it."""

    checkpoint_path = Path(path)
    actual_size = checkpoint_path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"recovered Epoch 8 last.pt size mismatch: expected {expected_size}, "
            f"received {actual_size}"
        )
    actual_sha256 = sha256_file(checkpoint_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"recovered Epoch 8 last.pt SHA-256 mismatch: expected {expected_sha256}, "
            f"received {actual_sha256}"
        )
    return actual_sha256


def load_torch_checkpoint(path: str | Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch before weights_only was added
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise TypeError("trained checkpoint must contain a dictionary")
    return value


def _normal(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normal(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normal(item) for item in value]
    return value


def verify_model_state_structure(model_state: Any) -> dict[str, Any]:
    """Reject metadata-only or malformed checkpoints before model construction."""

    if not isinstance(model_state, Mapping) or not model_state:
        raise ValueError("checkpoint model_state must be a non-empty mapping")
    expected_shapes = {
        "adapter.projection.weight": (3, 4, 1, 1),
        "adapter.projection.bias": (3,),
        "encoder.backbone.cls_token": (1, 1, 768),
        "encoder.backbone.storage_tokens": (1, 4, 768),
        "decoder.lateral.0.weight": (128, 768, 1, 1),
        "decoder.prediction.weight": (3, 32, 1, 1),
        "decoder.prediction.bias": (3,),
    }
    for name, expected_shape in expected_shapes.items():
        value = model_state.get(name)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"checkpoint model_state is missing tensor {name!r}")
        if tuple(value.shape) != expected_shape:
            raise ValueError(
                f"checkpoint tensor {name!r} has shape {tuple(value.shape)}, "
                f"expected {expected_shape}"
            )
    tensors = [value for value in model_state.values() if isinstance(value, torch.Tensor)]
    if len(tensors) != len(model_state):
        raise ValueError("checkpoint model_state contains non-tensor values")
    if any(not torch.isfinite(value).all() for value in tensors if value.is_floating_point()):
        raise ValueError("checkpoint model_state contains non-finite values")
    return {
        "tensor_count": len(tensors),
        "parameter_and_buffer_elements": sum(value.numel() for value in tensors),
    }


def verify_frozen_protocol(
    checkpoint: Mapping[str, Any],
    manifest: Mapping[str, Any],
    model_config: DINOv3SegmentationConfig,
) -> dict[str, Any]:
    """Verify the original split and the final checkpoint without exposing IDs."""

    required = {"epoch", "history", "model_config", "model_state", "training_config", "dataset_metadata"}
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError(f"checkpoint is missing required fields: {missing}")

    split_validation = validate_splits(manifest["splits"])
    counts = {name: len(ids) for name, ids in manifest["splits"].items()}
    if counts != EXPECTED_COUNTS or manifest.get("patient_counts") != EXPECTED_COUNTS:
        raise ValueError(f"expected original patient counts {EXPECTED_COUNTS}, received {counts}")
    if manifest.get("total_patients") != sum(EXPECTED_COUNTS.values()):
        raise ValueError("manifest total patient count is not 1,251")
    generation = manifest.get("generation", {})
    if generation.get("seed") != EXPECTED_SEED:
        raise ValueError(f"expected split seed {EXPECTED_SEED}, received {generation.get('seed')}")

    training = checkpoint["training_config"]
    metadata = checkpoint["dataset_metadata"]
    if training.get("seed") != EXPECTED_SEED:
        raise ValueError("checkpoint training seed does not match the original split seed")
    if bool(training.get("pilot_enabled")):
        raise ValueError("checkpoint is a pilot checkpoint, not the full-cohort baseline")
    if float(training.get("validation_threshold")) != EXPECTED_THRESHOLD:
        raise ValueError("checkpoint validation threshold is not the frozen 0.5 threshold")
    if bool(metadata.get("test_split_loaded")):
        raise ValueError("checkpoint metadata says the test split was previously loaded")

    completed_epochs = int(checkpoint["epoch"]) + 1
    history = checkpoint["history"]
    if completed_epochs != EXPECTED_EPOCHS or len(history) != EXPECTED_EPOCHS:
        raise ValueError(
            f"expected an eight-epoch checkpoint/history, received epoch={completed_epochs}, "
            f"history={len(history)}"
        )
    if _normal(checkpoint["model_config"]) != _normal(asdict(model_config)):
        raise ValueError("checkpoint model configuration does not match --model-config")
    if float(checkpoint.get("best_macro_dice", float("nan"))) != EXPECTED_FINAL_VALIDATION["macro_dice"]:
        raise ValueError("checkpoint best validation Macro Dice is not the verified Epoch 8 value")
    final_record = history[-1]
    final_validation = final_record.get("validation", {})
    if int(final_record.get("epoch", -1)) != EXPECTED_EPOCHS - 1:
        raise ValueError("checkpoint final history record is not epoch index 7")
    for region in ("WT", "TC", "ET"):
        if float(final_validation.get("dice", {}).get(region, float("nan"))) != EXPECTED_FINAL_VALIDATION[region]:
            raise ValueError(f"checkpoint final {region} Dice is not the verified Epoch 8 value")
    if float(final_validation.get("macro_dice", float("nan"))) != EXPECTED_FINAL_VALIDATION["macro_dice"]:
        raise ValueError("checkpoint final Macro Dice is not the verified Epoch 8 value")
    state_summary = verify_model_state_structure(checkpoint["model_state"])

    train_ids = tuple(metadata.get("train_patients", ()))
    validation_ids = tuple(metadata.get("validation_patients", ()))
    if set(train_ids) != set(manifest["splits"]["train"]):
        raise ValueError("checkpoint training patients do not match the original manifest")
    if set(validation_ids) != set(manifest["splits"]["validation"]):
        raise ValueError("checkpoint validation patients do not match the original manifest")
    test_ids = set(manifest["splits"]["test"])
    if test_ids & (set(train_ids) | set(validation_ids)):
        raise ValueError("held-out test patients overlap checkpoint train/validation patients")

    return {
        "split_seed": EXPECTED_SEED,
        "patient_counts": dict(EXPECTED_COUNTS),
        "split_validation": split_validation,
        "checkpoint_completed_epochs": completed_epochs,
        "checkpoint_role": EXPECTED_CHECKPOINT_ROLE,
        "missing_best_checkpoint_sha256": MISSING_BEST_CHECKPOINT_SHA256,
        "final_validation": dict(EXPECTED_FINAL_VALIDATION),
        "model_state": state_summary,
        "checkpoint_test_split_loaded": False,
        "threshold": EXPECTED_THRESHOLD,
        "aggregation": "cohort-global voxel-count Dice via StreamingDice",
        "empty_mask_convention": "Dice=1 only when prediction and target are both empty for an entire region",
    }


def evaluate_aggregate(
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, Any]],
    *,
    device: torch.device,
    threshold: float = EXPECTED_THRESHOLD,
    amp: bool = True,
) -> dict[str, Any]:
    """Return privacy-safe cohort aggregates using the WS1 validation metric."""

    metric = StreamingDice(threshold)
    model.eval()
    patients: set[str] = set()
    slices = 0
    batches = 0
    started = time.perf_counter()
    use_amp = bool(amp and device.type == "cuda")
    with torch.inference_mode():
        for batch in loader:
            if "image" not in batch or "target" not in batch or "patient_id" not in batch:
                raise ValueError("evaluation batches require image, target, and patient_id")
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            context = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
            with context:
                logits = model(images)
            if logits.shape != targets.shape or tuple(logits.shape[1:]) != (3, 240, 240):
                raise RuntimeError(
                    f"expected logits/targets [B,3,240,240], got {tuple(logits.shape)} and "
                    f"{tuple(targets.shape)}"
                )
            if not torch.isfinite(logits).all():
                raise RuntimeError("model produced non-finite logits")
            metric.update(logits, targets)
            patients.update(str(value) for value in batch["patient_id"])
            slices += int(images.shape[0])
            batches += 1
    result = metric.compute()
    result.update(
        {
            "patients_evaluated": len(patients),
            "slices_evaluated": slices,
            "batches": batches,
            "elapsed_seconds": time.perf_counter() - started,
            "amp": use_amp,
        }
    )
    return result


def _git_head(repo_root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_aggregate_only(output_dir: Path, report: Mapping[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    destination = output_dir / "aggregate_test_metrics.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--inspection-config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--dinov3-repo", type=Path, required=True)
    parser.add_argument("--dinov3-checkpoint", type=Path, required=True)
    parser.add_argument("--trained-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--confirm-final-test", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.confirm_final_test != FINAL_TEST_CONFIRMATION:
        raise PermissionError(
            "final test evaluation is locked; provide the documented --confirm-final-test value"
        )
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch size must be positive and workers non-negative")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {args.output_dir}")
    for path in (
        args.archive,
        args.manifest,
        args.inspection_config,
        args.model_config,
        args.dinov3_repo,
        args.dinov3_checkpoint,
        args.trained_checkpoint,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    checkpoint_hash = verify_checkpoint_file(args.trained_checkpoint)
    checkpoint = load_torch_checkpoint(args.trained_checkpoint)
    manifest = load_json_manifest(args.manifest)
    config = DINOv3SegmentationConfig.from_json(args.model_config)
    protocol = verify_frozen_protocol(checkpoint, manifest, config)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    model = build_pretrained_brats_dinov3(args.dinov3_repo, args.dinov3_checkpoint, config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()

    # Freeze the inference contract before constructing or reading the test dataset.
    with torch.inference_mode():
        synthetic = torch.zeros(1, 4, 240, 240, device=device)
        synthetic_logits = model(synthetic)
    if tuple(synthetic_logits.shape) != (1, 3, 240, 240):
        raise RuntimeError(f"synthetic shape check failed: {tuple(synthetic_logits.shape)}")
    if not torch.isfinite(synthetic_logits).all():
        raise RuntimeError("synthetic shape check produced non-finite logits")

    dataset = BraTSAxialSliceDataset(
        args.archive,
        args.manifest,
        "test",
        args.inspection_config,
        cache_dir=args.cache_dir,
        max_cached_patients=1,
    )
    if len(dataset.patient_ids) != EXPECTED_COUNTS["test"]:
        raise RuntimeError("test dataset does not contain exactly 188 patients")
    expected_slices = EXPECTED_COUNTS["test"] * EXPECTED_DEPTH
    if len(dataset) != expected_slices:
        raise RuntimeError(f"expected {expected_slices} test slices, received {len(dataset)}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    aggregate = evaluate_aggregate(
        model,
        loader,
        device=device,
        threshold=protocol["threshold"],
        amp=not args.no_amp,
    )
    if aggregate["patients_evaluated"] != EXPECTED_COUNTS["test"]:
        raise RuntimeError("evaluation did not observe exactly 188 patients")
    if aggregate["slices_evaluated"] != expected_slices:
        raise RuntimeError("evaluation did not process every expected test slice")

    report = {
        "schema_version": 1,
        "result_scope": "final_held_out_test",
        "privacy": "aggregate_only_no_patient_ids_or_predictions",
        "metrics": aggregate,
        "protocol": protocol,
        "provenance": {
            "repository_commit": _git_head(args.repo_root.resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_filename": args.trained_checkpoint.name,
            "checkpoint_role": EXPECTED_CHECKPOINT_ROLE,
            "missing_best_checkpoint_sha256": MISSING_BEST_CHECKPOINT_SHA256,
            "manifest_sha256": sha256_file(args.manifest),
            "manifest_filename": args.manifest.name,
            "archive_filename": args.archive.name,
            "archive_size_bytes": args.archive.stat().st_size,
            "dinov3_checkpoint_filename": args.dinov3_checkpoint.name,
            "dinov3_checkpoint_sha256": sha256_file(args.dinov3_checkpoint),
            "dinov3_revision": config.dinov3_revision,
            "model_config": _normal(asdict(config)),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(device),
        },
    }
    destination = _write_aggregate_only(args.output_dir, report)
    print(json.dumps({"output": str(destination), "metrics": aggregate}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
