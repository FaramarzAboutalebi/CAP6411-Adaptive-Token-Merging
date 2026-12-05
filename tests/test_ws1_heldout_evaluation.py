"""Synthetic tests for the one-time WS1 held-out evaluation workflow."""

from __future__ import annotations

import importlib.util
import hashlib
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from cap6411_atm.models import DINOv3SegmentationConfig


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ws1_evaluate_heldout.py"
SPEC = importlib.util.spec_from_file_location("ws1_evaluate_heldout", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def manifest() -> dict:
    train = [f"train-{index}" for index in range(876)]
    validation = [f"validation-{index}" for index in range(187)]
    test = [f"test-{index}" for index in range(188)]
    return {
        "generation": {"seed": 42},
        "patient_counts": {"train": 876, "validation": 187, "test": 188},
        "total_patients": 1251,
        "splits": {"train": train, "validation": validation, "test": test},
    }


def checkpoint(data: dict, config: DINOv3SegmentationConfig) -> dict:
    model_state = {
        "adapter.projection.weight": torch.zeros(3, 4, 1, 1),
        "adapter.projection.bias": torch.zeros(3),
        "encoder.backbone.cls_token": torch.zeros(1, 1, 768),
        "encoder.backbone.storage_tokens": torch.zeros(1, 4, 768),
        "decoder.lateral.0.weight": torch.zeros(128, 768, 1, 1),
        "decoder.prediction.weight": torch.zeros(3, 32, 1, 1),
        "decoder.prediction.bias": torch.zeros(3),
    }
    return {
        "epoch": 7,
        "best_macro_dice": MODULE.EXPECTED_FINAL_VALIDATION["macro_dice"],
        "history": [
            {
                "epoch": index,
                "validation": {
                    "dice": {
                        region: MODULE.EXPECTED_FINAL_VALIDATION[region]
                        for region in ("WT", "TC", "ET")
                    },
                    "macro_dice": MODULE.EXPECTED_FINAL_VALIDATION["macro_dice"],
                },
            }
            for index in range(8)
        ],
        "model_config": asdict(config),
        "model_state": model_state,
        "training_config": {
            "seed": 42,
            "pilot_enabled": False,
            "validation_threshold": 0.5,
        },
        "dataset_metadata": {
            "train_patients": list(data["splits"]["train"]),
            "validation_patients": list(data["splits"]["validation"]),
            "test_split_loaded": False,
        },
    }


class TinyDataset(Dataset):
    def __init__(self) -> None:
        self.items = []
        for patient in ("private-a", "private-b"):
            image = torch.zeros(4, 240, 240)
            target = torch.zeros(3, 240, 240)
            target[0, 10:20, 10:20] = 1
            self.items.append({"image": image, "target": target, "patient_id": patient})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]


class Oracle(torch.nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.full((images.shape[0], 3, 240, 240), -20.0)
        logits[:, 0, 10:20, 10:20] = 20.0
        return logits


class HeldoutEvaluationTests(unittest.TestCase):
    def test_protocol_accepts_only_original_split_and_final_checkpoint(self) -> None:
        data = manifest()
        config = DINOv3SegmentationConfig()
        result = MODULE.verify_frozen_protocol(checkpoint(data, config), data, config)
        self.assertEqual(result["patient_counts"], {"train": 876, "validation": 187, "test": 188})
        self.assertEqual(result["checkpoint_completed_epochs"], 8)
        self.assertEqual(result["checkpoint_role"], "recovered_epoch8_last")
        self.assertEqual(result["threshold"], 0.5)

    def test_checkpoint_file_guard_checks_complete_size_and_sha256(self) -> None:
        payload = b"verified recovered checkpoint fixture"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "last.pt"
            path.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(
                MODULE.verify_checkpoint_file(
                    path, expected_sha256=expected, expected_size=len(payload)
                ),
                expected,
            )
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                MODULE.verify_checkpoint_file(
                    path, expected_sha256="0" * 64, expected_size=len(payload)
                )

    def test_protocol_rejects_metadata_without_final_model_state(self) -> None:
        data = manifest()
        config = DINOv3SegmentationConfig()
        saved = checkpoint(data, config)
        saved["model_state"] = {}
        with self.assertRaisesRegex(ValueError, "non-empty"):
            MODULE.verify_frozen_protocol(saved, data, config)

    def test_protocol_rejects_prior_test_access_and_overlap(self) -> None:
        data = manifest()
        config = DINOv3SegmentationConfig()
        saved = checkpoint(data, config)
        saved["dataset_metadata"]["test_split_loaded"] = True
        with self.assertRaisesRegex(ValueError, "previously loaded"):
            MODULE.verify_frozen_protocol(saved, data, config)

        saved = checkpoint(data, config)
        saved["dataset_metadata"]["train_patients"][0] = data["splits"]["test"][0]
        with self.assertRaisesRegex(ValueError, "training patients"):
            MODULE.verify_frozen_protocol(saved, data, config)

    def test_aggregate_metric_matches_ws1_global_dice_without_ids(self) -> None:
        result = MODULE.evaluate_aggregate(
            Oracle(), DataLoader(TinyDataset(), batch_size=2), device=torch.device("cpu")
        )
        self.assertEqual(result["patients_evaluated"], 2)
        self.assertEqual(result["slices_evaluated"], 2)
        self.assertEqual(result["dice"]["WT"], 1.0)
        self.assertEqual(result["dice"]["TC"], 1.0)
        self.assertEqual(result["dice"]["ET"], 1.0)
        self.assertNotIn("patient_id", result)

    def test_aggregate_writer_refuses_overwrite_and_contains_no_ids(self) -> None:
        report = {"metrics": {"macro_dice": 0.5}, "privacy": "aggregate_only"}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "new-results"
            path = MODULE._write_aggregate_only(output, report)
            self.assertEqual(path.name, "aggregate_test_metrics.json")
            self.assertNotIn("patient", path.read_text())
            with self.assertRaises(FileExistsError):
                MODULE._write_aggregate_only(output, report)


if __name__ == "__main__":
    unittest.main()
