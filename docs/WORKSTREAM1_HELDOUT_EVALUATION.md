# Workstream 1 final held-out evaluation

This workflow evaluates the existing final Epoch 8 Workstream 1 checkpoint on
the original 188-patient BraTS 2023 GLI held-out split. It does not train,
regenerate the split, execute the research notebook, tune a threshold, or write
patient-level results.

The protocol is intentionally one-time and frozen:

- original manifest: seed 42, 876 train / 187 validation / 188 test patients;
- checkpoint: recovered Epoch 8 `last.pt`, SHA-256
  `fab5c152a5e9adc7d53f020e413b8255e24ed50ed4636620316e59361dff7fec`,
  size `358743595` bytes;
- the originally recorded `best.pt` SHA-256 remains
  `f229f2bbc7d9b953926d665bfa2b3876f869513ad445d8f573a8da2e21d42c60`,
  but that byte-identical file is unavailable and is not substituted or
  relabeled by this workflow;
- preprocessing: `BraTSAxialSliceDataset` nonzero per-modality z-score and
  overlapping WT/TC/ET targets;
- inference: raw logits, `model.eval()`, `torch.inference_mode()`, CUDA AMP by
  default;
- threshold: fixed at 0.5 from the checkpoint training configuration;
- metric: `StreamingDice`, which aggregates voxel counts over the complete
  cohort before computing WT, TC, ET, and their unweighted macro mean;
- empty convention: a region scores 1 only when its prediction and target are
  both empty over the entire evaluated cohort;
- output: one aggregate JSON file, with no patient identifiers, predictions, or
  patient-level rows.

The script verifies that the checkpoint metadata contains the complete original
train and validation patient sets, says that test data were not loaded, and is
disjoint from the manifest test set. It never generates a replacement split.

## Epoch 8 held-out execution provenance

The one-time held-out evaluation was executed from Git base commit
`99a5a2362cf7bf130e30f9b069e6564ddbe8d25a` while the recovered-checkpoint
changes in this branch were still uncommitted. Therefore, the result JSON's
`repository_commit` field identifies the base `HEAD`, not a claim that the
executed script was identical to that commit. The exact executed
`scripts/ws1_evaluate_heldout.py` bytes had SHA-256
`259e08922683fa77ef80e4d6c2a8e2cd732ef7f7ea58dcf38faff906b435abdf`.

The immutable aggregate result file had SHA-256
`15de17e9090a4f5f9b7505aab9eb9689d27ba45e75b07eeadb61884b94b15c77`.
It records 188 patients and 29,140 axial slices, with Dice scores WT
`0.8759597401566107`, TC `0.854868225946759`, ET
`0.7716571681247674`, and Macro `0.834161711409379`. It was produced on CPU
with AMP disabled. No rerun or metric rewriting was used to correct the
provenance record.

## Google Colab setup

Use the repository branch containing this script and mount the authorized
private Drive locations. The BraTS ZIP is read directly; do not extract it.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%cd /content/CAP6411-Adaptive-Token-Merging
!git switch feature/ws1-heldout-evaluation
!pip install -r requirements.txt
!pip install -e . --no-deps
```

Set these paths to the existing authorized files. Use a new private output
directory; the script refuses to overwrite one that already exists.

```bash
!python scripts/ws1_evaluate_heldout.py \
  --archive /content/drive/MyDrive/CAP6411/datasets/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip \
  --manifest /content/drive/MyDrive/CAP6411/brats2023_gli_split_seed42.json \
  --inspection-config configs/brats2023_gli_inspection.json \
  --model-config configs/dinov3_vitb16_brats.json \
  --dinov3-repo /content/dinov3 \
  --dinov3-checkpoint /content/drive/MyDrive/CAP6411/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
  --trained-checkpoint /content/drive/MyDrive/CAP6411/checkpoints/full_cohort/dinov3_vitb16_brats_full_cohort/last.pt \
  --output-dir /content/drive/MyDrive/CAP6411/final_test_epoch8_aggregate \
  --batch-size 16 \
  --device cuda \
  --confirm-final-test evaluate-the-untouched-188-patient-test-split
```

Success requires exactly 188 patients and 29,140 slices. The only output is:

```text
final_test_epoch8_aggregate/aggregate_test_metrics.json
```

Keep that directory private until the aggregate result has been reviewed. Do
not run alternative thresholds or select a new checkpoint after seeing the test
metrics. The test result must be labeled separately from validation results.

## Scope of this result

This test result belongs to the final Epoch 8 full model only. The BALM and
Workstream 4 results were measured with the earlier Epoch 6 checkpoint
(validation Macro Dice 0.8352) on the validation split. Their validation-only
sensitivity check on Epoch 8 (`BALM.md`) also never touched the test split. No
merging result may be reported beside this test result as if it had been
measured on the test split. See `WORKSTREAM1_ARTIFACTS.md` for the checkpoint table.
