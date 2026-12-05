# Workstream 1 final held-out evaluation

This workflow evaluates the existing final Epoch 8 Workstream 1 checkpoint on
the original 188-patient BraTS 2023 GLI held-out split. It does not train,
regenerate the split, execute the research notebook, tune a threshold, or write
patient-level results.

The protocol is intentionally one-time and frozen:

- original manifest: seed 42, 876 train / 187 validation / 188 test patients;
- checkpoint: Epoch 8 `best.pt`, SHA-256
  `f229f2bbc7d9b953926d665bfa2b3876f869513ad445d8f573a8da2e21d42c60`;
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
  --trained-checkpoint /content/drive/MyDrive/CAP6411/checkpoints/full_cohort/dinov3_vitb16_brats_full_cohort/best.pt \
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
