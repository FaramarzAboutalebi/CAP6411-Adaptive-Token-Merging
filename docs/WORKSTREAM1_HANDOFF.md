# Workstream 1 handoff: BraTS DINOv3 segmentation baseline

## Status and scope

Workstream 1 provides a reproducible 2D axial BraTS 2023 Adult Glioma
segmentation baseline built around a frozen official DINOv3 ViT-B/16 encoder.
The data inspection, patient splitting, preprocessing, dataset, model, training,
checkpointing, and validation-metric interfaces are implemented in this
repository. Two pilot experiments and eight full-cohort epochs have been
completed in Google Colab; their validation results are recorded below.

This is primarily a **validation handoff**. Validation was used for checkpoint
selection. The final Epoch 8 checkpoint was afterwards evaluated once on the
188-patient held-out test split (Macro Dice 0.834162); see
`docs/WORKSTREAM1_HELDOUT_EVALUATION.md`. No other checkpoint has been
evaluated on the test split.

## 1. Dataset and target contract

- Dataset: BraTS 2023 Adult Glioma (BraTS-GLI) training archive,
  `ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`.
- Verified cohort size: 1,251 patients.
- Patient-level split seed: 42.
- Train: 876 patients (70%).
- Validation: 187 patients (15%).
- Test: 188 patients (15%).
- Expected volume geometry: 240 × 240 × 155 voxels at 1 × 1 × 1 mm.
- BraTS labels: background 0 and tumor labels 1, 2, and 3.

The loader emits one 2D axial slice at a time:

```text
image  : float32 [4, 240, 240] in T1n, T1c, T2w, T2f order
target : float32 [3, 240, 240] in WT, TC, ET order
```

The explicit archive-to-loader modality mapping must be preserved:

| Loader role | BraTS 2023 modality | Filename suffix |
|---|---|---|
| `t1` | T1n | `-t1n.nii.gz` |
| `t1ce` | T1c | `-t1c.nii.gz` |
| `t2` | T2w | `-t2w.nii.gz` |
| `flair` | T2f | `-t2f.nii.gz` |
| `segmentation` | Label mask | `-seg.nii.gz` |

Targets are overlapping binary regions, not mutually exclusive classes:

- Whole tumor (WT): labels 1, 2, or 3.
- Tumor core (TC): labels 1 or 3.
- Enhancing tumor (ET): label 3.

`BraTSAxialSliceDataset` applies the patient manifest before enumerating slices,
so slices from one patient cannot cross split boundaries. Training code creates
only train and validation datasets; it does not construct the test dataset.

## 2. Exact DINOv3 model

The official DINOv3 source checkout is pinned to:

```text
6876159a11b4df116f30f667f8c9888617df0751
```

The required official checkpoint is:

```text
dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

The implementation verifies the Git revision and checkpoint filename and does
not silently fall back to random weights.

| Component | Configuration |
|---|---|
| Backbone entry point | `dinov3_vitb16` |
| Input | `[B, 4, 240, 240]` |
| MRI adapter | Biased trainable `Conv2d(4, 3, kernel_size=1)` |
| Patch size | 16 × 16 |
| Patch grid | 15 × 15 = 225 spatial tokens |
| Embedding dimension | 768 |
| Transformer blocks | 12 |
| Special tokens | One class token and four storage tokens |
| Feature taps | Zero-based blocks `[2, 5, 8, 11]` |
| Dense features | Four normalized maps, each `[B, 768, 15, 15]` |
| Lateral width | 128 channels per feature map |
| Decoder widths | `[128, 96, 64, 32]` |
| Decoder scaling | Four 2× bilinear/refinement stages |
| Output | Raw logits `[B, 3, 240, 240]` for WT, TC, ET |

Backbone parameters have `requires_grad=False` and remain in evaluation mode.
The encoder is deliberately not wrapped in `no_grad()` during training because
the loss gradient must pass through its frozen operations to reach the MRI
adapter. Only the adapter and decoder are optimized.

## 3. Reproducible training pipeline

### Preprocessing and loading

Each MRI modality is converted to float32 and independently normalized with a
z-score computed over finite, nonzero voxels. Background remains zero.
Non-finite values are treated as invalid/background. Empty foreground or
near-zero foreground variance produces an all-zero modality rather than NaN or
Inf. The loader validates shape, spacing, affine alignment, file completeness,
and segmentation labels.

Patients are read individually from the ZIP. Only one patient's files are
temporarily extracted at a time. The patient-local batch sampler keeps every
batch within one patient. Pilot runs may use a bounded disk cache; full-cohort
training uses `cache_dir: null` to prevent normalized patient arrays from
exhausting Colab storage while retaining the one-patient in-memory LRU.

### Optimization defaults

The committed baseline configuration is
`configs/brats2023_gli_baseline_training.json`:

| Setting | Value |
|---|---:|
| Random seed | 42 |
| Physical batch size | 2 |
| Mixed precision | CUDA AMP enabled |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Gradient clipping | L2 norm 1.0 |
| Gradient accumulation | 1 step |
| BCE weight | 0.5 |
| Soft-Dice weight | 0.5 |
| Dice smoothing | 1e-6 |
| Validation threshold | Sigmoid probability 0.5 |

The loss is multi-label BCE-with-logits plus channel-balanced soft Dice. No
sigmoid or softmax is applied inside the model.

### Pilot selection and metrics

Pilot patients are selected deterministically and as complete patients from the
existing train and validation splits. Training uses seed 42; validation uses
seed 43. Pilot histories are explicitly marked `scope: pilot`,
`pilot_metrics: true`, and
`metrics_scope: deterministic_patient_subset`.

Validation Dice is accumulated globally over all evaluated slices before it is
computed separately for WT, TC, and ET. Empty slices therefore do not receive
automatic perfect scores. If an entire evaluated channel has neither predicted
nor target voxels, Dice is defined as 1.0 and its `all_empty` flag is true.
Macro Dice is the unweighted mean of WT, TC, and ET Dice.

### Checkpoints and resume

Every epoch atomically writes `last.pt`, conditionally updates `best.pt` using
validation Macro Dice, and writes `history.json`. A checkpoint contains:

- model state, including adapter, backbone, and decoder;
- AdamW optimizer state and AMP scaler state;
- training and model configurations;
- selected patient IDs and dataset metadata;
- epoch history and best validation Macro Dice;
- Python, NumPy, PyTorch, and CUDA RNG state; and
- environment metadata and Git commit when available.

Resume validates the seed, pilot mode/counts, archive, and manifest. It refuses
a checkpoint whose metadata says the isolated test split was loaded.

## 4. Completed pilot experiments

Two pilot models were trained with the Workstream 1 pipeline:

| Pilot | Training patients | Validation patients during pilot | Status |
|---|---:|---:|---|
| Initial pilot | 8 | 4 | Completed |
| Expanded pilot | 32 | 8 | Completed |

For the fair comparison below, both trained models were evaluated on the same
eight validation patients. These comparison numbers are validation results,
not independent test results. They are the completed-pilot results supplied for
this handoff; they were not recomputed locally because the Google Drive
checkpoints and experiment outputs are intentionally outside this repository.

| Metric | 8-patient model | 32-patient model |
|---|---:|---:|
| WT Dice | 0.8514 | 0.8679 |
| TC Dice | 0.7339 | 0.7529 |
| ET Dice | 0.5730 | 0.6953 |
| Macro Dice | 0.7194 | 0.7720 |

The expanded pilot improved all three regions on the common validation cohort,
with the largest absolute gain in ET Dice (+0.1223). On the ET-negative
validation patient, false-positive ET pixels decreased from 52,011 to 17,878:

```text
(52,011 - 17,878) / 52,011 = 0.6563 ≈ 65.6% reduction
```

## 5. Completed full-cohort baseline

The full-cohort run used the official frozen DINOv3 ViT-B/16 backbone, trainable
MRI adapter and decoder, batch size 2, AdamW, CUDA AMP, and persistent disk
caching disabled. It trained on all 876 training patients and validated on all
187 validation patients. Eight epochs completed. The checked-in storage-safe
configuration intentionally starts with a one-epoch target. The finalized
notebook records the runtime overrides and checkpoint resumes that raised the
total target to eight without rewriting the original configuration.

| Validation metric | Epoch 1 | Epoch 2 |
|---|---:|---:|
| WT Dice | 0.84847853 | 0.86898142 |
| TC Dice | 0.81595193 | 0.85647742 |
| ET Dice | 0.71793982 | 0.73206816 |
| Macro Dice | 0.79412342 | 0.81917567 |

These are global thresholded **validation** Dice values from the repository's
`StreamingDice` implementation. They are not test results.

The table above is preserved as the historical Epoch 1–2 record. The final
eight-epoch Workstream 1 baseline reached:

| Validation metric | Epoch 8 final baseline |
|---|---:|
| WT Dice | 0.8788256492784942 |
| TC Dice | 0.8833396650141636 |
| ET Dice | 0.7700261015796215 |
| Macro Dice | 0.8440638052907596 |

The finalized notebook records the final `best.pt` SHA-256 as
`f229f2bbc7d9b953926d665bfa2b3876f869513ad445d8f573a8da2e21d42c60`.
This is a recorded Colab verification output; GitHub does not contain the
checkpoint and cannot independently re-hash it. That byte-identical file is
unavailable; the recovered `last.pt` of the same final epoch (SHA-256
`fab5c152a5e9adc7d53f020e413b8255e24ed50ed4636620316e59361dff7fec`) is held by
authorized team members and is the checkpoint used for the held-out evaluation.

**Checkpoint boundary:** No downstream experiment used the Epoch 8 checkpoint.

| Results | Checkpoint | Validation Macro Dice |
|---|---|---:|
| Workstream 1 final baseline and held-out test; BALM sensitivity check (validation only) | Epoch 8 (8 completed epochs) | 0.844064 |
| Main BALM and Workstream 4 results | Epoch 6 (epoch index 5, an intermediate `best.pt` of the same run) | 0.835182 |
| Original WS2/WS3 integration; earlier BALM/WS4 results (superseded) | Epoch 2 | 0.819176 |

The Epoch 6 checkpoint was the only trained checkpoint available to the
BALM/WS4 workstream when those experiments were run. Their metrics remain
labeled as Epoch 6 results. The core BALM comparison was repeated on the Epoch 8
adapter/decoder export as a validation-only sensitivity check (`docs/BALM.md`);
it confirms the Epoch 6 conclusions and does not touch the test split.

Trained checkpoints are not distributed through GitHub. The recommended team
artifact is the sanitized adapter/decoder-only export documented in
`docs/WORKSTREAM1_ARTIFACTS.md`. It excludes the official DINOv3 backbone,
optimizer/scaler/RNG state, patient identifiers, and private paths. Authorized
teammates obtain it from restricted team storage and obtain the official gated
backbone independently. The full training checkpoint remains private and is
needed only for exact training resume.

## 6. Reproducible setup, checkpoint loading, and validation

Create a Python 3.10+ environment, install a platform-appropriate PyTorch build,
then install this repository:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
```

Clone the official DINOv3 source and pin the audited revision:

```bash
git clone https://github.com/facebookresearch/dinov3.git /path/to/dinov3
git -C /path/to/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751
python -m pip install -e /path/to/dinov3 --no-deps
python -m pip install -r /path/to/dinov3/requirements.txt
```

Request the gated ViT-B/16 LVD-1689M checkpoint through Meta's official DINOv3
access process. The required filename is
`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`. Do not share download URLs,
tokens, or weight files. Obtain BraTS 2023 GLI through its authorized channel
and keep the ZIP and patient manifest outside the repository.

The sanitized notebook
`notebooks/CAP6411_Workstream1_Setup.ipynb` provides executable, guarded cells
for configuring local private paths, loading the dataset and authorized
weights, running validation, and resuming training. It retains saved textual
outputs and aggregate scientific plots as research evidence. It contains no raw
BraTS MRI or ground-truth image payload, credential, weight tensor, checkpoint
binary, or dataset archive. Colab and restricted-storage path strings remain as
reproducibility context; they are not access credentials.

BraTS 2023 GLI is controlled-access data. Register with Synapse, request access
through the official BraTS 2023 data area, and accept the post-challenge terms
before downloading from the controlled BraTS-GLI folder:

- <https://www.synapse.org/Synapse:syn51156910/challenge/>
- <https://www.synapse.org/Synapse:syn51156910/wiki/627000>
- <https://www.synapse.org/Synapse:syn51514132>

The authenticated BraTS 2023 Data Terms and Conditions apply
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) to the BraTS
2023 data: use is noncommercial and requires attribution and the organizer's
required flagship and challenge-specific citations. Authorized users must
independently obtain the data through Synapse and accept its access conditions.
This dataset license does not automatically apply to independently authored
repository source code or official DINOv3 pretrained weights. Synapse's general
controlled-data access and redistribution restrictions may require separate
consideration; do not redistribute MRI volumes, masks, archives, or manifests.
Use the required attribution statement:

> Data used in this publication were obtained as part of the Brain Tumor
> Segmentation (BraTS) Challenge project through Synapse ID: syn51156910.

To load an authorized trained checkpoint, construct the official backbone with
`build_pretrained_brats_dinov3(...)`, then restore the strict model state:

```python
import torch
from cap6411_atm.models import (
    DINOv3SegmentationConfig,
    build_pretrained_brats_dinov3,
)

config = DINOv3SegmentationConfig.from_json("configs/dinov3_vitb16_brats.json")
model = build_pretrained_brats_dinov3(
    repository="/path/to/dinov3",
    checkpoint="/private/path/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    config=config,
)
checkpoint = torch.load(
    "/private/path/trained_checkpoint.pt",
    map_location="cpu",
    weights_only=False,
)
assert checkpoint["dataset_metadata"]["test_split_loaded"] is False
model.load_state_dict(checkpoint["model_state"], strict=True)
model.eval()
```

For inference and token-merging integration, prefer the smaller sanitized
artifact rather than the full checkpoint:

```python
from cap6411_atm.models import load_adapter_decoder_artifact

metadata = load_adapter_decoder_artifact(
    model,
    "/restricted/team/path/dinov3_vitb16_brats_epoch2_adapter_decoder.pt",
)
model.eval()
```

See `docs/WORKSTREAM1_ARTIFACTS.md` for its checksum, security boundary,
authorized access requirements, export procedure, and inference example.

Use `BraTSAxialSliceDataset` with `split="validation"`, the checkpoint's stored
`validation_patients`, `PatientSubset`, `PatientLocalBatchSampler`, and
`StreamingDice` to reproduce validation. Use `cache_dir=None` for full-cohort
work. Apply sigmoid only for independent WT/TC/ET probabilities or thresholded
masks; the model returns raw logits.

To resume without repeating completed epochs, set the runtime configuration's
`epochs` to the desired total and invoke:

```bash
python -m cap6411_atm.training.baseline \
  --config /private/runtime/full_cohort_resume.json \
  --resume /private/checkpoints/full_cohort/last.pt
```

`resume_from_checkpoint` returns `checkpoint["epoch"] + 1`, restores model,
optimizer, AMP scaler, history, and Python/NumPy/PyTorch RNG state, and therefore
starts after the last completed zero-based epoch. The runtime config must keep
the same seed, pilot settings, manifest, and archive. Never edit or recommit the
private checkpoint.

## 7. Adaptive token-merging integration guidance

Token merging and reconstruction are now implemented and integrated with the
frozen DINOv3 encoder; see `docs/TOKEN_MERGING_INTEGRATION.md` and
`docs/BALM.md`. The original integration used the Epoch 2 Workstream 1
artifact, and the current BALM results use the Epoch 6 artifact. This handoff
does not transfer their measurements to the final Epoch 8 baseline.

The baseline deliberately exposes two model boundaries:

```python
features = model.extract_features(images)
logits = model.decode_features(features)
```

`extract_features` returns four dense `[B, 768, 15, 15]` maps from blocks
2, 5, 8, and 11. `decode_features` requires four maps with exactly those dense
shapes. The integrated token-merging path reconstructs all 225 spatial
positions in original row-major order before calling the current decoder.

The implemented standalone merge/reconstruction contract is:

```text
merged, state = merger(patch_tokens [B, 225, 768], grid_size=(15, 15))
dense = reconstructor(merged [B, M, 768], state)  # [B, 225, 768]
```

The state is per sample and retains the original grid, original-to-merged
assignments, aggregation weights/token sizes, and spatial coordinates. Protect
the one class token and four storage tokens from spatial merging; derive the
special-token offset from the backbone rather than hard-coding five.

Integration tests cover:

- zero merge ratio reproduces the unmerged baseline numerically;
- reconstruction restores 225 tokens in row-major order;
- batch elements, dtype, device, and embedding dimension remain independent;
- gradients follow the intended path;
- every feature tap has defined merge/reconstruction semantics; and
- comparisons use the same preprocessing, patient IDs, threshold, and metric.

Standalone post-encoder merging cannot accelerate DINOv3. The integrated WS2
path instead merges between encoder blocks, protects class/storage tokens,
recomputes rotary positions from merged spatial centroids, and reconstructs the
dense feature taps. See the integration documentation and tests for the exact
supported configurations and verification boundary.

## 8. Limitations and claims boundary

- Eight full-cohort epochs completed. This is the final Workstream 1 training
  record, but it is not by itself evidence of convergence.
- Validation data was used for checkpoint selection and model-development
  comparisons.
- The fair comparison reused the same eight validation patients; it is not an
  independent evaluation.
- The 188-patient test split was evaluated once, with the final Epoch 8
  checkpoint and a frozen protocol. It must not be used for further model or
  threshold selection.
- One held-out split does not establish external-dataset generalization.
- The repository's `StreamingDice` implementation computes global thresholded
  Dice, not patient-averaged Dice. The pilot table should retain its supplied
  provenance unless it is recomputed from the saved checkpoints with the
  documented evaluation procedure.
- The model uses 2D axial slices and does not model through-plane context.
- Independent WT/TC/ET heads do not guarantee nested predictions.
- Patch-16 features may limit small-lesion and boundary accuracy, especially ET.
- Adaptive token-merging results are documented separately and were measured
  with the Epoch 6 artifact (earlier with Epoch 2), not this final Epoch 8
  baseline.

Any presentation or report must label the pilot comparison as a
**same-eight-patient validation comparison** and the full-cohort tables as
**187-patient validation results**, with the Epoch 2, Epoch 6 and Epoch 8
checkpoints identified explicitly. Only the Epoch 8 held-out result is a
test result.
