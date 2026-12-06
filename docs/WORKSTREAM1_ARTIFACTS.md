# Workstream 1 model artifacts

Three checkpoints of the same full-cohort run (seed 42, 876/187/188 split) are
in use. Each reported result belongs to exactly one of them:

| Checkpoint | Validation Macro Dice | Used for |
|---|---:|---|
| 8 completed epochs (final WS1 baseline) | 0.844064 | Workstream 1 final validation, the one-time held-out test evaluation, and the BALM validation-only sensitivity check |
| 6 completed epochs (epoch index 5) | 0.835182 | all current BALM and Workstream 4 results |
| 2 completed epochs | 0.819176 | original WS2/WS3 integration and the superseded earlier BALM/WS4 results |

The 6-epoch checkpoint was the only trained checkpoint available to the
BALM/WS4 workstream when those experiments were run, so the main BALM and WS4
numbers are 6-epoch results. The core BALM comparison was later repeated on the
8-epoch adapter/decoder export as a validation-only sensitivity check
([`BALM.md`](BALM.md#sensitivity-to-the-final-checkpoint-epoch-8)). No BALM or
WS4 result has been computed on the test split, and none may be placed beside
the 8-epoch test result.

## Final Epoch 8 checkpoint (Workstream 1 baseline)

The final Workstream 1 baseline completed eight full-cohort epochs and recorded
validation Dice of WT `0.8788256492784942`, TC `0.8833396650141636`, ET
`0.7700261015796215`, and Macro `0.8440638052907596`. The finalized notebook
records this SHA-256 for the final `best.pt` checkpoint:

```text
f229f2bbc7d9b953926d665bfa2b3876f869513ad445d8f573a8da2e21d42c60
```

That byte-identical `best.pt` is unavailable. The held-out evaluation
([`WORKSTREAM1_HELDOUT_EVALUATION.md`](WORKSTREAM1_HELDOUT_EVALUATION.md)) uses
the recovered `last.pt` from the same final epoch (SHA-256
`fab5c152a5e9adc7d53f020e413b8255e24ed50ed4636620316e59361dff7fec`), whose
stored best validation Macro Dice equals the epoch-8 value. It gave test Macro
Dice 0.834162 (WT 0.875960, TC 0.854868, ET 0.771657) on the 188 held-out
patients. The full checkpoint is available only to authorized team members and
is not committed or publicly linked.

An inference-only adapter/decoder export of this checkpoint was made from
`last.pt` (epoch index 7) and is kept in restricted team storage:

```text
File:    dinov3_vitb16_brats_epoch8_adapter_decoder.pt
SHA-256: 7da6450d4d10d0dad2ae3f129be557e8dc7d968cce5f96ee72a853ef8e9dde27
Source full-checkpoint SHA-256 (last.pt):
         fab5c152a5e9adc7d53f020e413b8255e24ed50ed4636620316e59361dff7fec
```

It reproduces the recorded validation Macro Dice (0.8441) and is used only for
the BALM validation-only sensitivity check.

## Epoch 6 artifact (BALM and Workstream 4 results)

The BALM results ([`BALM.md`](BALM.md)) and the Workstream 4 evaluation use an
inference-only export of an intermediate `best.pt` of the same run, saved
before epochs 7–8 had finished. It holds epoch index 5, i.e. 6 completed
epochs, selected by validation Macro Dice. Export it with the same tool:

```bash
PYTHONPATH=src python -m cap6411_atm.models.artifacts best.pt dinov3_vitb16_brats_epoch5_adapter_decoder.pt
```

```text
Size:    5,276,889 bytes
SHA-256: 1b6703b44af5a95c23808addf187b3053c5a0f2aec2d8972d5ed8fd5398073b5
Source full-checkpoint SHA-256 (best.pt, 358,742,443 bytes):
         a11115dda9820f6e9d30b513e1f3119a1aa9bbf54757ca763a686369c0f91349
```

| Metric | Epoch 6 (index 5) validation Dice |
|---|---:|
| WT | 0.87901291 |
| TC | 0.86481116 |
| ET | 0.76172233 |
| Macro | 0.83518213 |

The Workstream 4 evaluation reproduces this Macro Dice exactly (0.8352 raw;
0.8346 after the A1 clean-up rule). Because the checkpoint was selected on the
validation split, its validation score is slightly optimistic. This checkpoint
has not been evaluated on the test split.

## Epoch 2 artifact (original integration, superseded results)

This section describes the historical **Epoch 2** artifact used for the
original WS2/WS3 integration and for the earlier BALM/WS4 results, which the
Epoch 6 results above supersede. It is neither the final eight-epoch checkpoint
nor the checkpoint behind the current BALM results.

`dinov3_vitb16_brats_epoch2_adapter_decoder.pt` is an inference-only export from the best checkpoint after two full-cohort
epochs. It contains 27 CPU tensors (the trained MRI adapter and segmentation
decoder only) plus sanitized model and validation metadata.

```text
Size:    5,276,889 bytes
SHA-256: ed0d84caf6bb6d4dcb4ee2dc29dc911c628406204e9683e7cde3b280b796314b
Source full-checkpoint SHA-256:
         fca82cd0e7c94c0e0baebf36b35dd8c3a78ca251ffa8e08b14a059489b3ffd7e
```

The artifact does **not** contain the DINOv3 backbone, optimizer, AMP scaler,
RNG state, patient identifiers, MRI data, credentials, or private filesystem
paths. The original 358,740,011-byte training checkpoint remains private and
unchanged.

The artifact records these full-validation results:

| Metric | Epoch 2 validation Dice |
|---|---:|
| WT | 0.86898142 |
| TC | 0.85647742 |
| ET | 0.73206816 |
| Macro | 0.81917567 |

These are global voxel-count Dice values on the 187-patient validation split,
not test results. This checkpoint has not been evaluated on the test split.

## Access and licensing boundary

The official DINOv3 code and weights use Meta's DINOv3 License. Authorized
users must accept the applicable terms and obtain
`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` through Meta's official gated
access process. Do not copy that checkpoint into this repository or the team
artifact package. Redistribution of DINOv3 materials or derivatives is subject
to the license, including its requirement to provide the license terms.

The adapter/decoder artifact is kept in restricted team storage because public
redistribution has not been cleared against every applicable DINOv3 and BraTS
term. Grant access only to specifically authorized teammates; do not enable
public or anyone-with-the-link access. This document is an engineering access
boundary, not legal advice.

Official references:

- DINOv3 repository and license: <https://github.com/facebookresearch/dinov3>
- Official gated ViT-B/16 model card:
  <https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m>
- BraTS data access must be obtained through the challenge's authorized
  distribution channel; the dataset and patient files are never part of this
  package: <https://www.synapse.org/Synapse:syn51156910/wiki/627000> and
  <https://www.synapse.org/Synapse:syn51514132>.

The authenticated BraTS 2023 Data Terms and Conditions apply
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) to the BraTS
2023 data. Use is restricted to noncommercial purposes and requires appropriate
attribution and the required flagship and challenge-specific publications.
Authorized users must independently obtain the data through Synapse and accept
its access conditions. The dataset license does not automatically apply to this
repository's independently authored source code or official DINOv3 pretrained
weights. Synapse's general controlled-data access and redistribution rules may
require separate consideration and are not superseded by this summary.

> Data used in this publication were obtained as part of the Brain Tumor
> Segmentation (BraTS) Challenge project through Synapse ID: syn51156910.

## Load the artifact

First construct the exact official backbone using the audited revision and the
authorized local checkpoint. Then load the adapter and decoder strictly:

```python
import torch

from cap6411_atm.models import (
    DINOv3SegmentationConfig,
    build_pretrained_brats_dinov3,
    load_adapter_decoder_artifact,
)

config = DINOv3SegmentationConfig.from_json(
    "configs/dinov3_vitb16_brats.json"
)
model = build_pretrained_brats_dinov3(
    repository="/path/to/dinov3",
    checkpoint=(
        "/authorized/path/"
        "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    ),
    config=config,
)
metadata = load_adapter_decoder_artifact(
    model,
    "/restricted/team/path/dinov3_vitb16_brats_epoch2_adapter_decoder.pt",
)
assert metadata["validation"]["split"] == "validation"
model.eval()
```

The loader validates the schema, target order, and every model-configuration
field. It loads only `model.adapter` and `model.decoder`; the independently
obtained official backbone remains frozen and unchanged.

## Inference and feature extraction

`images` must be the existing dataset loader's normalized float tensor in
T1n/T1c/T2w/T2f order:

```python
with torch.inference_mode():
    images = batch["image"].to(device)       # [B, 4, 240, 240]
    logits = model(images)                   # [B, 3, 240, 240]
    probabilities = logits.sigmoid()         # WT, TC, ET
    predictions = probabilities >= 0.5

    features = model.extract_features(images)
    assert len(features) == 4
    assert all(x.shape[1:] == (768, 15, 15) for x in features)
    baseline_logits = model.decode_features(features)
```

Use `StreamingDice(threshold=0.5)` for the committed global validation
protocol. Keep the patient manifest, preprocessing, validation patients, and
channel order unchanged when comparing merged and unmerged paths.

## Export procedure for an authorized checkpoint custodian

The original checkpoint is read but never changed:

```bash
python - <<'PY'
from cap6411_atm.models import export_adapter_decoder_artifact

export_adapter_decoder_artifact(
    "/private/path/to/best.pt",
    "/restricted/team/path/dinov3_vitb16_brats_epoch2_adapter_decoder.pt",
)
PY
```

Verify the result:

```bash
python - <<'PY'
from cap6411_atm.models import sha256_file

path = "/restricted/team/path/dinov3_vitb16_brats_epoch2_adapter_decoder.pt"
print(sha256_file(path))
PY
```

Do not export or share the full `model_state`, because it embeds the official
DINOv3 backbone. Do not add any `.pt` artifact to Git.

## Required and optional teammate inputs

Required for trained inference:

- this repository at the documented commit;
- official DINOv3 source revision
  `6876159a11b4df116f30f667f8c9888617df0751`;
- each teammate's independently authorized official ViT-B/16 checkpoint;
- the restricted adapter/decoder artifact and matching SHA-256;
- BraTS data and split manifest only when running data-backed inference or
  validation.

Optional:

- the private full training checkpoint, needed only for exact optimizer/RNG
  resume and not needed for inference or token-merging integration;
- validation history JSON, because the sanitized artifact already records the
  selected epoch's metrics;
- the BraTS archive for weight-free interface development.

Token-merging and reconstruction development can run without any restricted
weights or MRI data using `SyntheticDINOv3ViTB16` in
`tests/test_dinov3_segmentation.py`. Zero-merging equivalence, spatial order,
shape, dtype, device, batch isolation, and gradient tests should pass before a
trained comparison is attempted.
