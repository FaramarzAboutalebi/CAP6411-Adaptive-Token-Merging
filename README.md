# CAP 6411 — Content-Adaptive Token Merging for Brain MRI Segmentation

**Course:** CAP 6411 — Computer Vision Systems, Fall 2026  
**Topic:** #2 — Content-adaptive token merging for dense & geometric foundation models  
**Team:** Jordan Becci, Anirudh Narasimha Bharadwaj, Faramarz Aboutalebi, and Geno

## Project Goal

We will investigate whether content-adaptive token merging can accelerate brain MRI tumor segmentation while preserving important tumor boundaries.

**Planned pipeline:**

Brain MRI (BraTS) → DINOv3 encoder → Adaptive token merging → Dense feature reconstruction → Segmentation head → Tumor prediction

We will compare four approaches:

1. Original model without merging
2. Lower-resolution input
3. Uniform token merging
4. Content-adaptive token merging

**Main research question:** At similar inference latency, can adaptive token merging preserve segmentation quality better than simply lowering image resolution?

Our main metrics will include Dice score, boundary quality, inference latency, and peak GPU memory.

Workstream 1 uses the BraTS 2023 Adult Glioma (BraTS-GLI) dataset with T1n,
T1c, T2w, and T2f MRI modalities. The implemented baseline uses a frozen
official DINOv3 ViT-B/16 encoder, a trainable four-to-three-channel MRI
adapter, and a lightweight WT/TC/ET segmentation decoder.

**Current status:** Dataset inspection, patient-level splitting, preprocessing,
the DINOv3 segmentation baseline, checkpoint resume, and eight full-cohort
training epochs are complete. The final Workstream 1 baseline reached validation
Dice of **0.8788256492784942 WT**, **0.8833396650141636 TC**, and
**0.7700261015796215 ET**, for Macro Dice **0.8440638052907596** on the
187-patient validation split. Its one-time evaluation on the untouched
188-patient held-out test split gave Macro Dice **0.834162** (WT 0.875960,
TC 0.854868, ET 0.771657; see
[`docs/WORKSTREAM1_HELDOUT_EVALUATION.md`](docs/WORKSTREAM1_HELDOUT_EVALUATION.md)).
Adaptive token merging is complete: **BALM** (boundary-aware local merging,
[`docs/BALM.md`](docs/BALM.md)) matches the full model's validation Macro Dice to within 0.001
(0.8347 vs 0.8346) with 100 of 225 encoder tokens at 1.45× measured
speed, and beats lowering the input resolution at every matched latency from 24 ms
(+0.075 to +0.13 Dice, p < 1e-4, 187 patients) while keeping tumor-boundary errors at
the full model's level. **The BALM and Workstream 4 results use the 6-epoch
checkpoint, not the final 8-epoch one** (see
[Checkpoint provenance](#checkpoint-provenance)); they are validation results and
must not be compared with the 8-epoch test result. A validation-only repeat of the
core comparison on the 8-epoch checkpoint confirms the conclusions (BALM ahead by
+0.075 to +0.118 Dice at every matched latency from 24 ms;
[sensitivity check](docs/BALM.md#sensitivity-to-the-final-checkpoint-epoch-8)).

### Checkpoint provenance

Three checkpoints of the same full-cohort run (seed 42, same 876/187/188 split)
appear in this repository. Every reported number belongs to exactly one of them.

| Checkpoint | Validation Macro Dice | SHA-256 (full checkpoint) | Used for |
|---|---:|---|---|
| 2 completed epochs | 0.819176 | `fca82cd0…` | original WS2/WS3 integration and the earlier BALM/WS4 results (superseded) |
| 6 completed epochs (`best.pt`, epoch index 5) | 0.835182 | `a11115dd…` | all current BALM and WS4 results ([`docs/BALM.md`](docs/BALM.md), [`docs/EVALUATION.md`](docs/EVALUATION.md)) |
| 8 completed epochs (final WS1 baseline) | 0.844064 | `f229f2bb…` (`best.pt`, unavailable); `fab5c152…` (`last.pt`, same final epoch) | Workstream 1 final validation and the held-out test result; BALM validation-only sensitivity check ([`docs/BALM.md`](docs/BALM.md#sensitivity-to-the-final-checkpoint-epoch-8)) |

The 6-epoch checkpoint was the only trained checkpoint shared with the BALM/WS4
workstream when those experiments were run; the 8-epoch checkpoint was not
available to it. The main BALM and WS4 results therefore use the 6-epoch
checkpoint. Once the 8-epoch adapter/decoder export became available, the core
BALM comparison (full model, BALM budgets, lower resolution, prior and head-mask
ablations) was repeated on it as a validation-only sensitivity check; the WS4
uniform/global baselines and the fine-tuning extensions were not repeated. All three checkpoints were selected on the
187-patient validation split, so their validation scores are slightly
optimistic; only the 8-epoch checkpoint has been evaluated on the test split.

## Team — Workstreams and Status

We have four technical workstreams. Each member contributes implementation,
testing, experiments, documentation, and material for the final report and
presentation. Workstream 1 is complete; assignments for the remaining
workstreams are not recorded here.

Each role includes implementation, testing, experiments, documentation, and contributing to the final report and presentation.

| Workstream | Selection |
|---|---|
| Dataset & segmentation baseline | Completed |
| Adaptive token merging | Completed: uniform/global merging ([`docs/TOKEN_MERGING_INTEGRATION.md`](docs/TOKEN_MERGING_INTEGRATION.md)) and BALM ([`docs/BALM.md`](docs/BALM.md)) |
| Efficiency & baseline comparisons | Completed: benchmark, reduced resolution ([`docs/BENCHMARKING.md`](docs/BENCHMARKING.md)), matched-latency results in [`docs/BALM.md`](docs/BALM.md) |
| Segmentation evaluation & ablations | Completed: A1–A7 on 187 validation patients ([`docs/EVALUATION.md`](docs/EVALUATION.md), [`docs/BALM.md`](docs/BALM.md), runbook: [`docs/WORKSTREAM4_RUNBOOK.md`](docs/WORKSTREAM4_RUNBOOK.md)) |

### Role 1 — Dataset & Segmentation Baseline

**Goal:** Build a working uncompressed segmentation model.

**Status:** Completed for the BraTS 2023 GLI frozen-DINOv3 baseline. Broader
latency and memory comparisons across merging methods remain part of
Workstream 3.

Tasks:
- Obtain and prepare the selected BraTS dataset.
- Implement loading, preprocessing, normalization, and patient-level data splitting.
- Load a pretrained DINOv3 encoder.
- Implement and train a lightweight segmentation head.
- Save checkpoints and generate segmentation predictions.
- Establish baseline Dice, latency, and memory measurements.

**Main files:**
- `src/cap6411_atm/data/`
- `src/cap6411_atm/models/`
- `notebooks/01_baseline.ipynb`

**Deliverables:** Reproducible baseline, model checkpoint, prediction outputs, and initial results.

### Role 2 — Adaptive Token Merging

**Goal:** Implement the project's main efficiency method.

Tasks:
- Review ToMe and StructSAM.
- Implement a standard/uniform merging baseline.
- Develop content-adaptive token merging.
- Preserve important spatial information and reconstruct dense features.
- Support configurable merging ratios.
- Verify that merging reduces actual model computation.
- Integrate merging into the baseline encoder.

**Main files:**
- `src/cap6411_atm/merging/`
- `src/cap6411_atm/models/`
- `notebooks/02_token_merging.ipynb`

**Deliverables:** Working uniform/adaptive merging implementations, integration tests, and configurable experiments.

### Role 3 — Efficiency & Baseline Comparisons

**Goal:** Measure whether merging actually improves efficiency.

Tasks:
- Implement the reduced-input-resolution baseline.
- Build standardized GPU benchmarking tools.
- Measure inference latency and peak GPU memory.
- Compare original, reduced-resolution, uniform-merging, and adaptive-merging models.
- Find approximately latency-matched configurations.
- Generate efficiency-versus-quality plots and tables.

**Main files:**
- `src/cap6411_atm/benchmark/`
- `notebooks/03_efficiency.ipynb`

**Deliverables:** Reproducible benchmarks, comparison tables, and efficiency plots.

### Role 4 — Segmentation Evaluation & Ablations

**Goal:** Analyze segmentation quality and identify where merging helps or fails.

Tasks:
- Implement Dice and boundary-focused evaluation metrics.
- Evaluate tumor regions and small lesions using clearly defined criteria.
- Build visualization tools for MRI images, masks, predictions, and errors.
- Test multiple merging ratios and method configurations.
- Compare boundary preservation across model variants.
- Analyze failure cases and summarize experimental findings.

**Main files:**
- `src/cap6411_atm/evaluation/`
- `notebooks/04_evaluation.ipynb`

**Deliverables:** Evaluation pipeline, ablation tables, qualitative visualizations, and failure analysis.

## How We Work in Parallel

The completed Workstream 1 baseline provides the stable integration boundary;
the remaining workstreams can continue in parallel against it.

| Role | Start immediately with | Integrate later with |
|---|---|---|
| 1 | Completed BraTS preparation and baseline | Support shared model interface |
| 2 | Synthetic token tensors and a standalone ViT | Role 1's encoder |
| 3 | Dummy model and benchmarking tools | All model variants |
| 4 | Synthetic predictions and sample masks | Real model predictions |

### Shared Interfaces

We will agree on tensor formats before implementation.

Proposed interfaces:

```python
# BraTS-GLI images: [B, 4, H, W] in T1n, T1c, T2w, T2f order
# logits: [B, 3, H, W] for overlapping WT, TC, ET regions
logits = model(images)

# targets: [B, 3, H, W] multi-hot masks; use sigmoid-style outputs
results = evaluate(logits, targets)
```

The implemented contract uses four input modalities and three overlapping
segmentation outputs exactly as shown above.

All methods must use compatible preprocessing, splits, prediction formats, and evaluation settings.

**Integration checkpoints:**
- Workstream 1 exposes the completed model and feature interfaces.
- Role 2 tests encoder compatibility before implementing advanced merging.
- Roles 3 and 4 validate their tools independently with mock data.
- Everyone integrates through reviewed pull requests.

## Development Environment

**GitHub:** Shared source code and collaboration  
**Google Colab:** GPU training and experiments  
**Google Drive:** Private dataset and checkpoint storage  
**Overleaf:** Final report  
**UCF Newton:** Optional backup for longer GPU experiments

### Colab Workflow

1. Open your assigned notebook in Google Colab.
2. Enable a GPU runtime when needed.
3. Clone the GitHub repository into the Colab session.
4. Install dependencies from `requirements.txt`.
5. Mount Google Drive if your task requires datasets or checkpoints.
6. Import reusable modules from the `cap6411_atm` package in `src/`.
7. Run your experiments.
8. Save checkpoints and large outputs to Drive.
9. Commit source code, notebooks, configurations, and small result summaries to GitHub.

Example setup:

```python
from google.colab import drive
drive.mount("/content/drive")
```

The repository is public, so a fresh Colab runtime can clone it without a
GitHub credential:

```bash
git clone --branch main \
  https://github.com/FaramarzAboutalebi/CAP6411-Adaptive-Token-Merging.git
```

```python
%cd /content/CAP6411-Adaptive-Token-Merging
!pip install -r requirements.txt
!pip install -e . --no-deps
```

No GitHub token is needed for cloning or pulling the public repository. Use an
approved SSH key, credential manager, or fine-grained token only when an
authorized contributor needs to push; never print credentials, embed them in a
URL or notebook, or commit them. Public repository access does not grant access
to BraTS data, official gated DINOv3 weights, or trained artifacts. Obtain
those assets through their authorized channels and keep them in restricted
storage.

**Important:**
- Colab runtime storage is temporary.
- Do not commit datasets or checkpoints to GitHub.
- Do not put GitHub tokens or other secrets inside notebooks.
- Do not use different GPU types for direct latency comparisons.
- Record the exact GPU, software versions, and experiment settings.
- Keep substantial implementations in `src/cap6411_atm/`, not scattered across notebooks.

## Repository Structure

```text
CAP6411-Adaptive-Token-Merging/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_baseline.ipynb
│   ├── 02_token_merging.ipynb
│   ├── 03_efficiency.ipynb
│   └── 04_evaluation.ipynb
│
├── src/
│   └── cap6411_atm/
│       ├── data/
│       ├── models/
│       ├── merging/
│       ├── benchmark/
│       └── evaluation/
│
├── configs/
├── tests/
├── data/       # local-only; contents ignored
├── outputs/    # generated artifacts; contents ignored
│
└── docs/
    ├── CONTRIBUTING.md
    └── EXPERIMENTS.md
```

Only source code, configurations, small result tables/plots, and documentation belong in GitHub.

Datasets and large model checkpoints remain in private storage.

### Workstream 1 handoff

The completed BraTS/DINOv3 baseline handoff and token-merging boundary are
documented in:

- [`docs/WORKSTREAM1_HANDOFF.md`](docs/WORKSTREAM1_HANDOFF.md)
- [`docs/WORKSTREAM1_ARTIFACTS.md`](docs/WORKSTREAM1_ARTIFACTS.md)
- [`docs/TOKEN_MERGING_INTEGRATION.md`](docs/TOKEN_MERGING_INTEGRATION.md)
- [`notebooks/CAP6411_Workstream1_Setup.ipynb`](notebooks/CAP6411_Workstream1_Setup.ipynb)

The notebook preserves the original experiment, debugging, training, and
checkpoint-resume history, including saved textual outputs and aggregate plots.
It does not embed raw MRI or ground-truth image payloads, credentials, weights,
or dataset binaries. Authorized teammates must obtain BraTS, the gated DINOv3
backbone, and restricted trained artifacts through the documented access
process.

The final eight-epoch Workstream 1 baseline reached validation Macro Dice
`0.8440638052907596` (WT `0.8788256492784942`, TC `0.8833396650141636`, ET
`0.7700261015796215`). Its recorded `best.pt` SHA-256 is
`f229f2bbc7d9b953926d665bfa2b3876f869513ad445d8f573a8da2e21d42c60`; that
byte-identical file is unavailable, and the held-out evaluation uses the
recovered `last.pt` from the same final epoch (SHA-256
`fab5c152a5e9adc7d53f020e413b8255e24ed50ed4636620316e59361dff7fec`).
The checked-in storage-safe configuration starts with one epoch; the notebook
records the guarded runtime override and checkpoint resumes that raised the
total target to eight epochs. The private final checkpoint is available only to
authorized team members and is not distributed by this repository.

Downstream measurements do not use the final 8-epoch checkpoint. The current
BALM and WS4 results use the 6-epoch checkpoint (validation Macro Dice
`0.8351821342364415`); the original WS2/WS3 integration used the 2-epoch
artifact (validation Macro Dice `0.819175669195643`). See
[Checkpoint provenance](#checkpoint-provenance).

### BraTS 2023 GLI access and attribution

The MRI data come from the BraTS 2023 Adult Glioma challenge, Synapse project
`syn51156910`; the training archive is in the controlled BraTS-GLI distribution
(`syn51514105`, training file `syn51514132`). The data are not redistributed
here. Researchers must register with Synapse, open the official BraTS 2023 data
folder, request access, and accept the applicable post-challenge terms before
downloading the BraTS-GLI files:

- BraTS 2023 challenge: <https://www.synapse.org/Synapse:syn51156910/challenge/>
- Post-challenge terms and access information:
  <https://www.synapse.org/Synapse:syn51156910/wiki/627000>
- Controlled training archive: <https://www.synapse.org/Synapse:syn51514132>

The authenticated BraTS 2023 Data Terms and Conditions apply the
[Creative Commons Attribution-NonCommercial 4.0 International license](https://creativecommons.org/licenses/by-nc/4.0/)
(CC BY-NC 4.0) to the BraTS 2023 data. Use is restricted to noncommercial
purposes and requires appropriate attribution plus the required BraTS flagship
and challenge-specific citations. Every user must obtain the data independently
through Synapse and accept the access conditions. The dataset license does not
automatically license this repository's independently authored source code or
Meta's official DINOv3 pretrained weights. Synapse's general controlled-data
access and redistribution restrictions may impose additional obligations, so
access should not be treated as blanket permission to publish MRI volumes,
masks, archives, or patient-level manifests. Publications should include:

> Data used in this publication were obtained as part of the Brain Tumor
> Segmentation (BraTS) Challenge project through Synapse ID: syn51156910.

For a local editable setup, create and activate a virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m unittest discover -s tests
```

## Timeline

| Dates | Target |
|---|---|
| Nov 6–10 | Set up repository, agree on interfaces, begin parallel implementation |
| Nov 11–15 | Working baseline and first merging integration |
| Nov 16–21 | Run comparisons, benchmarks, and ablations |
| Nov 22–26 | Analyze results and draft report |
| Nov 27–29 | Final testing, report review, and submission preparation |
| **Nov 30, 11:59 PM** | **Final report and code due** |

Presentation preparation must happen earlier if our assigned presentation date is before the report deadline.

## Final Report & Presentation

**Final report:** 6–8 pages, excluding references, using the CVPR LaTeX template.

| Workstream | Primary report content |
|---|---|
| Role 1 | Dataset, baseline architecture, training setup |
| Role 2 | Related work, merging algorithm, method |
| Role 3 | Efficiency methodology, benchmarks, tradeoff analysis |
| Role 4 | Segmentation metrics, ablations, boundary/failure analysis |

Everyone also reviews the complete report and contributes to the introduction, conclusions, figures, references, and presentation.

All members must speak during the presentation.

The report must include:
- Abstract, introduction, related work, method, experiments, discussion/limitations, conclusion
- Individual contribution statement
- Generative AI disclosure
- Reproducibility instructions and code repository link

## GitHub Collaboration Rules

1. Each member works on a separate branch.
2. Do not push directly to `main`.
3. Open a pull request when your code is ready.
4. Include a short description and how the changes were tested.
5. Request a teammate's review before merging.
6. Keep notebooks lightweight and reusable code in `src/cap6411_atm/`.
7. Do not commit private datasets, large checkpoints, credentials, or generated caches.
8. Record experiment configurations and results.
9. Communicate interface changes before merging.
10. Each member is responsible for understanding and explaining their own work.

Suggested branch names:
- `feature/baseline`
- `feature/token-merging`
- `feature/efficiency`
- `feature/evaluation`

## Success Criteria

We aim to deliver:

- [x] Reproducible DINOv3 + BraTS segmentation baseline
- [x] Working uniform token merging (exact-budget 2D tiles)
- [x] Working adaptive token merging (BALM; global clustering as a baseline)
- [x] Reduced-resolution comparison
- [x] Dice and boundary evaluation ([`docs/EVALUATION.md`](docs/EVALUATION.md), [`docs/BALM.md`](docs/BALM.md))
- [x] Real latency and peak-memory measurements (RTX 4080, real MRI slices)
- [x] Matched-latency quality comparison
- [x] Ablation experiments and failure analysis
- [x] Stretch: light fine-tuning and slice-to-slice token reuse
- [ ] Final CVPR-format report
- [ ] Reproducible GitHub repository
- [ ] Presentation with contributions from all members

Cross-slice token reuse and advanced image-guided unmerging are optional extensions, not prerequisites for completing the core project.

## References

- Bolya et al., *Token Merging: Your ViT But Faster*, ICLR 2023. https://arxiv.org/abs/2210.09461
- Siméoni et al., *DINOv3*, 2025. https://arxiv.org/abs/2508.10104
- *StructSAM: Structure- and Spectrum-Preserving Token Merging for Segment Anything Models*, 2026. https://arxiv.org/abs/2603.07307
- Menze et al., *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)*, IEEE TMI, 2015.
- Baid et al., *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification*, 2021. https://arxiv.org/abs/2107.02314
- BraTS 2023 Challenge, Synapse ID `syn51156910`: https://www.synapse.org/Synapse:syn51156910/challenge/

## Team Coordination

**Next steps:**
1. Everyone chooses a workstream.
2. Confirm team membership and presentation arrangements with the instructor where needed.
3. Agree on BraTS version, model configuration, and shared interfaces.
4. Set up GitHub access and start implementation.
5. Post progress and blockers in Discord.

Our priority is a working, measurable, reproducible project—not implementing every possible extension.
