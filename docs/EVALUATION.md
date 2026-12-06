# Workstream 4: segmentation evaluation and ablations

`src/cap6411_atm/evaluation/` scores any model that maps `[B,4,240,240]`
images to `[B,3,240,240]` WT/TC/ET logits. Slices are reassembled into
`[3,240,240,155]` patient volumes, and every metric is computed **per
patient**, following BraTS convention. The cohort voxel-count Dice that
Workstream 1's `StreamingDice` reports is computed as well, so the baseline
number recorded in the Workstream 1 artifact can be reproduced (0.8192 for the
epoch-2 export, 0.8352 for the 6-epoch export used for the final results).

| Module | Contents |
|---|---|
| `metrics.py` | Overlap, surface-distance, boundary-band, token-patch and lesion metrics |
| `postprocess.py` | Decision rules: threshold, ET ⊆ TC ⊆ WT nesting, small-component and small-total removal |
| `evaluator.py` | `evaluate_model` (one forward pass, many rules), `save_evaluation`, `build_eval_loader`, batch-level `evaluate` |
| `statistics.py` | Summaries, bootstrap CIs, paired Wilcoxon + Holm comparisons, strata, failure cases, report tables |
| `ablation.py` | `VariantSpec`, `retention_ratio_grid`, resumable `run_ablation`, `collect_results` |
| `provenance.py` | `build_provenance`, `fingerprint_file`: checkpoint / dataset / manifest fingerprints and the `run_key` that guards resumed results |
| `visualization.py` | Case overlays and error maps, token merge maps, metric-vs-ratio/latency plots, profiles |

The end-to-end Colab workflow is `notebooks/04_evaluation.ipynb`. For a
step-by-step guide to running A1, A2 and A7 (and what A3–A6 need), see
[`WORKSTREAM4_RUNBOOK.md`](WORKSTREAM4_RUNBOOK.md).

## Metrics

All metrics are reported per patient and per region (WT, TC, ET). Spacing is 1 mm isotropic.

| Metric | Definition |
|---|---|
| Dice, sensitivity, precision | Voxel overlap; TP/FP/FN counts and volumes are stored too |
| HD95 | max(95th percentile pred→GT, 95th percentile GT→pred) of surface distances (MONAI convention) |
| ASSD | Mean of all symmetric surface distances |
| NSD@τ | Share of surface voxels within τ mm of the other surface (τ = 1, 2 mm), from Nikolov et al. Uses surface-voxel counts, not surface area |
| Boundary bands | FP/FN voxels by distance from the GT surface: [0,2), [2,4), [4,8), ≥8 mm. Error rates are given for the bounded bands |
| Token patches | Each axial slice is tiled into 16×16 patches (exactly the DINOv3 token footprints). A patch is *background* (no tumor), *boundary* (partly tumor) or *interior* (all tumor). Reports (FP+FN)/pixels for each class |
| Lesions | 26-connected GT components binned by size (<100, 100–1k, 1k–10k, ≥10k voxels): count and detected (any overlap). Also predicted components that touch no GT (false-positive components) |

Surfaces are mask voxels with a 6-connected background neighbour.

**Empty masks.** When both masks are empty: Dice 1, NSD 1, HD95 0. When exactly
one is empty: Dice 0, NSD 0, HD95 = ASSD = 373.13 mm (the volume diagonal,
following BraTS). Sensitivity is NaN for an empty GT and precision is NaN for
an empty prediction. Summaries skip NaNs and report `n_missing`.
`status` records which case applies.

**Why the boundary and patch metrics.** Token merging pools 16×16 patches.
If adaptive merging works as intended, it should change errors in *interior*
and *background* patches but leave *boundary* patches and the 0–2 mm band
nearly unchanged. Uniform merging and lower resolution are expected to
degrade exactly those. These two analyses test the project's
boundary-preservation claim directly.

## Statistics

The patient is the unit of analysis.

- **Summaries:** `summarize` gives the mean, std, median, IQR and a 95%
  percentile-bootstrap CI (10,000 resamples) for each method, region and
  metric.
- **Paired comparisons:** `paired_comparison(frame, reference)` reports, per
  patient, the mean and median difference with a bootstrap CI, counts of
  patients improved and degraded (direction-aware: lower HD95 is better), and
  Wilcoxon signed-rank p-values, Holm-adjusted across the compared methods
  within each metric × region.
- **Tables:** `format_table(..., latex=True)` writes a CVPR-ready
  `mean ± std` table.

## Ablations

All variants share the same 187 validation patients, preprocessing, threshold and `MetricConfig`.
Token budgets use `retention_ratio` = retained patch tokens / 225 (1.0 = no merging).
Results for A3–A7 on merging are in [`BALM.md`](BALM.md).

| # | Ablation | Variants | Status |
|---|---|---|---|
| A1 | Decision rule | raw, nesting, small-component removal (50 vox), ET total < 200 vox cleared | Done (baseline) |
| A2 | Threshold | 0.3 / 0.4 / 0.5 / 0.6 / 0.7 | Done (baseline) |
| A3 | Token budget | BALM, uniform tiles and reduced resolution at 169 / 144 / 121 / 100 / 81 / 64 / 49 tokens (plus 36 / 25 for BALM) | Done |
| A4 | Adaptive vs uniform at equal budget | paired comparison, boundary bands, token patches | Done |
| A5 | Matched latency | BALM vs reduced resolution vs uniform at measured latency (WS3 benchmark) | Done |
| A6 | Merge design | learned prior, locality, size-weighted attention, hierarchy, head-aware merging, merge block, unmerge vs persistent | Done |
| A7 | Tumor size and small lesions | WT size strata, ET lesion recall per size bin | Done |

A1 and A2 cost no extra GPU time: `evaluate_model` applies every rule to the same forward pass.

## Running

```python
from cap6411_atm.evaluation import (
    VariantSpec, build_eval_loader, build_provenance, run_ablation, summarize, paired_comparison,
    POSTPROCESSING_ABLATION,
)

loader = build_eval_loader(archive, manifest, "configs/brats2023_gli_inspection.json",
                           split="validation", batch_size=16)
provenance = build_provenance(
    checkpoint={"dinov3": dinov3_checkpoint, "adapter_decoder": artifact},
    dataset=archive, manifest=manifest, inspection_config="configs/brats2023_gli_inspection.json",
)
variants = [VariantSpec("baseline", rules=POSTPROCESSING_ABLATION)]
frame = run_ablation(variants, lambda spec: model, loader, "/drive/.../results/ws4",
                     provenance=provenance, device="cuda")
summary = summarize(frame)
comparison = paired_comparison(frame, reference="baseline")
```

Output per variant goes to `<output>/<variant>/per_patient.csv` (one row per
rule × patient × region) and `summary.json` (metadata, rules, global Dice,
git commit). These files contain patient IDs, so keep them in restricted
storage. Commit only aggregate tables and figures that contain no MRI.

**Cost.** A full validation pass on a T4 takes about 11 minutes of forward
passes plus about 0.5 s per patient per rule for metrics on the CPU.
`forward_seconds` is not a latency benchmark; use Workstream 3's tools for
latency.

### Command-line scripts (local GPU)

`scripts/` reproduces the baseline results without the notebook. Private inputs are
passed as flags or as `CAP6411_*` environment variables (see `scripts/_ws4_paths.py`);
nothing private is hard-coded.

| Script | Does | Output |
|---|---|---|
| `ws4_run_baseline.py --out DIR` | One forward pass over the 187 validation patients, scored under the 5 A1 rules and 4 extra A2 thresholds; checks the Workstream 1 Macro Dice | `DIR/validation187/baseline/per_patient.csv` (patient IDs, private) |
| `ws4_analyze.py RUN_DIR` | A1, A2 and A7 tables (CSV + LaTeX) and quick-look plots | `RUN_DIR/analysis/` |
| `ws4_figures.py RUN_DIR [OUT]` | The presentation figures below (seaborn, colorblind-safe, seeded) | `RUN_DIR/figures/` |
| `ws4_qualitative.py RUN_DIR` | MRI case figure (good / typical / hard) with the token grid | contains MRI: keep private |

On an RTX 4080 the full baseline run takes about 22 minutes, mostly CPU metric time.

## Baseline results (validation, n = 187)

Frozen DINOv3 ViT-B/16 + Workstream 1 adapter/decoder after 6 epochs (an intermediate
`best.pt` of the 8-epoch run, selected on validation Dice; not the final 8-epoch
baseline, whose separate held-out test result is in
[`WORKSTREAM1_HELDOUT_EVALUATION.md`](WORKSTREAM1_HELDOUT_EVALUATION.md); see
[`WORKSTREAM1_ARTIFACTS.md`](WORKSTREAM1_ARTIFACTS.md)), threshold 0.5. The pooled
Macro Dice is **0.835182**, which reproduces Workstream 1's recorded 0.835182. Because the
checkpoint was selected on this split, these numbers are slightly optimistic. (The
epoch-2 export gave 0.819172 vs 0.819176; the gap came from fp16 autocast.)

| Region | Pooled Dice | Patient Dice, mean (95% CI) | HD95, median | Surface Dice @ 2 mm, mean |
|---|---|---|---|---|
| WT | 0.879 | 0.854 (0.842–0.866) | 6.6 mm | 0.75 |
| TC | 0.865 | 0.822 (0.796–0.845) | 5.1 mm | 0.80 |
| ET | 0.762 | 0.704 (0.677–0.729) | 5.0 mm | 0.76 |

- **Where errors are.** 71% of WT errors (68% TC, 81% ET) lie within 2 mm of
  the ground-truth surface. In 16×16 token patches that straddle the WT
  boundary, the error rate is 10.8%; in background patches it is 0.02%
  (about 450× lower). Boundary patches are only 2.2% of all tokens. Merging
  background tokens should therefore cost little, while boundary tokens need
  protecting. This is the reference for A4.
- **A1, decision rules.** No rule changes Macro Dice by more than 0.0008
  (0.8352 raw, 0.8344–0.8346 with clean-up). Nesting plus removing components
  under 50 voxels (`nested_cc50`, the rule used for all merging results) lowers
  ET HD95 by 2.4 mm on average (95% CI 0.1–6.8; better for 73 patients, worse
  for 16) and cuts WT false-positive components from 3.6 to 2.3 per patient.
  Adding "clear ET under 200 voxels" lowers ET HD95 by 4.4 mm but is not used
  elsewhere.
- **A2, threshold.** Macro Dice stays within 0.8340–0.8358 for thresholds 0.3 to
  0.7. ET is over-segmented at every threshold (1.24× the true volume at 0.3,
  1.17× at 0.7; 1.21× at 0.5), so this is a model bias, not a threshold problem.
  The sweep is a validation-only sensitivity check, not a tuned setting.
- **A7, size and small lesions.** In the smallest WT-size tertile, ET Dice is
  0.66 (vs 0.74 medium, 0.72 large). Detection of ET lesions under 100 voxels
  is 33% (n = 607), vs 91% for 100–1k voxels and 100% above 1k voxels (raw rule).

![Baseline overview](figures/workstream4/01_baseline_overview.png)
![Errors by boundary distance](figures/workstream4/02_errors_by_boundary_distance.png)
![Token-patch errors](figures/workstream4/03_token_patch_errors.png)
![A1 post-processing](figures/workstream4/04_A1_postprocessing.png)
![A2 threshold](figures/workstream4/05_A2_threshold.png)
![A7 tumor size](figures/workstream4/06_A7_tumor_size.png)
![A7 lesion detection](figures/workstream4/07_A7_lesion_detection.png)
![Volume agreement](figures/workstream4/08_volume_agreement.png)

## Interface for Workstreams 2 and 3

`build_model(spec)` must return a module or callable mapping normalized
`[B,4,240,240]` images to raw `[B,3,240,240]` logits. Reduced-resolution
models must upsample their logits back to 240×240 so they are scored against
the original-resolution targets.

Merge-state visualization: `visualization.plot_merge_map(image, assignment)`
takes the per-sample, row-major `[225]` original-to-merged assignment from
`docs/TOKEN_MERGING_INTEGRATION.md`.

## Guardrails

- **Test split.** `evaluate_model` refuses the `test` split unless
  `allow_test=True` is passed, and `build_eval_loader` never builds it. The
  split must be known and consistent: it is read from the dataset (and every
  wrapper around it), optionally declared with `split=...`, and checked
  against the `split` field of every batch. A missing, unknown or conflicting
  split is an error. BALM and Workstream 4 remain validation-only. The separate
  one-time held-out evaluation of the final Workstream 1 Epoch 8 baseline is
  already complete and must not be rerun or attributed to these methods; see
  [`WORKSTREAM1_HELDOUT_EVALUATION.md`](WORKSTREAM1_HELDOUT_EVALUATION.md).
- **Complete volumes.** Each patient's slices must be contiguous (a
  non-shuffled `PatientLocalBatchSampler`) and must be exactly slices
  `0 … 154` (`expected_depth`, read from the dataset's `axial_depth`). Every
  patient the dataset lists must be evaluated. Partial volumes are refused
  unless `allow_partial_volumes=True` is passed for debugging, because
  surface and volume metrics are wrong on them.
- **Provenance and stale results.** `run_ablation` requires `provenance`
  (`build_provenance` fingerprints the checkpoint, dataset archive, split
  manifest and inspection config; the 13 GB archive is hashed from its size,
  first and last 64 MiB). The provenance, variant spec, rules, metric
  settings, split, patient list and volume depth form a `run_key` stored in
  `summary.json` together with the CSV's SHA-256. A finished variant is
  reused only if both still match; otherwise `run_ablation` raises instead of
  mixing stale numbers (pass `overwrite=True` or a new output directory).
- **No mixing experiments.** `collect_results` refuses variants that differ in
  split, patients, volume depth, metric settings, dataset, manifest or
  inspection config (`strict=False` loads legacy results without these
  checks). Checkpoints may differ per variant.
- **Paired statistics.** `paired_comparison` and `failure_cases` require every
  method to cover exactly the same patients and reject duplicate
  (method, region, patient) rows; `load_results` rejects loading a variant
  twice.
- Run the weight-free tests with
  `PYTHONPATH=src python -m unittest discover -s tests -t tests`
  (`tests/test_evaluation_safeguards.py` covers the guards above).
