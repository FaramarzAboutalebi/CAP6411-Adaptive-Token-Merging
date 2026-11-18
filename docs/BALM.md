# BALM: boundary-aware local token merging for frozen DINOv3 segmentation

**Goal (course topic):** a spatially adaptive merge/unmerge scheme for a ViT
dense model that allocates tokens by content, beats the trivial baseline of
lowering the input resolution **at equal measured latency**, with error
analysis at boundaries and thin structures.

**Result:** on all 187 validation patients, BALM matches the full model's
Macro Dice (0.8195 vs 0.8196) at **1.44× the speed**, and loses only 0.004
at 1.62×. At the same measured latency, lowering the resolution loses
0.07–0.13 Dice. Errors inside tumor-boundary tokens stay at the full model's
level, while lower resolution raises them by ~45%. Validation split only; the
test split is untouched.

Code: [`src/cap6411_atm/merging/boundary_aware.py`](../src/cap6411_atm/merging/boundary_aware.py).
Tests: [`tests/test_boundary_aware_merging.py`](../tests/test_boundary_aware_merging.py) (14, weight-free).

## Method

BALM runs inside the frozen DINOv3 ViT-B/16 encoder of the Workstream 1 model
(adapter, backbone and decoder unchanged, no retraining). After block 0 it
reduces the 225 patch tokens of each slice to a fixed budget of `K` tokens:

1. **Hierarchical local matching.** Three rounds of bipartite matching on
   nested lattices (strides 1, 2, 4): a token may only merge into a coarser-lattice
   token within its 3×3 neighbourhood at that scale. Groups stay spatially compact
   and can grow (up to ~100 tokens of flat background), so the budget can drop to 4.
   Each merged token's RoPE position is the centroid of its members.
2. **Learned tumor prior (task-aware allocation).** A 769-parameter linear probe on
   the normalized block-0 tokens predicts whether a token touches tumor
   ([`scripts/balm_train_prior.py`](../scripts/balm_train_prior.py); 50 training-split
   patients, held-out AUC 0.987). A candidate's merge score is its best local cosine
   similarity minus the (dilated) prior, so likely-tumor tokens are merged last.
3. **Head-aware merging.** BraTS images are skull-stripped, so a token whose input
   patch is all zero is outside the head. Merges that cross the head boundary are
   penalized (training-free).
4. **Size-weighted attention.** Keys of merged tokens get a `log(size)` bias
   (ToMe's proportional attention).
5. **Fixed budget per image.** The top `225 − K` candidates merge, so every image in a
   batch has the same sequence length; all steps are batched tensor operations.
6. **Two modes.** `persistent` (default for results below, faster): tokens stay merged
   through the remaining blocks and are copied back to the 15×15 grid at the four
   decoder taps. `unmerge` (ToMe-SD style): each attention/MLP sub-layer runs on merged
   tokens and its output is added back to every original token's residual.

`K = 225` reproduces the baseline bit-for-bit (tested).

**Relation to prior work.** Similarity merging and proportional attention come from
ToMe (Bolya et al., 2023); per-sub-layer merge/unmerge from ToMe-SD (Bolya & Hoffman,
2023); local-first merging for segmentation from ALGM (Norouzi et al., 2024); learned
content-aware token sharing from CTS (Lu et al., 2023). BALM's contribution is a
*task prior read from the frozen foundation model's own early tokens* (no extra
network, no backbone fine-tuning), hierarchical local groups with a fixed budget inside
a RoPE ViT, and a matched-latency, boundary-level evaluation on 3D MRI.

## Setup

- Model: frozen DINOv3 ViT-B/16 (`73cec8be`) + Workstream 1 epoch-2 adapter/decoder
  (`ed0d84ca`), 240×240 slices, threshold 0.5.
- Data: BraTS 2023 GLI, 187 validation patients, all 155 slices each, metrics per patient
  on 3D volumes (Workstream 4 pipeline, `docs/EVALUATION.md`).
- Rule: results use the A1 clean-up rule (region nesting + components < 50 voxels
  removed) for **every** method; raw results are in the private report and differ by
  ≤ 0.001 Dice.
- Latency: Workstream 3's `benchmark` (CUDA events, 25 warm-up + 100 timed iterations,
  3 interleaved repeats, median), fp16 autocast, real MRI inputs, one process, one
  variant at a time. GPU: NVIDIA GeForce RTX 4080, driver 621.24, CUDA 13.0, PyTorch
  2.11.0+cu130.
- Reduced resolution: Workstream 3's `ReducedResolutionSegmenter` (antialiased resize,
  features resized back to 15×15, same decoder; no retraining, like BALM).

## Results (187 validation patients)

Pooled Macro Dice and measured latency for a batch of 32 slices:

| Method | Tokens | ms (b32) | Speed-up | Macro Dice | ET Dice | ET HD95 (median, mm) |
|---|---|---|---|---|---|---|
| Full model | 225 | 43.6 | 1.00× | 0.8196 | 0.733 | 6.3 |
| **BALM** | 121 | 32.1 | 1.36× | **0.8195** | 0.733 | 6.2 |
| **BALM** | 100 | 30.4 | 1.44× | **0.8195** | 0.733 | 6.1 |
| **BALM** | 81 | 28.5 | 1.53× | 0.8184 | 0.732 | 6.2 |
| **BALM** | 64 | 27.0 | 1.62× | 0.8157 | 0.730 | 6.1 |
| **BALM** | 49 | 25.7 | 1.70× | 0.8076 | 0.725 | 5.9 |
| **BALM** | 36 | 24.5 | 1.78× | 0.7801 | 0.710 | 5.4 |
| Lower resolution 208 px | 169 | 36.5 | 1.20× | 0.7734 | 0.663 | 6.7 |
| Lower resolution 192 px | 144 | 32.1 | 1.36× | 0.7697 | 0.659 | 7.1 |
| Lower resolution 176 px | 121 | 29.8 | 1.46× | 0.7445 | 0.622 | 7.6 |
| Lower resolution 160 px | 100 | 27.8 | 1.57× | 0.7339 | 0.614 | 8.1 |
| Lower resolution 144 px | 81 | 25.7 | 1.70× | 0.7132 | 0.590 | 8.5 |
| Lower resolution 128 px | 64 | 24.4 | 1.79× | 0.6912 | 0.560 | 9.2 |
| Uniform merging (WS2, blocks)\* | 120 | 48.4 | 0.90× | 0.7857 | 0.687 | 7.7 |
| Global similarity clustering (WS2)\* | ~113 | 78.8 | 0.55× | 0.8140 | 0.726 | 9.1 |

\* Raw rule. Workstream 2's merging is slower than the full model (CPU-side clustering and
per-sample loops), so it cannot beat lower resolution at equal latency.

![Dice vs latency](figures/balm/pareto_dice_vs_latency.png)

### Matched latency (paired per patient)

Each lower-resolution setting is paired with the best BALM setting that is no slower (2% tolerance):

| Lower res. | ms | Dice | BALM partner | ms | Dice | Patients better (WT / TC / ET Dice) |
|---|---|---|---|---|---|---|
| 128 px | 24.4 | 0.691 | 36 tokens | 24.5 | 0.780 | 145 / 169 / 176 of 187 |
| 144 px | 25.7 | 0.713 | 49 tokens | 25.7 | 0.808 | 178 / 178 / 178 |
| 160 px | 27.8 | 0.734 | 64 tokens | 27.0 | 0.816 | 180 / 176 / 179 |
| 176 px | 29.8 | 0.744 | 100 tokens | 30.4 | 0.820 | 179 / 176 / 175 |
| 192 px | 32.1 | 0.770 | 121 tokens | 32.1 | 0.820 | 172 / 176 / 170 |

All Dice and surface-Dice@2 mm differences favour BALM with Holm-adjusted Wilcoxon
p < 1e-4 in every region. (The 176 px pair is 0.6 ms slower for BALM; its 81-token
setting at 28.5 ms, Dice 0.818, is faster and still wins.)

### Boundaries and thin structures

| | Full model | BALM 100‡ | BALM 49‡ | Lower res. 176 | Lower res. 160 |
|---|---|---|---|---|---|
| WT error rate in boundary tokens | 11.2% | 11.3% | 12.0% | 16.1% | 17.1% |
| WT surface Dice @ 2 mm (mean) | 0.71 | 0.71 | 0.69 | 0.56 | 0.53 |
| ET lesions 100–1k voxels detected | 87% | 84% | 87% | 56% | 53% |
| ET lesions < 100 voxels detected | 40% | 39% | 38% | 48% | 50% |

‡ Unmerge mode (persistent mode gives the same Dice within 0.002).

![Boundary and small lesions](figures/balm/boundary_and_small_lesions.png)

BALM keeps the boundary error of the full model because the prior steers merging away
from tumor tokens; lower resolution coarsens every boundary. Lower resolution detects
slightly more of the tiniest ET lesions, but at the cost of over-segmenting them and
missing a third of the 100–1k-voxel lesions.

### Ablations (49 tokens, Macro Dice, raw rule)

| Variant | Dice | Note |
|---|---|---|
| BALM (unmerge mode, head-aware, prior) | 0.8094 | |
| without head-aware merging | 0.8118 | more false-positive blobs (WT: 16.4 vs 12.3 per patient, raw) |
| persistent mode | 0.8074 | 12% faster (25.7 vs 29.3 ms) |
| without learned prior† | 0.8019 | largest single effect |
| without size-weighted attention† | 0.8071 | |
| global instead of local matching† | 0.8084 | |
| one level instead of three (64 tokens, no prior)† | 0.7049 | vs 0.8133 with three levels |

† From the first full run (without head-aware merging; its reference is 0.8118).

## Limitations

- **WT HD95.** BALM adds small false-positive specks (13–46 voxels, partly at the
  bottom/top of the brain). With clean-up, BALM's median WT HD95 at 64 tokens is 13.4 mm
  (full model 10.3 mm). Lower resolution blurs such specks away (7.1 mm) but loses
  0.15 surface Dice. Per patient, the WT HD95 comparison with lower resolution is split
  roughly evenly; outliers make the mean worse for BALM.
- **Batch size 1.** At batch 1 the GPU is limited by per-call overhead (~10–11 ms for
  every variant), so no method is faster; gains appear at batch ≥ 8–32.
- **Fixed decoder cost.** The 240×240 decoder is a constant ~35% of the time, capping
  the end-to-end speed-up.
- **Checkpoint.** Results use the epoch-2 Workstream 1 model; the prior must be
  retrained (≈2 min) for a different adapter.
- **Not retrained.** Neither BALM nor lower resolution is fine-tuned; lower resolution
  could improve with fine-tuning at its resolution.

## Reproduce

```bash
python scripts/balm_train_prior.py --out PRIVATE/balm_prior_b0.pt --patients 60
python scripts/ws4_run_merging.py --out PRIVATE/results --cleanup --prior PRIVATE/balm_prior_b0.pt \
    --preset balm --variants baseline lowres_208 lowres_192 lowres_176 lowres_160 lowres_144 lowres_128
python scripts/balm_latency.py --out PRIVATE/latency --prior PRIVATE/balm_prior_b0.pt \
    --preset balm --variants baseline lowres_176 --batch-sizes 1 8 32
python scripts/balm_report.py PRIVATE/results/validation187 PRIVATE/latency/latency.csv \
    --rule nested_cc50 --out PRIVATE/report
python scripts/balm_merge_maps.py PRIVATE/results/validation187 --prior PRIVATE/balm_prior_b0.pt --out PRIVATE/fig
```

Paths come from the `CAP6411_*` environment variables (see `docs/WORKSTREAM4_RUNBOOK.md`).
`balm_merge_maps.py` shows MRI and must stay private.
