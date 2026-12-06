# BALM: boundary-aware local token merging for frozen DINOv3 segmentation

**Course goal:** develop a spatially adaptive merge/unmerge scheme for a ViT-based
dense model that allocates tokens by content, beat the strong trivial baseline of
lowering the input resolution **at equal latency**, with error analysis at object
boundaries and thin structures. Stretch: light fine-tuning to recover accuracy;
temporal token reuse.

**Result (187 validation patients, all slices, measured on one GPU, Workstream 1
checkpoint after 6 epochs, not the final 8-epoch baseline):** BALM matches the full model's Macro Dice to within 0.001 (0.8347 vs 0.8346)
with **100 of 225 tokens at 1.45× the speed**, and loses 0.006 at 1.63×. At every
matched latency from 24 ms upward it beats lowering the resolution by 0.075–0.13 Dice,
for 146–186 of 187 patients per tumor region (Holm-adjusted Wilcoxon p < 1e-4). Errors
inside tumor-boundary tokens stay at the full model's level (10.8% for both); lower
resolution raises them to 18–21%. BALM was never evaluated on the test split.

> **Checkpoint note.** All results here use the intermediate 6-epoch Workstream 1
> checkpoint (validation Macro Dice 0.8352), the only trained checkpoint available
> to this workstream when the experiments ran. The final Workstream 1 baseline is
> the 8-epoch checkpoint (validation 0.8441, held-out test 0.8342). The core comparison
> was repeated on the 8-epoch checkpoint as a validation-only sensitivity check, and its
> conclusions hold ([Sensitivity to the final checkpoint](#sensitivity-to-the-final-checkpoint-epoch-8)).
> Neither campaign may be compared with the 8-epoch test result.
> See [`WORKSTREAM1_ARTIFACTS.md`](WORKSTREAM1_ARTIFACTS.md).

Code: [`src/cap6411_atm/merging/boundary_aware.py`](../src/cap6411_atm/merging/boundary_aware.py) ·
tests: [`tests/test_boundary_aware_merging.py`](../tests/test_boundary_aware_merging.py) ·
scripts: `scripts/balm_*.py`, `scripts/ws4_run_merging.py`.

## Goals and evidence

| Goal | Status | Evidence (this document) |
|---|---|---|
| Spatially adaptive merge/unmerge in a ViT dense model | Done | BALM inside frozen DINOv3 ViT-B/16; tokens are reconstructed to the full 15×15 grid for the decoder ([Method](#method)) |
| Allocates tokens by content | Done | Learned tumor prior + local similarity decide *where* the fixed budget is spent ([merge maps](#visual-check), ablation: removing the prior costs 0.043 Dice) |
| Beats lower input resolution at equal measured latency | Done | [Matched latency](#matched-latency): +0.075 to +0.13 Dice at every overlapping latency from 24 ms, p < 1e-4; holds on the final 8-epoch checkpoint (+0.075 to +0.118, [sensitivity check](#sensitivity-to-the-final-checkpoint-epoch-8)) |
| Error analysis at boundaries | Done | [Boundaries](#boundaries-and-thin-structures): boundary-token error, surface Dice, HD95 |
| Error analysis at thin structures | Done | ET (thin enhancing rim) Dice/HD95, ET lesion detection by size |
| Stretch: light fine-tuning to recover accuracy | Done, with two controls | [Fine-tuning](#stretch-goals): decoder-only, 4 minutes; most of the gain also appears without merging, and lower resolution fine-tuned the same way still loses by 0.07–0.08 Dice |
| Stretch: temporal token reuse | Done (slice-to-slice) | [Plan reuse](#stretch-goals): plan computed every 4th slice, −0.002 Dice, 1.4% faster |

## Method

BALM runs inside the frozen DINOv3 ViT-B/16 of the Workstream 1 model (adapter,
backbone and decoder unchanged). After block 0 it reduces the 225 patch tokens of each
slice to a fixed budget of `K` tokens:

1. **Hierarchical local matching.** Three rounds of bipartite matching on nested
   lattices (strides 1, 2, 4): a token may only merge into a coarser-lattice token in
   its 3×3 neighbourhood at that scale. Groups stay compact and can grow (flat
   background collapses into large groups), so the budget can go down to 4 tokens. A
   merged token's RoPE position is its members' centroid.
2. **Learned tumor prior.** A 769-parameter linear probe on the normalized block-0
   tokens predicts whether a token touches tumor (`scripts/balm_train_prior.py
   --patients 60`: the first 60 training-split patients, 50 used to fit and the last 10
   held out for the check; AUC 0.988 on those 10). A candidate's
   merge score is its best local cosine similarity minus the dilated prior, so likely
   tumor tokens merge last.
3. **Head-aware merging.** BraTS is skull-stripped: tokens whose input patch is all zero
   are outside the head, and merges across the head boundary are penalized. (The
   ablation shows this hurts with the current checkpoint; see [Ablations](#ablations-49-tokens-main-mode-balm--08161).)
4. **Size-weighted attention.** Keys of merged tokens get a `log(size)` bias (ToMe).
5. **Fixed budget per image.** Exactly `225 − K` candidates merge, so batching works;
   every step is batched tensor code.
6. **Modes.** *Main* (persistent): tokens stay merged through blocks 1–11 and are copied
   back to the 15×15 grid at the decoder taps (blocks 2, 5, 8, 11). *Merge/unmerge*
   (ToMe-SD style): each attention/MLP sub-layer runs on merged tokens and its output is
   added back to every original token.

`K = 225` reproduces the baseline bit-for-bit (unit test).

**Prior work.** ToMe (similarity merging, proportional attention), ToMe-SD
(merge/unmerge per sub-layer), ALGM (local-first merging for segmentation), CTS
(learned content-aware token sharing). BALM's addition is a task prior read from the
frozen foundation model's own early tokens (no extra network, no backbone tuning),
hierarchical local groups with a fixed budget inside a RoPE ViT, and a matched-latency,
boundary-level evaluation on 3D MRI.

## Setup

- Model: frozen DINOv3 ViT-B/16 (checkpoint `73cec8be`) + Workstream 1 adapter/decoder
  exported from an intermediate `best.pt` of the 8-epoch run (epoch index 5, i.e. 6
  completed epochs, saved before epochs 7–8 finished; not the final 8-epoch checkpoint;
  artifact SHA-256 `1b6703b4…`, source checkpoint `a11115dd…`); 240×240 slices;
  threshold 0.5. That checkpoint was selected on validation Dice, the same split
  evaluated here (see [Limitations](#limitations)).
- Data: BraTS 2023 GLI, all 187 validation patients, all 155 slices; metrics per
  patient on 3D volumes (Workstream 4 pipeline). Every result folder carries
  provenance and CSV checksums; all 45 variants pass the strict comparability check.
- Rule: the A1 clean-up rule (region nesting + components < 50 voxels removed) for
  **every** method. Raw results differ by ≤ 0.004 Dice (private report).
- Latency: Workstream 3's `benchmark` (CUDA events, 25 warm-up + 100 timed iterations,
  3 interleaved repeats, median), fp16 autocast, real MRI slices, one variant at a time,
  GPU otherwise idle. NVIDIA GeForce RTX 4080, driver 621.24, CUDA 13.0,
  PyTorch 2.11.0+cu130. Every timing row and the environment are in
  [`docs/results/balm/`](results/balm/) (`latency.csv`, `env.json`).
- Baselines, all training-free like BALM: reduced resolution (Workstream 3's
  `ReducedResolutionSegmenter`), uniform merging (content-blind 2D tiles, Workstream 2
  merger, same merge block 0), global similarity clustering (Workstream 2).

## Results

Batch of 32 slices; Macro Dice pooled over 187 patients.

| Method | Tokens | ms | Speed-up | Macro Dice | WT / TC / ET Dice |
|---|---|---|---|---|---|
| Full model | 225 | 43.8 | 1.00× | 0.8346 | 0.879 / 0.865 / 0.760 |
| **BALM** | 144 | 34.3 | 1.28× | **0.8347** | 0.879 / 0.865 / 0.760 |
| **BALM** | 121 | 32.1 | 1.36× | **0.8347** | 0.879 / 0.865 / 0.760 |
| **BALM** | 100 | 30.3 | 1.45× | **0.8347** | 0.879 / 0.865 / 0.760 |
| **BALM** | 81 | 28.5 | 1.54× | 0.8331 | 0.878 / 0.863 / 0.758 |
| **BALM** | 64 | 26.9 | 1.63× | 0.8289 | 0.874 / 0.858 / 0.754 |
| **BALM** | 49 | 25.6 | 1.71× | 0.8161 | 0.858 / 0.844 / 0.746 |
| **BALM** | 36 | 24.4 | 1.79× | 0.7704 | 0.801 / 0.797 / 0.713 |
| Lower resolution 208 px | 169 | 36.3 | 1.21× | 0.7596 | 0.835 / 0.797 / 0.647 |
| Lower resolution 192 px | 144 | 32.0 | 1.37× | 0.7514 | 0.827 / 0.790 / 0.637 |
| Lower resolution 176 px | 121 | 29.9 | 1.46× | 0.7285 | 0.808 / 0.768 / 0.610 |
| Lower resolution 160 px | 100 | 27.8 | 1.58× | 0.7106 | 0.792 / 0.751 / 0.589 |
| Lower resolution 144 px | 81 | 25.7 | 1.70× | 0.6856 | 0.773 / 0.722 / 0.562 |
| Lower resolution 128 px | 64 | 24.1 | 1.82× | 0.6565 | 0.758 / 0.688 / 0.523 |
| Uniform tiles | 169 / 100 / 49 | 62.8 / 54.7 / 50.5 | <1× | 0.8286 / 0.6207 / 0.5728 | |
| Global clustering (WS2) | 121 / 64 | 94.1 / 80.0 | 0.47× / 0.55× | 0.8306 / 0.8225 | |

At batch 1 every method takes ~10–11 ms (the GPU is bound by per-call overhead;
BALM 10.4 ms, full model 10.8 ms). At batch 8 the gain is small and not reproducible
between sessions (BALM 100: 1.04× here, 1.20× in the epoch-2 session); batch-32 timings
of the two sessions agree within 0.2 ms. Peak memory is the same for all methods (2.0 GB at
batch 32), set by the weights and the full-resolution decoder. Workstream 2's merger runs
per-sample loops and validates its state on every call, so uniform and global merging are
slower than the full model; at equal *token count* uniform tiles still lose 0.21 Dice to
BALM (0.621 vs 0.8347 at 100 tokens). Global clustering is now close in Dice
(0.823–0.833) but runs at about half the full model's speed.

![Dice vs latency](figures/balm/pareto_dice_vs_latency.png)
![Dice vs tokens](figures/balm/dice_vs_tokens.png)

### Matched latency

Each reduced-resolution setting paired with the most accurate BALM setting that is at
most 2% slower; per-patient paired tests (patients better, of 187).

| Lower res. | ms | Dice | BALM | ms | Dice | Patients better, Dice WT / TC / ET | Surface Dice @2 mm |
|---|---|---|---|---|---|---|---|
| 128 px | 24.1 | 0.657 | 36 tok. | 24.4 | **0.770** | 146 / 165 / 178 | 175 / 177 / 179 |
| 144 px | 25.7 | 0.686 | 49 tok. | 25.6 | **0.816** | 184 / 179 / 178 | 184 / 180 / 178 |
| 160 px | 27.8 | 0.711 | 64 tok. | 26.9 | **0.829** | 185 / 179 / 177 | 186 / 181 / 176 |
| 176 px | 29.9 | 0.729 | 100 tok. | 30.3 | **0.835** | 186 / 180 / 179 | 186 / 183 / 178 |
| 192 px | 32.0 | 0.751 | 121 tok. | 32.1 | **0.835** | 180 / 178 / 177 | 182 / 179 / 173 |
| 208 px | 36.3 | 0.760 | 121 tok. | 32.1 | **0.835** | 182 / 180 / 179 | 179 / 182 / 178 |

All listed Dice and surface-Dice differences favour BALM with Holm-adjusted p < 1e-4.
Only below ~24 ms (BALM 25 tokens vs 112 px) does BALM stop winning WT Dice
(91 better / 95 worse, p = 0.88); it still wins TC and ET there.

### Boundaries and thin structures

| | Full | BALM 100 | BALM 64 | BALM 49 | Lower res. 176 | Lower res. 160 | Uniform 100 |
|---|---|---|---|---|---|---|---|
| WT error in tumor-boundary tokens | 10.8% | **10.8%** | 11.1% | 12.1% | 18.3% | 19.2% | 24.7% |
| WT surface Dice @ 2 mm | 0.747 | **0.750** | 0.743 | 0.716 | 0.511 | 0.479 | 0.387 |
| ET surface Dice @ 2 mm | 0.766 | **0.766** | 0.762 | 0.755 | 0.547 | 0.521 | 0.461 |
| ET HD95, median (mm) | 5.0 | 5.0 | 5.0 | 4.9 | 7.2 | 7.6 | 12.4 |
| WT HD95, median (mm) | 6.6 | 6.6 | 6.4 | 9.2 | 7.8 | 8.1 | 20.6 |
| ET lesions 100–1k vox detected | 89% | 89% | 87% | 87% | 56% | 42% | 51% |
| ET lesions < 100 vox detected | 32% | 32% | 32% | 28% | 37% | 33% | 32% |

![Boundary and small lesions](figures/balm/boundary_and_small_lesions.png)

BALM keeps the boundary and thin-structure accuracy of the full model because the prior
steers merging away from tumor tokens; lowering the resolution coarsens every boundary
and misses about half of the 100–1k-voxel ET lesions. For the tiniest ET lesions every
method detects about a third; lower resolution detects slightly more (33–37%), likely
because coarse, blob-shaped predictions overlap tiny lesions more easily (not verified).

### Ablations (49 tokens, main mode; BALM = 0.8161)

| Variant | Macro Dice | Δ |
|---|---|---|
| without learned prior | 0.7733 | **−0.043** |
| without size-weighted attention | 0.8160 | −0.000 |
| global instead of local matching | 0.8140 | −0.002 |
| without head-aware merging | 0.8218 | **+0.006** (better for 143/187 patients on WT, p < 1e-15; also fewer false-positive components, 3.1 vs 3.2) |
| merge/unmerge every block instead of persistent | 0.8201 | +0.004, but 3.7 ms slower |
| one level, no prior (64 tokens) | 0.4861 | vs 0.8140 three levels, no prior |

The head mask was added on the epoch-2 checkpoint; with the better checkpoint it clearly
hurts and should be dropped (all other results still use it, so they are, if anything,
slightly pessimistic for BALM). Size-weighted attention no longer has a measurable effect.

### Stretch goals

**Light fine-tuning** (`scripts/balm_finetune_decoder.py`): only the decoder, 1,500 steps,
150 training patients, BALM active at 36 tokens, Workstream 1's BCE+Dice loss, 4 minutes.
Two controls get the same recipe: the full model's decoder (no merging), and a decoder
fine-tuned for lower resolution at 160 px (`--method lowres --size 160`, evaluated as
`lowres_160_ft`), so the reduced-resolution baseline is also adapted.

| Macro Dice | ms (batch 32) | Original decoder | Fine-tuned decoder |
|---|---|---|---|
| Full model (225) | 43.8 | 0.8346 | 0.8484 (control) |
| BALM 100 | 30.3 | 0.8347 | 0.8448 |
| BALM 64 | 26.9 | 0.8289 | 0.8425 |
| BALM 49 | 25.6 | 0.8161 | 0.8358 |
| BALM 36 | 24.4 | 0.7704 | 0.8070 |
| Lower resolution 160 px (100 tokens) | 27.8 | 0.7106 | 0.7603 (control) |

**Fairness control.** Fine-tuning helps lower resolution more than BALM (+0.050 vs +0.014
at 64 tokens) but closes less than half of the gap. At equal latency, BALM 64 *without*
fine-tuning (0.8289) still beats fine-tuned lower resolution (0.7603) for 177 / 169 / 177
of 187 patients (p < 1e-21), and with both fine-tuned the gap is 0.082: fine-tuned BALM 64
beats fine-tuned 160 px for 183 / 177 / 176 of 187 patients (WT / TC / ET; Wilcoxon
p < 1e-29). Fine-tuned lower resolution still has worse boundaries: WT boundary-token
error 16.4% (BALM 100: 10.8%), WT surface Dice @2 mm 0.56 (fine-tuned BALM 64: 0.73),
WT HD95 median 7.1 mm (fine-tuned BALM 64: 6.4 mm), and it detects 78% of ET lesions of
100–1k voxels (BALM 64: 87%). The control's latency was measured in a separate pass
(27.9 ms; plain 160 px 27.8 ms).

Fine-tuning raises every setting, but the full-model control (+0.014) shows most of the
gain comes from the Workstream 1 decoder not being converged after 6 epochs (the run
improved further, to 0.8441, by epoch 8), not from adapting to merging. Adaptation shows only at small budgets: the gap
to the equally fine-tuned full model shrinks at 36 tokens (−0.064 → −0.041) and 49 tokens
(−0.019 → −0.013), not at 64 or 100.

**Temporal token reuse** (`plan_reuse`): MRI slices are like video frames. The merge plan
(groups, prior, positions) is computed on every 4th slice and reused for the next three.
At 49 tokens: Dice 0.8145 vs 0.8161, latency 25.2 vs 25.6 ms (−1.4%); at 36 tokens 0.7663 vs
0.7704. Planning is cheap relative to the encoder, so the saving is small.

### Sensitivity to the final checkpoint (epoch 8)

The campaign above uses the 6-epoch checkpoint. To check that its conclusions do not
depend on that choice, the core comparison was repeated on all 187 validation patients
with the adapter/decoder exported from the final 8-epoch checkpoint
(`dinov3_vitb16_brats_epoch8_adapter_decoder.pt`, SHA-256 `7da6450d…`, from `last.pt`
`fab5c152…`). The prior was retrained for this adapter (held-out AUC 0.987; 6-epoch:
0.988); everything else is unchanged. Latency is taken from the main campaign, because the
architecture and token counts are identical and the weights do not affect compute. The
full model reproduces the recorded validation Macro Dice of the checkpoint (0.8441 raw,
0.8439 after the A1 rule). Only the validation split was used.

| Macro Dice | ms (batch 32) | 6-epoch | 8-epoch |
|---|---:|---:|---:|
| Full model (225) | 43.8 | 0.8346 | 0.8439 |
| BALM 100 | 30.3 | 0.8347 | 0.8435 |
| BALM 64 | 26.9 | 0.8289 | 0.8390 |
| BALM 49 | 25.6 | 0.8161 | 0.8280 |
| BALM 36 | 24.4 | 0.7704 | 0.7891 |
| BALM 25 | 23.5 | 0.6317 | 0.6740 |
| Lower resolution 208 / 192 / 176 px | 36.3 / 32.0 / 29.9 | 0.7596 / 0.7514 / 0.7285 | 0.7686 / 0.7605 / 0.7384 |
| Lower resolution 160 / 144 / 128 / 112 px | 27.8 / 25.7 / 24.1 / 23.8 | 0.7106 / 0.6856 / 0.6565 / 0.5923 | 0.7279 / 0.7096 / 0.6904 / 0.6431 |

| Matched pair (BALM − lower resolution) | 6-epoch | 8-epoch | 8-epoch patients better (WT / TC / ET) |
|---|---:|---:|---|
| BALM 25 vs 112 px | +0.039 | +0.031 | 83 / 136 / 156 (WT worse, p = 0.012) |
| BALM 36 vs 128 px | +0.114 | +0.099 | 129 / 166 / 175 |
| BALM 49 vs 144 px | +0.131 | +0.118 | 180 / 179 / 178 |
| BALM 64 vs 160 px | +0.118 | +0.111 | 185 / 178 / 179 |
| BALM 100 vs 176 px | +0.106 | +0.105 | 185 / 180 / 176 |
| BALM 100 vs 192 px | +0.083 | +0.083 | 186 / 177 / 178 |
| BALM 100 vs 208 px | +0.075 | +0.075 | 186 / 180 / 178 |

(In the 6-epoch campaign the 192 and 208 px settings were paired with BALM 121, which has
the same Dice as BALM 100 at that checkpoint.)

- **Main claim holds.** From 24 ms upward BALM exceeds lower resolution by 0.075–0.118
  Dice; lower resolution gains slightly more from the better checkpoint, so the margins
  shrink by at most 0.015. At the lowest budget (23.5 ms) WT Dice now favours lower
  resolution (−0.025, p = 0.012) while TC and ET still favour BALM by 0.15 and 0.20.
- **BALM 100 vs full model.** 6-epoch: +0.0001; 8-epoch: −0.0004, small but consistent
  (WT lower for 132 of 187 patients, p = 1e-8). The accurate statement for both
  checkpoints is that BALM 100 stays within 0.001 of the full model.
- **Ablations.** Removing the prior at 49 tokens costs 0.044 (6-epoch: 0.043). Removing
  the head mask gains 0.005 (6-epoch: 0.006; p < 1e-5 in every region), so the mask is
  harmful at both checkpoints.
- **Boundaries.** WT boundary-token error: full model 10.5%, BALM 100 10.6%, BALM 64
  11.0%, lower resolution 16.5–18.7%.
- **WT HD95.** Mean / median (mm): full model 12.3 / 4.9, BALM 100 12.4 / 5.0, 176 px
  12.6 / 7.5, 160 px 13.8 / 7.9. The mean-HD95 disadvantage of the 6-epoch campaign
  (17.6 vs 11.8 mm at the 100-token pairing) largely disappears: per-pair mean
  differences lie between −0.9 and +1.6 mm, and BALM has the lower WT HD95 for 138–148
  of 187 patients at every pairing from 144 px (Holm p < 0.01). The full model's own
  mean fell from 16.6 to 12.3 mm, so the outliers came mainly from the less-trained
  checkpoint, which BALM inherits rather than causes.

Aggregate numbers: [`results/balm/epoch8_sensitivity.csv`](results/balm/epoch8_sensitivity.csv).

### Visual check

`scripts/balm_merge_maps.py` draws, for three validation cases, the learned prior, BALM's
token groups and the errors of the full model, BALM and lower resolution. It shows MRI and
stays private (not committed).

## Limitations

- **WT HD95 outliers (checkpoint-dependent).** With the 6-epoch checkpoint BALM keeps the full model's isolated false-positive components
  (2.3 per patient at 100 tokens, 2.8 at 64; full model 2.3), which lower resolution
  blurs away (0.1). The median WT HD95 is at the full model's level and lower than lower
  resolution's (6.6 vs 7.8 mm at the 100-token pairing), but the mean is higher (17.6 vs
  11.8 mm) because of a minority of patients with a distant false positive. Per patient
  BALM's WT HD95 is lower for 104–120 of 187 patients at the 144–208 px pairings; the
  mean difference favours lower resolution, significant only at 144 px (p = 0.013) and
  208 px (p = 0.049). With the 8-epoch checkpoint the gap largely disappears (mean WT
  HD95 12.4 mm for BALM 100 vs 12.6 mm at 176 px; mean differences −0.9 to +1.6 mm
  across pairings).
- **Batch sizes 1 and 8** give no meaningful or reproducible speed-up for any method
  (per-call overhead).
- **Fixed decoder cost** (~35% of time) caps the end-to-end speed-up.
- **Checkpoint selection.** The Workstream 1 checkpoint was selected by validation Dice
  on the split evaluated here, and BALM's design (head mask, dropped edge term) was fixed
  on validation results of the epoch-2 checkpoint. This affects all methods equally;
  BALM never evaluated the test split. The prior must be retrained (~1 min) for another adapter.
- **Not retrained.** No method is fine-tuned in the main comparison. Decoder fine-tuning
  at 160 px is checked as a control ([Stretch goals](#stretch-goals)): it improves lower
  resolution by 0.050 but BALM still leads by 0.07–0.08 Dice. Fine-tuning the adapter or
  backbone at the lower resolution was not tried.

## Reproduce

```bash
python scripts/balm_train_prior.py --out PRIVATE/balm_prior_b0.pt --patients 60
python scripts/ws4_run_merging.py --out PRIVATE/results --cleanup --prior PRIVATE/balm_prior_b0.pt \
    --preset balm_persistent lowres uniform_b0 adaptive_ws2 --variants baseline
python scripts/balm_finetune_decoder.py --prior PRIVATE/balm_prior_b0.pt --out PRIVATE/ft_k36.pt --keep 36
python scripts/ws4_run_merging.py --out PRIVATE/results --cleanup --prior PRIVATE/balm_prior_b0.pt \
    --finetuned-decoder PRIVATE/ft_k36.pt --variants balm_k49_persistent_ft balm_k49_persistent_r4
python scripts/balm_finetune_decoder.py --method lowres --size 160 --out PRIVATE/ft_lowres160.pt
python scripts/ws4_run_merging.py --out PRIVATE/results --cleanup \
    --finetuned-decoder PRIVATE/ft_lowres160.pt --variants lowres_160_ft
python scripts/balm_latency.py --out PRIVATE/latency --prior PRIVATE/balm_prior_b0.pt \
    --variants baseline lowres_160 balm_k64_persistent --batch-sizes 1 8 32
python scripts/balm_report.py PRIVATE/results/validation187 PRIVATE/latency/latency.csv \
    --rule nested_cc50 --out PRIVATE/report
```

`--out` is the parent folder: the runner writes into `<out>/validation187/` itself.
Paths come from the `CAP6411_*` environment variables (`docs/WORKSTREAM4_RUNBOOK.md`).
About 10 minutes per variant on an RTX 4080 with 3 jobs sharing the GPU; run at most 3
evaluation jobs at once on a 16 GB GPU. The full 45-variant run, the three fine-tunes and
the latency benchmark take about 4 GPU hours.
