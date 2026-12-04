# BALM: boundary-aware local token merging for frozen DINOv3 segmentation

**Course goal:** develop a spatially adaptive merge/unmerge scheme for a ViT-based
dense model that allocates tokens by content, beat the strong trivial baseline of
lowering the input resolution **at equal latency**, with error analysis at object
boundaries and thin structures. Stretch: light fine-tuning to recover accuracy;
temporal token reuse.

**Result (187 validation patients, all slices, measured on one GPU):** BALM keeps the
full model's Macro Dice (0.8195 vs 0.8196) with **100 of 225 tokens at 1.44× the
speed**, and loses 0.004 at 1.63×. At every matched latency it beats lowering the
resolution by 0.05–0.09 Dice, for 170–180 of 187 patients per tumor region
(Holm-adjusted Wilcoxon p < 1e-4). Errors inside tumor-boundary tokens stay at the full
model's level (11.3% vs 11.2%); lower resolution raises them to 16–19%. The test split
is untouched.

Code: [`src/cap6411_atm/merging/boundary_aware.py`](../src/cap6411_atm/merging/boundary_aware.py) ·
tests: [`tests/test_boundary_aware_merging.py`](../tests/test_boundary_aware_merging.py) ·
scripts: `scripts/balm_*.py`, `scripts/ws4_run_merging.py`.

## Goals and evidence

| Goal | Status | Evidence (this document) |
|---|---|---|
| Spatially adaptive merge/unmerge in a ViT dense model | Done | BALM inside frozen DINOv3 ViT-B/16; tokens are reconstructed to the full 15×15 grid for the decoder ([Method](#method)) |
| Allocates tokens by content | Done | Learned tumor prior + local similarity decide *where* the fixed budget is spent ([merge maps](#visual-check), ablation: removing the prior costs 0.032 Dice) |
| Beats lower input resolution at equal measured latency | Done | [Matched latency](#matched-latency): +0.05 to +0.09 Dice at every overlapping latency, p < 1e-4 |
| Error analysis at boundaries | Done | [Boundaries](#boundaries-and-thin-structures): boundary-token error, surface Dice, HD95 |
| Error analysis at thin structures | Done | ET (thin enhancing rim) Dice/HD95, ET lesion detection by size |
| Stretch: light fine-tuning to recover accuracy | Done, with two controls | [Fine-tuning](#stretch-goals): decoder-only, 4 minutes; most of the gain also appears without merging, and lower resolution fine-tuned the same way still loses by 0.05–0.06 Dice |
| Stretch: temporal token reuse | Done (slice-to-slice) | [Plan reuse](#stretch-goals): plan computed every 4th slice, −0.001 Dice, 3% faster |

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
   held out for the check; AUC 0.987 on those 10). A candidate's
   merge score is its best local cosine similarity minus the dilated prior, so likely
   tumor tokens merge last.
3. **Head-aware merging.** BraTS is skull-stripped: tokens whose input patch is all zero
   are outside the head, and merges across the head boundary are penalized.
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

- Model: frozen DINOv3 ViT-B/16 (checkpoint `73cec8be`) + Workstream 1 epoch-2
  adapter/decoder (`ed0d84ca`); 240×240 slices; threshold 0.5.
- Data: BraTS 2023 GLI, all 187 validation patients, all 155 slices; metrics per
  patient on 3D volumes (Workstream 4 pipeline). Every result folder carries
  provenance and CSV checksums; all 44 variants pass the strict comparability check.
- Rule: the A1 clean-up rule (region nesting + components < 50 voxels removed) for
  **every** method. Raw results differ by ≤ 0.002 Dice (private report).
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
| Full model | 225 | 44.0 | 1.00× | 0.8196 | 0.869 / 0.857 / 0.733 |
| **BALM** | 144 | 34.5 | 1.27× | **0.8195** | 0.869 / 0.857 / 0.733 |
| **BALM** | 121 | 32.3 | 1.36× | **0.8195** | 0.869 / 0.857 / 0.733 |
| **BALM** | 100 | 30.5 | 1.44× | **0.8195** | 0.869 / 0.857 / 0.733 |
| **BALM** | 81 | 28.6 | 1.54× | 0.8184 | |
| **BALM** | 64 | 27.0 | 1.63× | 0.8157 | 0.864 / 0.853 / 0.730 |
| **BALM** | 49 | 25.7 | 1.71× | 0.8076 | 0.852 / 0.846 / 0.725 |
| **BALM** | 36 | 24.5 | 1.79× | 0.7801 | |
| Lower resolution 208 px | 169 | 36.6 | 1.20× | 0.7734 | |
| Lower resolution 176 px | 121 | 30.0 | 1.46× | 0.7445 | 0.829 / 0.783 / 0.622 |
| Lower resolution 160 px | 100 | 27.9 | 1.58× | 0.7339 | 0.816 / 0.772 / 0.614 |
| Lower resolution 144 px | 81 | 25.6 | 1.71× | 0.7132 | 0.796 / 0.753 / 0.590 |
| Lower resolution 128 px | 64 | 24.1 | 1.82× | 0.6912 | |
| Uniform tiles | 169 / 100 / 49 | 63.0 / 55.3 / 49.9 | <1× | 0.8123 / 0.6220 / 0.5862 | |
| Global clustering (WS2) | 121 / 64 | 85.2 / 84.3 | 0.52× | 0.8090 / 0.8012 | |

At batch 1 every method takes ~10–11 ms (the GPU is bound by per-call overhead;
BALM 10.1 ms, full model 10.9 ms). Peak memory is the same for all methods (2.0 GB at
batch 32), set by the weights and the full-resolution decoder. Workstream 2's merger runs
per-sample loops and validates its state on every call, so uniform and global merging are
slower than the full model; at equal *token count* uniform tiles still lose 0.2 Dice to
BALM (0.622 vs 0.8195 at 100 tokens).

![Dice vs latency](figures/balm/pareto_dice_vs_latency.png)
![Dice vs tokens](figures/balm/dice_vs_tokens.png)

### Matched latency

Each reduced-resolution setting paired with the BALM setting of (almost) the same
latency; per-patient paired tests (patients better / with a defined difference).

| Lower res. | ms | Dice | BALM | ms | Dice | Patients better, Dice WT / TC / ET | Surface Dice @2 mm |
|---|---|---|---|---|---|---|---|
| 128 px | 24.1 | 0.691 | 36 tok. | 24.5 | **0.780** | 145 / 169 / 176 | 175 / 174 / 178 |
| 144 px | 25.6 | 0.713 | 49 tok. | 25.7 | **0.808** | 178 / 178 / 178 | 182 / 178 / 175 |
| 160 px | 27.9 | 0.734 | 64 tok. | 27.0 | **0.816** | 180 / 176 / 179 | 181 / 176 / 169 |
| 176 px | 30.0 | 0.745 | 100 tok. | 30.5 | **0.820** | 179 / 176 / 175 | 181 / 178 / 172 |
| 192 px | 32.2 | 0.770 | 121 tok. | 32.3 | **0.820** | 172 / 176 / 170 | 177 / 174 / 166 |
| 208 px | 36.6 | 0.773 | 144 tok. | 34.5 | **0.820** | 173 / 173 / 170 | 173 / 172 / 164 |

All listed Dice and surface-Dice differences favour BALM with Holm-adjusted p < 1e-4.
Only below ~24 ms (BALM 25 tokens vs 112 px) does BALM stop winning WT Dice.

### Boundaries and thin structures

| | Full | BALM 100 | BALM 64 | BALM 49 | Lower res. 176 | Lower res. 160 | Uniform 100 |
|---|---|---|---|---|---|---|---|
| WT error in tumor-boundary tokens | 11.2% | **11.3%** | 11.5% | 12.3% | 16.1% | 17.1% | 23.4% |
| WT surface Dice @ 2 mm | 0.715 | **0.715** | 0.709 | 0.688 | 0.557 | 0.526 | 0.399 |
| ET surface Dice @ 2 mm | 0.690 | **0.695** | 0.688 | 0.693 | 0.524 | 0.491 | 0.406 |
| ET HD95, median (mm) | 6.3 | 6.1 | 6.1 | 5.9 | 7.6 | 8.1 | 14.7 |
| ET lesions 100–1k vox detected | 87% | 84% | 84% | 87% | 56% | 53% | 53% |
| ET lesions < 100 vox detected | 40% | 39% | 39% | 38% | 48% | 50% | 40% |

![Boundary and small lesions](figures/balm/boundary_and_small_lesions.png)

BALM keeps the boundary and thin-structure accuracy of the full model because the prior
steers merging away from tumor tokens; lowering the resolution coarsens every boundary.
Lower resolution detects more of the tiniest ET lesions only by over-segmenting them, and
misses a third of the 100–1k-voxel lesions.

### Ablations (49 tokens, main mode; BALM = 0.8076)

| Variant | Macro Dice | Δ |
|---|---|---|
| without learned prior | 0.7756 | **−0.032** |
| without size-weighted attention | 0.8033 | −0.004 |
| global instead of local matching | 0.8066 | −0.001 |
| without head-aware merging | 0.8119 | +0.004 (more false-positive specks, see Limitations) |
| merge/unmerge every block instead of persistent | 0.8097 | +0.002, but 3.6 ms slower |
| one level, no prior (64 tokens) | 0.5766 | vs 0.8040 three levels, no prior |

### Stretch goals

**Light fine-tuning** (`scripts/balm_finetune_decoder.py`): only the decoder, 1,500 steps,
150 training patients, BALM active at 36 tokens, Workstream 1's BCE+Dice loss, 4 minutes.
Two controls get the same recipe: the full model's decoder (no merging), and a decoder
fine-tuned for lower resolution at 160 px (`--method lowres --size 160`, evaluated as
`lowres_160_ft`), so the reduced-resolution baseline is also adapted.

| Macro Dice | ms (batch 32) | Original decoder | Fine-tuned decoder |
|---|---|---|---|
| Full model (225) | 44.0 | 0.8196 | 0.8337 (control) |
| BALM 100 | 30.5 | 0.8195 | 0.8275 |
| BALM 64 | 27.0 | 0.8157 | 0.8260 |
| BALM 49 | 25.7 | 0.8076 | 0.8205 |
| BALM 36 | 24.5 | 0.7801 | 0.7994 |
| Lower resolution 160 px (100 tokens) | 27.9 | 0.7339 | 0.7677 (control) |

**Fairness control.** Fine-tuning helps lower resolution more than BALM (+0.034 vs +0.010
at 100 tokens) but closes less than half of the gap. At equal latency, BALM 64 *without*
fine-tuning (0.8157) still beats fine-tuned lower resolution (0.7677), and with both
fine-tuned the gap is 0.058. Per patient, fine-tuned BALM 64 beats fine-tuned 160 px for
177 / 175 / 178 of 187 patients (WT / TC / ET; Wilcoxon p < 1e-28). Fine-tuned lower
resolution still has worse boundaries: WT boundary-token error 15.7% (BALM 11.3%), WT
surface Dice @2 mm 0.57 (BALM 0.71), and it detects 62% of ET lesions of 100–1k voxels
(BALM 84%). Its WT HD95 stays lower (7.3 mm vs 8.6 mm for fine-tuned BALM 64). The
control's latency was measured in a separate session (28.7 ms; plain 160 px measured
29.3 ms in that session, 27.9 ms in the main run).

Fine-tuning raises every setting, but the control shows most of the gain comes from the
Workstream 1 decoder being under-trained (2 epochs), not from adapting to merging: the gap
to the equally fine-tuned full model shrinks only at the budget it was trained for
(36 tokens: −0.040 → −0.034).

**Temporal token reuse** (`plan_reuse`): MRI slices are like video frames. The merge plan
(groups, prior, positions) is computed on every 4th slice and reused for the next three.
At 49 tokens: Dice 0.8065 vs 0.8076, latency 25.0 vs 25.7 ms (−3%); at 36 tokens 0.7772 vs
0.7801. Planning is cheap (≈2 ms per batch), so the saving is small.

### Visual check

`scripts/balm_merge_maps.py` draws, for three validation cases, the learned prior, BALM's
token groups and the errors of the full model, BALM and lower resolution. It shows MRI and
stays private (not committed).

## Limitations

- **WT HD95.** BALM adds small false-positive specks, mostly at the top/bottom of the
  brain. After clean-up, median WT HD95 is 12.1 mm at 100 tokens and 14.8 mm at 64
  (full model 10.3 mm). Lower resolution blurs such specks away (7.1 mm) but loses 0.16
  surface Dice. Per patient, BALM's WT HD95 is better than lower resolution's for about
  85–91 of 186 patients.
- **Batch size 1** gives no meaningful speed-up for any method (per-call overhead).
- **Fixed decoder cost** (~35% of time) caps the end-to-end speed-up.
- **Checkpoint.** Results use the epoch-2 Workstream 1 model. The prior must be
  retrained (~2 min) for another adapter.
- **Not retrained.** No method is fine-tuned in the main comparison. Decoder fine-tuning
  at 160 px is checked as a control ([Stretch goals](#stretch-goals)): it improves lower
  resolution by 0.034 but BALM still leads by 0.05–0.06 Dice. Fine-tuning the adapter or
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
python scripts/ws4_run_merging.py --out PRIVATE/results --cleanup     --finetuned-decoder PRIVATE/ft_lowres160.pt --variants lowres_160_ft
python scripts/balm_latency.py --out PRIVATE/latency --prior PRIVATE/balm_prior_b0.pt \
    --variants baseline lowres_160 balm_k64_persistent --batch-sizes 1 8 32
python scripts/balm_report.py PRIVATE/results/validation187 PRIVATE/latency/latency.csv \
    --rule nested_cc50 --out PRIVATE/report
```

Paths come from the `CAP6411_*` environment variables (`docs/WORKSTREAM4_RUNBOOK.md`).
About 7 minutes per variant on an RTX 4080; run at most 3 evaluation jobs at once on a
16 GB GPU.
