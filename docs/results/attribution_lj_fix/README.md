# Proteogram similarity attribution on `lj_fix` proteograms

Run date: 2026-12-30 · branch `pr2-attribution`, commit `92a76da`

> **This replaces the 2026-11-08 run, on the same 32 pairs.** That run predated
> the fixes to Grad-CAM (issue 5) and to residue masking (issue 3). Channel
> Shapley values and cosines are unchanged. Three findings are not:
>
> - Grad-CAM maps are much less alike across pairs than reported (mean
>   correlation 0.31, was 0.70).
> - The gradient maps' insertion advantage over random roughly halved for
>   correct matches (Grad-CAM +0.08, was +0.19), and their combined gap there
>   is no longer better than random.
> - Residue Shapley no longer beats random on deletion in any group.

**Background.** A proteogram is an image of one protein domain. Pixel (i, j)
encodes the interaction between residues i and j: interaction energies,
Cα distance and hydrophobicity. Similarity search embeds each proteogram with
a ResNet18 and compares embeddings by cosine similarity, where 1.0 means
identical. Domains are labelled with SCOPe *sccs* codes,
class.fold.superfamily.family, e.g. `a.53.1.1`. The proteograms used here are
built from **coarse-grained** molecular-dynamics structures (`cg_method:
martini`, the repo's only coarse-grained option), not full-atom ones. The saved
production structures have one Cα bead per residue.

This report applies the branch's attribution tools (Grad-CAM, Grad × Input and
Shapley) to the superfamily ResNet18 on its held-out test set. It asks two
questions: which regions and channels make two proteograms look similar, and
do the attribution maps actually reflect what the model relies on?

## Key findings

| | Finding |
|---|---|
| **Channels** | Channel B (Cα distance / hydrophobicity) contributes most. Exact channel Shapley values give B about half of the explained similarity in high-similarity pairs. |
| **Grad-CAM location** | 81% of Grad-CAM mass and 54 of 57 peaks fall below the diagonal, the half holding electrostatics and hydrophobicity. Where in that half varies: maps for different pairs correlate at 0.31. |
| **Faithfulness** | The gradient maps are *sufficient* but not *necessary*. For correct matches, restoring their top regions rebuilds similarity faster than random (Grad-CAM insertion AUC 0.87 vs 0.79). Deleting them hurts less than deleting random regions (0.74 vs 0.66, lower is better). No method beats random on deletion. |
| **Which method** | Channel Shapley for "which channel", Grad-CAM for "which region is enough". Nothing here reliably shows which residues the score depends on. See [Conclusion](#conclusion). |
| **Code issues** | Found here and in review, all since fixed: channel labels, the lower-triangle rotation in residue masking, and Grad-CAM using target activations. See [Issues found](#issues-found-in-the-branch) and the note above. |

## Setup

- **Model:** `proteogram_model_resnet18_lr0.001_bs8_e53_seed0_max_image_size300_input200_resize_min_class_size20_level-superfamily_lossce_acc93.9.pt`.
  This is the only model trained on coarse-grained proteograms. Its checkpoint
  metadata says `input_size: 200, resize: True`.
- **Proteograms:** `scripts/data/proteograms_v2_lj_fix` (coarse-grained, JPG).
- **Corpus:** the model's test list, 1,596 of 1,603 domains present in `lj_fix`.
- **Preprocessing:** images are resized to 200×200, as in training, for both
  search and attribution. Attribution cosine scores match the search scores
  exactly.
- **Hardware:** one RTX 4060 Ti. The full run takes about 30 minutes.

**Retrieval check.** The model behaves normally on `lj_fix`:

| Metric | Value |
|---|---|
| Top-1 hit in same superfamily | 94.6% |
| Top-1 hit in same fold | 96.1% |
| Superfamily match in top 5 | 96.9% |

**Pair groups.** USalign covers only 24 of these domains, so pairs are labelled
with SCOPe 2.08 superfamily and fold from `dir.cla`. There are 8 pairs per
group, and each domain appears at most once per group (list in
[`data/selected_pairs.tsv`](data/selected_pairs.tsv)):

| Group | Rule | Cosine range |
|---|---|---|
| Correct matches | top-1 hit in the same superfamily, highest cosine | 0.994–0.996 |
| Confident errors | top-1 hit in a different fold, highest cosine | 0.910–0.942 |
| Missed relatives | least similar same-superfamily partner | 0.561–0.647 |
| Control | least similar different-fold partner | 0.346–0.364 |

## How to read the outputs

A v2 proteogram packs two sets of residue-pair maps into one image
(`proteogram/v2/proteogram.py`):

<img src="figures/proteogram_layout.svg" alt="Proteogram layout: upper triangle VdW attractive, VdW repulsive, C-alpha distance; lower triangle electrostatic attractive, electrostatic repulsive, hydrophobicity, rotated 180 degrees" width="320">

So **R** is attractive energy, **G** is repulsive energy and **B** is
geometry/chemistry. Each channel mixes two quantities. A lower-triangle pixel
(i, j) belongs to residues (N−1−i, N−1−j).

- **Grad-CAM** is a heatmap image. It is the gradient of the cosine similarity
  at ResNet18's last conv block (7×7), upsampled to 200×200. Bright means "this
  region raised the similarity". It is coarse: one cell covers about 28 rows.
  The 3-panel figure shows query, heatmap and overlay.
- **Grad × Input** gives per-pixel, per-channel maps: the gradient times
  (pixel − 128), so empty regions score zero. The 5-panel figure shows query,
  Grad-CAM, then one map each for R, G and B.
- **Shapley** gives numbers, not images. Exact channel Shapley removes channel
  combinations (set to neutral 128) and re-scores the pair 8 times. The three
  values add up to cos(query, target) − cos(blank, target). A residue-level
  version is used only in the faithfulness test.

### Example: a correct match

![Grad-CAM for d1safb_ vs d1saia_](figures/gradcam_example.jpg)

`d1safb_ → d1saia_`, both a.53.1.1, cosine 0.9955. The heatmap peaks below
the diagonal, with a second bright area at the left edge.

### Example: a confident error

![Grad-CAM for d1nera_ vs d1x2na1](figures/gradcam_error.jpg)

![Energy-decomposed Grad-CAM for d1nera_ vs d1x2na1](figures/decomposed_error.jpg)

`d1nera_` (a.35.1.2) → `d1x2na1` (a.4.1.1), cosine 0.94 across different folds.
Grad-CAM again sits below the diagonal. The per-channel Grad × Input maps
(panels 3–5) spread over the whole lower triangle.

## Which channels drive similarity

![Mean channel Shapley value per group](figures/channel_shapley.png)

These are exact channel Shapley values, averaged over the 8 pairs in each
group. The values add up exactly to the score gain over a blank image (largest
error 6×10⁻¹⁷).

| Group | φ R (attractive) | φ G (repulsive) | φ B (distance / hydro) | cos(query, target) | cos(blank, target) |
|---|---:|---:|---:|---:|---:|
| Correct matches | +0.063 | +0.126 | **+0.198** | 0.995 | 0.607 |
| Confident errors | +0.058 | +0.101 | **+0.162** | 0.928 | 0.607 |
| Missed relatives | −0.011 | +0.026 | +0.026 | 0.614 | 0.573 |
| Control | −0.040 | −0.017 | −0.050 | 0.358 | 0.465 |

- **High-similarity pairs:** channel B leads in both groups. Correct matches and
  confident errors have almost the same channel mix, so the mix doesn't explain
  why the model mistakes a different fold for a match.
- **Low-similarity pairs:** the explained amount is close to zero. For the
  control group a blank image (0.47) is more similar to the target than the
  real query (0.36), so every channel comes out negative.

> **Don't use the gradient-based channel summary.** The script's gradient
> "dominant channel" names G in all 32 pairs at 44–46%. Its energy/distance
> ratio is 3.67–3.75 in every group, controls included. A number that doesn't
> change between correct matches and random controls says nothing about the
> pair.

## Where Grad-CAM looks

<img src="figures/mean_map.png" alt="Mean Grad-CAM map over 57 pairs, concentrated below the dashed diagonal" width="360">

| Statistic (57 maps: 32 selected pairs + 25 worst-retrieved queries) | Value |
|---|---|
| Heatmap mass below the diagonal | 81% (range 11–100%) |
| Peaks below the diagonal | 54 / 57 |
| Mean correlation between maps of different pairs | 0.31 |

Grad-CAM favours the lower triangle, which holds electrostatic and
hydrophobicity values, in almost every pair. The position within that half
differs between pairs, so the maps do carry some pair-specific information.
Because the lower triangle is rotated 180°, read positions through the
rotation: the brightest spot in the mean map (row ≈70, column ≈42 of 200) is
residues about 65% and 79% of the way along the chain.

## Are the maps faithful?

These are deletion and insertion curves (Petsiuk et al., RISE), at residue
granularity: every pixel a residue owns in either triangle, masked to neutral
128. Each curve tracks cosine
similarity as more residues are masked or restored. **AUC** is the area under
that curve over the 0–1 x-axis (fraction of residues masked).
- **Deletion:** removing the top-ranked residues should drop similarity fast,
  so lower is better.
- **Insertion:** restoring them to a blank image should recover similarity fast,
  so higher is better.

| Group | Method | Deletion AUC ↓ | Insertion AUC ↑ | Gap | Deletion − random | Insertion − random | Gap − random |
|---|---|---:|---:|---:|---:|---:|---:|
| Correct matches | Grad-CAM | 0.744 | **0.870** | 0.126 | +0.089 ± 0.013 | +0.079 ± 0.008 | −0.011 ± 0.016 |
| | Grad × Input | 0.717 | 0.858 | 0.141 | +0.063 ± 0.011 | +0.067 ± 0.014 | +0.004 ± 0.022 |
| | Residue Shapley | 0.658 | 0.828 | **0.170** | +0.003 ± 0.005 | +0.037 ± 0.010 | +0.034 ± 0.008 |
| | Random | **0.655** | 0.791 | 0.136 | | | |
| Confident errors | Grad-CAM | 0.720 | **0.836** | 0.116 | +0.075 ± 0.013 | +0.096 ± 0.014 | +0.021 ± 0.014 |
| | Grad × Input | 0.698 | 0.820 | **0.122** | +0.053 ± 0.008 | +0.079 ± 0.015 | +0.027 ± 0.012 |
| | Residue Shapley | 0.651 | 0.768 | 0.117 | +0.006 ± 0.007 | +0.027 ± 0.008 | +0.022 ± 0.007 |
| | Random | **0.645** | 0.740 | 0.095 | | | |
| Missed relatives | Grad-CAM | 0.641 | 0.641 | 0.000 | +0.044 ± 0.010 | +0.020 ± 0.008 | −0.024 ± 0.010 |
| | Grad × Input | 0.641 | 0.627 | −0.014 | +0.044 ± 0.006 | +0.005 ± 0.007 | −0.038 ± 0.008 |
| | Residue Shapley | 0.601 | **0.642** | **0.041** | +0.004 ± 0.004 | +0.020 ± 0.003 | +0.017 ± 0.006 |
| | Random | **0.597** | 0.622 | 0.024 | | | |
| Control | Grad-CAM | 0.508 | 0.448 | −0.060 | +0.010 ± 0.013 | −0.023 ± 0.011 | −0.034 ± 0.009 |
| | Grad × Input | 0.515 | 0.450 | −0.065 | +0.018 ± 0.010 | −0.021 ± 0.007 | −0.039 ± 0.007 |
| | Residue Shapley | 0.498 | **0.489** | **−0.009** | +0.001 ± 0.005 | +0.018 ± 0.004 | +0.017 ± 0.006 |
| | Random | **0.497** | 0.471 | −0.026 | | | |

The last three columns are differences on the same pair, ± standard error over
the 8 pairs. A positive deletion difference is worse than random; a positive
insertion or gap difference is better.

![Faithfulness curves, correct matches](figures/faith_high.jpg)

*Correct matches.* Left: Grad-CAM (blue) keeps similarity high while its top
regions are removed, so it does worse than random (red) on deletion. Right:
Grad-CAM and Grad × Input restore similarity faster than random, with residue
Shapley in between.

![Faithfulness curves, missed relatives](figures/faith_low.jpg)

*Missed relatives.* There is almost nothing to explain here: the whole curve
spans about 0.1 of cosine similarity, and it rises above the full image's score
partway through.

**Reading.** For high-similarity pairs, the regions the gradient maps pick are
enough on their own to rebuild much of the similarity. The model does not
depend on them, though: once they are removed, other regions carry the same
signal. Residue Shapley (3 sampled orders per pair) has a small but consistent
gap advantage over random in all four groups, and it comes entirely from
insertion. On deletion it matches random. Present Grad-CAM as "a region
sufficient for this score", not "the residues that cause the similarity".

## Conclusion

**Overall.** The superfamily model retrieves well on `lj_fix`: 94.6% top-1
superfamily. For high-similarity pairs, about 40% of the similarity is
explained by the image content, measured against a blank image. Channel B
(distance / hydrophobicity) carries the largest share, then the repulsive
channel, then the attractive one. The gradient methods show a region that is
enough to produce the score, usually in the lower triangle. They do not show
what the score depends on, and neither does residue Shapley at 3 permutations.
Correct matches and confident cross-fold errors look alike on average in
channel mix and in Grad-CAM location (87% and 85% of mass below the diagonal),
so these tools cannot yet explain *why* the model makes those errors.

### Which method to use when

| Question you want answered | Best method here | Why | Cost per pair |
|---|---|---|---|
| Which channel (attractive / repulsive / distance-hydrophobicity) drives this similarity? | **Channel Shapley** | Exact, sums to the explained similarity, and differs between groups. The gradient channel summary was the same in every group. | 8 forward passes |
| Which region is *enough* to make the query look like the target? | **Grad-CAM** | Best insertion AUC in both high-similarity groups (0.87, 0.84 vs 0.79, 0.74 random) | 1 backward pass |
| Which region, at residue-pair resolution, for a figure? | **Grad × Input** | Per-pixel and per-channel, with insertion close to Grad-CAM (0.86 vs 0.87). Grad-CAM's 7×7 grid can't resolve residue pairs. | 1 backward pass |
| Which residues does the score *depend on*: remove them and similarity drops? | None yet | No method beats random on deletion. Residue Shapley is level with random at 3 permutations; try more before ruling it out. | 3 × (N+1) forward passes, about 600 at N=200 |
| Why does the model confuse two different folds? | None yet | Channel mix and Grad-CAM location look the same for correct matches and confident errors | — |
| Explaining a low-similarity pair | Don't | Similarity is close to or below that of a blank image, so there is little to explain. The gradient maps do worse than random on the gap. | — |

### Practical rules

1. **Check how much there is to explain first.** If cos(query, target) −
   cos(blank, target) is near zero or negative, skip attribution. That was the
   case for missed relatives (+0.04) and controls (−0.11).
2. **Use Grad-CAM to make a figure, not to make a claim.** Describe it as "a
   region sufficient for this score", not "the residues that cause the
   similarity". Deleting that region hurts less than deleting random residues.
3. **Report channel Shapley, not the gradient energy/distance ratio.** The
   ratio stayed at 3.7 whether the pair was a true match or a random control.
4. **Before trusting residue-level results, raise `--shapley_permutations`**
   until the method ranking stops changing.

### Next steps

- Rerun residue Shapley with many more permutations to see whether it separates from random on deletion.
- Use 30 or more pairs per group, ideally with TM-scores, so the group differences can be tested statistically.
- Compare confident errors against correct matches at residue level, to look for what drives cross-fold confusion.

## Issues found in the branch

1. **Preprocessing ignored the checkpoint. Fixed in this branch.**
   `gradcam._pad_to_size` always padded or cropped to 200. Resize-mode models
   like this one were trained on resized images, so proteins longer than 200
   residues were cropped. The fix adds `configure_preprocessing_from_meta` and
   `load_model_input_array` in `proteogram/v2/gradcam.py`. They are used by
   `masking.py`, `image_similarity.py` and the three scripts. Figures now show
   the image the model saw, so heatmaps line up with it. The results
   in [`../attribution/`](../attribution/) were rerun with this fix on 2026-12-30.
2. **Channel labels were wrong for half the image. Fixed.** Figures and
   stats called R "VdW", G "Electrostatic" and B "Distance", but each channel
   holds a different quantity in each triangle: R is attractive, G is repulsive, B is distance or
   hydrophobicity. "Dominant = Electrostatic (G)" really meant "the repulsive
   channel". Channels are now named Attractive (R), Repulsive (G) and
   Distance/Hydrophobicity (B) (`gradcam.CHANNEL_NAMES`), and decomposed
   figures show what each holds in each triangle.
3. **Residue masking ignored the 180° rotation. Fixed.**
   `masking.mask_residues` blanked row i and column i. In the lower triangle
   that removes residue N−1−i, not residue i. So residue Shapley and the
   residue faithfulness curves mixed two residues per "player".
   `masking.ResidueGrid` now maps each residue to the pixels it owns in both
   triangles under pad, crop or resize preprocessing, and masking, residue
   scores and residue Shapley use it.
4. **Empty summary with `--pairs_file`. Fixed.**
   `explain_energy_channels.py` printed its per-group summary only for
   `--auto` group names, so it was blank for user-supplied pairs. The
   combined CSVs here are written by `reproduce/summarize.py`.
5. **Grad-CAM used the target's activations. Fixed (found in review).**
   `GradCAM.compute` registered its forward hook before embedding the
   target, so the target pass overwrote the query's activations and maps
   were query gradients × target activations, drawn over the query.
   `compute_decomposed` (Grad × Input) was not affected.

## Caveats

- 8 pairs per group, so treat the numbers as directional.
- The model was trained before `lj_fix` was generated (9 Aug vs 26–27 Aug
  2026). Retrieval quality suggests this matters little.
- Groups come from SCOPe labels and model cosine, not TM-score.
- With resizing, one grid row is about N/200 residues, not exactly one residue.
  `ResidueGrid` maps residues through the resize, but for N > 200 several
  residues share a row, so residue-level results are only as fine as the grid.
- Residue Shapley used 3 sampled orders per pair, which is noisy.

## Files

| Path | Contents |
|---|---|
| [`data/selected_pairs.tsv`](data/selected_pairs.tsv) | The 32 pairs, cosine and SCOPe sccs |
| [`data/channel_attribution_stats.csv`](data/channel_attribution_stats.csv) | One row per pair: gradient stats and channel Shapley values |
| [`data/faithfulness_summary.csv`](data/faithfulness_summary.csv) | One row per group × method |
| [`reproduce/`](reproduce/) | `config.example.yml` (copy to `config.yml`), `make_pairs.py`, `run_explain.sh`, `summarize.py` |
| `figures/` | Figures used above |

## Reproduce

Data lives in `scripts/data/`, which is git-ignored. You need these inputs:

| Input | Path under `scripts/data/` | Source |
|---|---|---|
| Model checkpoint | `proteogram_model_resnet18_…_acc93.9.pt` | *TODO: where to obtain* |
| Model test list | `test_list_for_model__resnet18_…_acc93.9.lst` | written by `train_multiple_models_randomized_eval.py` alongside the model |
| `lj_fix` proteograms | `proteograms_v2_lj_fix/` | *TODO: generation command and settings* (`create_v2_proteograms.py`, `cg_method: martini`) |
| SCOPe 2.08 classification | `dir.cla.scope.2.08-stable.txt` | [SCOPe 2.08 parseable files](https://scop.berkeley.edu/downloads/parse/dir.cla.scope.2.08-stable.txt) |

Then, from the repo root:

```bash
REPO=$PWD
R=scripts/data/explainability_lj_fix
mkdir -p $R/corpus && cp docs/results/attribution_lj_fix/reproduce/* $R/
mv $R/config.example.yml $R/config.yml
# link the model's test-set proteograms from lj_fix
while read id; do
  f=$PWD/scripts/data/proteograms_v2_lj_fix/$id.jpg; [ -f "$f" ] && ln -sf "$f" $R/corpus/
done < scripts/data/test_list_for_model__resnet18_lr0.001_bs8_e53_seed0_max_image_size300_input200_resize_min_class_size20_level-superfamily_lossce_acc93.9.lst

cd $R
uv run --project $REPO python $REPO/scripts/v2/measure_similarity_v2.py --overwrite
uv run --project $REPO python make_pairs.py proteogram_sim_results.tsv ../dir.cla.scope.2.08-stable.txt . 8
./run_explain.sh > run_explain.log 2>&1
uv run --project $REPO python summarize.py results/   # tables, channel_shapley.png, mean_map.png
```
