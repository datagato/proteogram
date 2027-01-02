# Explaining Proteogram Similarity

*Applies to `scripts/v2/explain_batch.sh`, `select_explain_pairs.py`, `explain_similarity_maps.py` and `proteogram.v2.similarity_maps` / `proteogram.v2.usalign`.*

For a query and a hit, this pipeline shows **which regions of the two proteograms, and so which residues, made the model call them similar**. It then checks those regions against a structural alignment from USalign.

**Model and data in this document.** The numbers and figures come from the reported model of the paper, `resize500-scratch-asinh` seed 1:
- ResNet18 checkpoint `proteogram_model_..._seed1_..._energy-asinh_acc74.3.pt`, with eval `eval_20261216-093133_superfamily_k10`. Seed 1 is the seed with the highest fold-level remote capped P@10 on novel-superfamily queries.
- Batch run `explain_resize500-scratch-asinh_seed1_20261219-145958` (458 pairs).
- Case-study run `explain_resize500-scratch-asinh_seed1_cases_20261219-163431` (20 pairs), which made the example figures.

Numbers labelled *diff-mean* or *run 3* come from earlier models and were not recomputed. Where a conclusion changed between models it is called out, because several per-stratum results are model-specific.

## How it works

Search embeds a proteogram as the average of ResNet18's last feature map (a 16 x 16 grid of cells for a 500 x 500 input). Because the embedding is an average, the cosine similarity splits **exactly** over pairs of cells:

    cos(q, t) = sum_a sum_b F_q(a) . F_t(b) / (256^2 |q| |t|)

where:

- **F_q(a)** is the 512-number feature vector that ResNet18's last convolutional block (`layer4`) outputs at cell *a* of the query's 16 x 16 grid: one value per feature channel, all >= 0 (they follow a ReLU). The network downsamples by 32, so cell *a* is centred on one block of about 31 x 31 pixels of the 500 x 500 input, and so on one block of residue pairs.
- **F_t(b)** is the same for cell *b* of the target.
- **q** and **t** are the search embeddings: the averages of F_q(a) over the query's 256 cells and of F_t(b) over the target's, i.e. q = (1/256) sum_a F_q(a). |q| and |t| are their lengths.
- **F_q(a) . F_t(b)** is the dot product of the two 512-number vectors: how strongly query cell *a* and target cell *b* respond to the same features.

Each term F_q(a) . F_t(b) / (256^2 |q| |t|) is the contribution of the pair (query cell *a*, target cell *b*). There are 256 x 256 such terms. The query-cell x target-cell matrix they form sums to the search score, with no gradients and no approximation; the largest error in the batch was 2e-16. From it come:

- a **query map** and a **target map** (row and column sums of the matrix, each summing to the cosine);
- **links**: the top cell pairs, read as "this query region matched that target region";
- **centered maps** (optional): the same, minus what every protein shares with the corpus mean embedding;
- **contrastive and correspondence maps**, described next, which ask why this target rather than another.

### Which map answers "why does it match *this* target?"

The exact query and target maps answer "where does the model look in this protein?", not "why does it match this target?". Most of the cosine is shared by any target. Top hits score about 0.9, and even a completely blank proteogram still scores about 0.21 against the target (median over the batch; it was about 0.58 under the earlier per-image energy scaling, so the asinh images leave less of the score in a blank input). The cell features also share one dominant direction, so a cell's dot product with *any* embedding mostly measures how active that cell is. In the 458-pair batch:

- a query's exact residue map computed against its target and against its decoy (a protein from a fold other than both the query's and the target's) correlated 0.995 (median; 0.950 for the centered map);
- its AUROC for the aligned core (0.657) was below that of simply counting each residue's contacts (0.702).

The pair-specific information is in *which* cells pair up, which summing a row of the matrix throws away. So the pipeline adds maps that ask a contrastive or correspondence question:

| Map (`summary.tsv` / `residues_*.tsv` name) | What it shows | Sums to |
|---|---|---|
| `exact` (`score`) | The exact split above: where the model looks | cos(q, t) |
| `centered` | Exact split of q · (t − corpus mean) | the centered score |
| `contrast_decoy` | Why the target beats the **decoy**, the query's best-scoring protein from a fold other than both the query's and the target's: F_q(a) · (t̂ − r̂) / (256 \|q\|) | cos(q, t) − cos(q, decoy) |
| `contrast_bg` | Why the target beats an average corpus protein: F_q(a) · (t̂ − b̄) / (256 \|q\|), b̄ = mean of unit-length corpus embeddings | cos(q, t) − mean cos(q, corpus) |
| `correspondence` | How strongly a cell has **one specific partner** on the other side: its largest positive entry in the residual matrix | nothing (not a split of the score) |

t̂ is t scaled to unit length. The target side uses the same formulas with the roles swapped, against the target's own decoy. The contrastive maps are signed: a negative cell favours the decoy (or the average protein) over the target.

**Residual matrix and links.** The residual is the cell × cell matrix minus its rank-1 part, the outer product of the query and target maps divided by the cosine. The rank-1 part is what the matrix would be if every query cell matched every target cell in proportion to how active both are ("core × core"), which any target would share. Each row and column of the residual sums to zero. Links are its top entries (`--link_rank residual`, the default).

In the batch, residual links agreed with the alignment 52% of the time. The comparisons:
- links ranked by raw contribution: 47%;
- linking each cell to the same grid cell of the target: 44%;
- a random target cell: 14%.

The margin over the same-cell baseline is significant overall (+0.08, p = 3e-10). By stratum it is significant only in the two remote strata, superfamily_remote (+0.14, p = 2e-7) and fold_remote (+0.09, p = 3e-4). It does not reach significance in family_top1 (+0.07, p = 0.07) or novel_superfamily (+0.04, p = 0.2), where similar-length proteins line up by position anyway, nor in fold_remote_miss, the wrong-fold control (+0.04, p = 0.08). Under the diff-mean model novel_superfamily was also significant, so treat this split as model-specific.

**Centering both sides.** Another way to remove the shared direction is to subtract the corpus mean embedding μ from every cell's features on both sides and split the centered cosine cos(q − μ, t − μ) (`sm.decompose_centered`). Two things limit it:

- *It explains a different score.* In run 3, over the 1,707-protein corpus, the centered cosine kept the same top hit for 80% of queries (top-10 overlap 0.82). It was not worse for retrieval: with the eval's metric definitions, rP@1 fold rose from 0.565 to 0.611 and rP@1 superfamily was unchanged (run 3, seed 0 only; `scripts/tmp/centered_similarity.py` compares the variants).

  But it often ranks the explained target differently from the search. In this batch it ranks the target exactly as the search does for 60% of pairs:

  | Stratum | Same rank as search |
  |---|---|
  | family_top1 | 90% |
  | novel_superfamily | 86% |
  | superfamily_remote | 68% |
  | fold_remote_miss | 40% |
  | fold_remote | 34% |

  `pairs.tsv` records `centered_cosine` and `centered_rank` (compare with `search_rank`), and `ranked_check.txt` gives the corpus-wide agreement.
- *Its per-cell maps add nothing.* (F_q(a) − μ)·(t − μ) = F_q(a)·(t − μ) − μ·(t − μ), and the second term is the same for every cell. So the query map is the `centered` map shifted by a constant; their residue scores correlate 1.000. It is therefore not offered as a separate residue map.

What centering both sides does change is the cell × cell matrix, since each entry loses its row and column effects along μ. Its top entries are offered as links (`--link_rank centered`), and the run records them:
- `summary.tsv` gets `link_agree_centered` / `link_base_centered`, and `centered_cos_total` is the pair's centered cosine.
- `links.tsv` gets a `centered` column.
- `report.txt` compares centered links with residual links per stratum, also on the pairs where the centered cosine keeps the target's rank.

In the batch, centered links agreed with the alignment less than residual links overall (0.479 vs 0.522, paired p = 3e-15) and in every stratum except the wrong-fold control, where they tie (fold_remote 0.42 vs 0.48; fold_remote_miss 0.29 vs 0.29). They were also worse on the pairs where the centered cosine keeps the target's search rank (0.53 vs 0.57), so the gap is not only from pairs where centering changes the ranking. Keep residual links as the default.

`figure.png` and the PyMOL B-factors show `--display_map`. The default is `contrast_decoy`, the map with the strongest target-vs-decoy signal (see [Is a map pair-specific?](#is-a-map-pair-specific)); set it with `DISPLAY_MAP=` in `explain_batch.sh`.
- **Signed maps** (`centered`, `contrast_bg`, `contrast_decoy`) are drawn on a scale centred on 0. Orange regions raise the score or margin, and blue regions lower it. For `contrast_decoy`, blue regions look more like the decoy than the target.
- **`exact` and `correspondence`** are drawn min to max in orange.
- **A pair given with `--pair`** has no decoy, so it falls back to `exact`. Use a pairs file from `select_explain_pairs.py` to get the decoys.

Every map is written to `residues_*.tsv` and tested the same way.

![Cell maps for d2a73a1 -> d2d7na1](imgs/explain_cell_maps.png)

*Every map type for one pair on the 16 x 16 grid: d2a73a1 → d2d7na1 (b.1.29 macroglobulin → b.1.18 E set, two superfamilies of the immunoglobulin-like β-sandwich fold; cosine 0.945). This pair is also the [example figure](#example-figurepng) below. Regenerate it for any pair with `scripts/tmp/plot_explain_cell_maps.py <pairs/q__t dir> <out.png>`.*
- *Top row:* the exact query and target maps and the cell x cell matrix, as shares of the cosine, and the residual matrix (the cell x cell matrix minus its core x core part; rows and columns sum to 0). The 256 x 256 matrices number cells row by row, so neighbouring grid rows are 16 entries apart, which gives the dotted look.
- *Bottom row:* the query's centered, contrast_decoy and correspondence maps, then the query's channel totals.
- *What it shows:* the exact map has two blocks, one large in the lower triangle (electrostatics + hydrophobicity mean) and a smaller one in the upper. contrast_decoy, against d1co1a_ (the query's best-scoring protein from another fold, cosine 0.871), keeps the lower-triangle block but shifts weight towards the near-diagonal band, and turns the bottom-left corner blue: those cells look more like the decoy than like the target. The channel totals show the split the [channel breakdown](#channel-breakdown---channels) quantifies, with the two hydrophobicity channels well ahead of the four energies.

The maps are upsampled to the native L x L proteogram and summed per residue. The proteogram's lower triangle is stored rotated 180 degrees: lower pixel (p, q) is residue pair (L-1-p, L-1-q), and the code handles this. The halves hold different channels:

| Half | Channels |
|---|---|
| Upper | VdW attractive (R), VdW repulsive (G), hydrophobicity difference (B) |
| Lower | Electrostatic attractive (R), electrostatic repulsive (G), hydrophobicity mean (B) |

**Proteogram layout.** The two blue channels differ from the original layout:
- **Upper blue:** the hydrophobicity difference |h_i − h_j| replaces the C-alpha distance.
- **Lower blue:** the hydrophobicity mean (h_i + h_j)/2 replaces the original ||h_i| − |h_j||.
- Both use a fixed scale, are drawn only for residue pairs within 10 A, and have a floor of 0.25.

The layout was adopted because it improved the superfamily metrics in all three seeds, including on superfamilies unseen in training. For those, remote superfamily capped P@10 rose from 0.479 to 0.513. Fold-level gains were mixed.

**Energy scaling (asinh).** The four energy channels of the reported model use one corpus-wide compressed scale, `255 * asinh(min(m, clip) / scale) / asinh(clip / scale)` on the energy magnitude m, with clip and scale fitted per channel on the training proteins (`scripts/v2/rescale_energy_channels.py`). It replaces the earlier per-image 99th-percentile clip, so the same interaction energy gives the same pixel value in every proteogram and weak contacts are no longer pressed into the dark end of the range. The visible effect in the explanations is that the energy channels take a larger share of the similarity, about 15% against about 9% under per-image scaling, without a matching gain in retrieval (see the channel ablation in the paper).

The internal channel names (`--drop_channels`, `ch_*` columns, checkpoint meta) still use the old layout's names, `distance` and `hydrophobicity`. The figures label them "Hydrophobicity diff." and "Hydrophobicity mean".

**Resolution.** One cell covers about L/16 residues per axis (about 10 for a 150-residue domain, 25 for 400). The maps locate segments, not single residues. A cell is centred on its block but sees beyond it, which is why the faithfulness test below exists.

## Running it

Requirements: the trained ResNet18 checkpoint and its `evaluate_methods_v2.py` run, the proteogram images, USalign, and optionally PyMOL. PyMOL is run as a program (`pymol -cq`), so it is not a Python dependency.

Use the images the model was trained on. The explainer reads them from the eval run's config, so `EVAL_DIR` must be an eval of the same model, on the same layout.

**USalign.** `explain_batch.sh` uses `USalign` on `PATH`, else `~/Documents/bin/USalign/USalign`; set `USALIGN=/path/to/USalign` for anything else. If it is not found, the run **stops before doing anything**. Set `USALIGN=none` to run deliberately without the structural checks. Called directly, `explain_similarity_maps.py` behaves the same way: `--usalign PATH`, or `--no_usalign`.

Use the machine that has the SCOPe `.ent` structures. Without them the script falls back to the CG production structures, and about 14% of those do not match their proteogram's residue count. Those structures are skipped, not guessed.

From `scripts/v2`:

```bash
bash explain_batch.sh                       # reported model, seed 1, all strata
USALIGN=$HOME/Documents/bin/USalign/USalign bash explain_batch.sh
MAX_PAIRS=6 bash explain_batch.sh           # smoke test
DISPLAY_MAP=correspondence bash explain_batch.sh   # show a different map on the figures
FAITHFULNESS=0 bash explain_batch.sh        # ~3x faster, no deletion/insertion test
CHANNELS=0 bash explain_batch.sh            # skip the per-channel split
CONFIG=resize500-scratch-asinh SEED=3 bash explain_batch.sh   # a different seed of the same model
```

`explain_batch.sh` runs two steps:

1. **`select_explain_pairs.py`** re-embeds the eval corpus with the model and rebuilds each query's full ranked list.
   - It checks the top 10 against the eval run (`ranked_check.txt`; expect about 99% overlap) and samples pairs by stratum.
   - For every pair it records each side's decoy (`query_decoy`, `target_decoy`): the highest-ranked corpus protein from a fold other than both of the pair's folds. Excluding the partner's fold as well as the side's own is what keeps the test comparable between strata: for a pair that shares a fold the rule is the same as "another fold, not the partner", but for a wrong-fold hit the older rule returned the runner-up from the target's own fold, so the test compared two proteins of the same kind. It also records the pair's centered cosine and the target's rank under it (`centered_cosine`, `centered_rank`).
   - It saves `corpus_unit_mean_embedding.pt` for `contrast_bg`.
   - It writes `candidates.tsv`: every query's first hit outside its superfamily, with the same columns, for [picking case studies](#picking-case-studies).
   - It is skipped if `pairs_<TAG>/candidates.tsv` exists; set `FORCE_SELECT=1` to redo it.
   - The same seed gives the same pairs on the same machine. A CPU and a GPU can rank a few near-tied hits differently: rerun locally, 442 of run 3's 450 pairs were reproduced.
2. **`explain_similarity_maps.py`** explains every pair.

**Strata.** A *stratum* is a group of pairs chosen by the same rule, such as "the query's first hit outside its own superfamily, when that hit is in the same fold". The pipeline samples pairs separately within each stratum (up to `N` each, default 100) instead of sampling from all pairs together. Two reasons: the groups behave differently (a same-family hit is close to a duplicate, while a remote fold hit is not), and a pooled sample would be dominated by the most common kind of pair. Results are therefore reported per stratum, and the `stratum` column in `summary.tsv` says which group each pair came from. The strata match the remote-homology metrics of `evaluate_methods_v2.py`:

| Stratum | Pair | Purpose |
|---|---|---|
| `family_top1` | top-1 hit, same family | reference: near-duplicate matches |
| `superfamily_remote` | first hit outside the query's family, same superfamily | remote homology |
| `fold_remote` | first hit outside the query's superfamily, same fold | Proteogram's strength. Every case all three aligners miss comes first (`aligners_miss_fold`) |
| `fold_remote_miss` | first hit outside the superfamily, different fold | control: confident errors |
| `novel_superfamily` | top-1 hit of a query whose superfamily was not in training | generalisation |

In this batch the strata hold 50, 100, 108, 100 and 100 pairs (in table order). All 108 fold_remote pairs are aligner-miss cases, so that stratum needed no random filler. Eight query–target pairs fall in two strata, so they count twice in the overall numbers and share one `pairs/` folder (458 rows, 450 distinct pairs).

For a few hand-picked pairs, call the explainer directly:

```bash
python explain_similarity_maps.py --model_file MODEL.pt --pair d2a73a1 d2d7na1 --faithfulness
```

`--pair` gives no decoys, so `contrast_decoy` and the target-vs-decoy test are skipped, and the figure falls back to the exact map. Two other maps need corpus files: the centered maps and links need `--center_file`, and `contrast_bg` needs `--contrast_file`. For the full set, pass a pairs file with `query_decoy` / `target_decoy` columns (from `select_explain_pairs.py`, or written by hand) together with the corpus files:

```bash
python explain_similarity_maps.py --model_file MODEL.pt --pairs_file my_pairs.tsv \
    --center_file pairs_<TAG>/corpus_mean_embedding.pt --contrast_file pairs_<TAG>/corpus_unit_mean_embedding.pt \
    --channels --faithfulness
```

## Outputs

Each batch writes `evaluation/explain_runs/pairs_<TAG>/` and `evaluation/explain_runs/explain_<TAG>_<time>/`. The second holds:

| File | Contents |
|---|---|
| `summary.tsv` | One row per pair: cosine, alignment, every check below, stratum |
| `report.txt` | Console log, with means by stratum, SCOPe relation, TM-score bin and aligner outcome, then the map tests |
| `map_tests.tsv` | The map-test table ([below](#is-a-map-pair-specific)), overall and per stratum |
| `run_info.json` | Command, arguments, git commit, model meta and the image and structure folders used |
| `pairs/<q>__<t>/figure.png` | Both proteograms with the `--display_map` map and numbered links, plus per-residue profiles (ticks = residues USalign aligns within 5 A) |
| `pairs/<q>__<t>/links.tsv` | Top links (`ranked_by`): residue segments on each side, contribution and share of the score, residual, lift, centered-matrix value, and each link's channel mix |
| `pairs/<q>__<t>/residues_*.tsv` | Per-residue exact score (`score`, upper / lower half), `score_<map>` for every other map, alignment partner |
| `pairs/<q>__<t>/query.pdb`, `target.pdb` | `--display_map` scores in the B-factor column (0 to 100 per protein; signed maps -100 to 100, scaled by the largest absolute value so 0 stays 0); the query is superposed onto the target |
| `pairs/<q>__<t>/decoy.pdb`, `decoy_alignment/` | The query's decoy and its USalign alignment to the query (for the target-vs-decoy test) |
| `pairs/<q>__<t>/view_scores.pml`, `view_links.pml` | Open in PyMOL (`pymol view_scores.pml`); `pymol_scores.png` and `pymol_links.png` are saved when PyMOL is found |
| `pairs/<q>__<t>/channels.png` | With `--channels`: the six channel maps per protein, channel totals, and each link's channel mix ([below](#channel-breakdown---channels)) |
| `pairs/<q>__<t>/maps.npz` | Raw cell matrix and cell maps of every type (and per-channel cell maps with `--channels`) |

Link labels read `lower 39-51x77-90`: the lower-triangle pixels for residue segments 39-51 against 77-90. These carry the electrostatic channels and the hydrophobicity mean for those segment pairs. Upper-triangle links (`upper ...`) carry VdW and the hydrophobicity difference. Residue numbers follow proteogram order (1..L). `residues_*.tsv` gives the original PDB numbering in `resid`.

### Example: `figure.png`

![Pair figure for d2a73a1 -> d2d7na1](imgs/explain_pair_figure.png)

*d2a73a1 (b.1.29.2, a novel_superfamily query) → d2d7na1 (b.1.18.10): another superfamily of the same fold (immunoglobulin-like β-sandwich), search rank 1, cosine 0.945. TM-score 0.52 / 0.59, RMSD 2.9 A (lengths 96 / 80). All three aligners put a different fold first for this query. The query's decoy is d1co1a_ (cosine 0.871), and the target's is also d1co1a_ (cosine 0.812). This is the contrast_decoy map with residual links, using the crystal structures for the alignment ticks.*

- **Top row.** Each proteogram is shown in gray with its map on top. The images are sparse: pairs farther apart than 10 A have no hydrophobicity values, so most of each triangle is dark.
  - A signed map such as contrast_decoy uses one scale for both proteins, centred on 0, in the map's own units (per pixel). Orange raises the margin over the decoy, blue lowers it, and clear is 0. (`exact` and `correspondence` are scaled min to max in orange.)
  - The dashed line is the diagonal, with the upper half above it and the lower half below.
  - Numbered boxes are the top links: the same number and colour on both sides, joined by a line, is one query region matched to one target region.
- **Profiles.** Per-residue scores for the query and target (signed maps: divided by the largest absolute score, filled orange above 0 and blue below; other maps: min to max). Shaded bands are the residues each link covers; ticks along the bottom mark residues USalign aligns within 5 A.
- **Legend.** Each link with its residue segments, its share of the score and its lift (how much more the two cells match than their overall strength predicts).

How to read it:
- **The margin over the decoy is moderate.** contrast_decoy splits cos(query, target) − cos(query, decoy) = 0.945 − 0.871 = +0.074, so most residues are orange: 8% of query residues and 4% of the target's favour the decoy.
- **All four links are in the lower triangle and join matching segments.** They pair query 31-42 x 61-84 with target 21-30 x 46-60, in the same order: link 1 joins query 37-42 x 73-78 to target 21-25 x 51-55, and link 4 joins query 31-36 x 61-66 to target 21-25 x 46-50. The link bands sit on the alignment ticks, and in 3D they cover the same β-strands (see [PyMOL renders](#example-pymol-renders)).
- **The links beat the same-cell baseline by a wide margin:** they agree with the alignment 0.34, against 0.13 for a random target cell and 0.03 for the same grid cell. The chains differ in length (96 vs 80), so matching regions sit at different grid positions and position alone finds almost nothing. The residual links find them.
- **The decoy test passes** (0.73), though it does not beat contact count scored the same way (0.74). This is the usual picture: the contrastive map carries target-specific information, but on this pair burial alone orders the residues about as well.
- **A harder test than it looks.** The decoy d1co1a_ superposes on the query slightly *better* than the hit does (TM-score 0.61 against 0.52 / 0.59), so the map is separating two genuinely similar candidates rather than an easy one.

### Example: a wrong-fold hit, where the decoy wins regions

![Pair figure for d1x58a1 -> d1lqca_](imgs/explain_pair_figure_wrong_fold.png)

*d1x58a1 (a.4.1.1, homeodomain-like, fold a.4 DNA/RNA-binding 3-helical bundle) → d1lqca_ (a.35.1.5, λ repressor-like DNA-binding domain, fold a.35): a fold_remote_miss pair, i.e. a confident hit in the wrong fold. Search rank 3, cosine 0.889, TM-score 0.33 / 0.31, RMSD 2.5 A (lengths 49 / 56). All three aligners find the right fold for this query. The query's decoy is d1uxda1 (cosine 0.861), and the target's is d2jwta2 (cosine 0.881).*

![Per-residue scores on the structures, wrong-fold pair](imgs/explain_pymol_scores_wrong_fold.png)

*`pymol_scores.png` for the same pair: query (left, superposed) and target (right), on the signed scale.*

How to read it:

- **The contrastive map flags the error, on the target side.**
  - The query map splits cos(query, target) − cos(query, decoy) = 0.889 − 0.861 = +0.028. At the residue level it is almost all orange (2% of residues blue), but the proteogram shows a large blue block in the lower triangle: those residue *pairs* look more like the decoy than the target.
  - The target map splits cos(target, query) − cos(target, decoy) = 0.889 − 0.881 = +0.008. The target is nearly as close to its own decoy as to the query, so 52% of its residues are blue. The 3D render shows one whole helix and the C-terminal tail in blue.
- **The target-vs-decoy test fails outright.** It is 0.36, below 0.5 and below contact count (0.44): the query residues that favour this hit are mostly the ones aligned to the *decoy* instead. This is the lowest value of the 20 case studies, and the clearest single number that the hit is wrong.
- **The links do not flag it.** All four lie in the lower triangle and join query 13-19 x 28-37 to target 11-18 x 29-35, agreeing with the alignment 0.26 against 0.00 for the same grid cell, so the link margin is *positive* (+0.26). The query's conserved-contact enrichment is also significant (1.74, p = 0.005). Two short helical domains share local contact patterns whatever their topology.
- **This is the opposite of the earlier diff-mean example**, where the links were what exposed the wrong-fold hit (link margin −0.49) while the map said little. Neither check is sufficient on its own: look at both, plus the margin over the decoy, which here is only 0.028.
- **Faithfulness does not help you here.** Deletion is 0.52 against 0.65 random and insertion 0.77 against 0.63, both healthy. The map honestly reflects what the model used; the model was simply wrong.

### Example: PyMOL renders

![Per-residue scores on the structures](imgs/explain_pymol_scores.png)

*`pymol_scores.png` for d2a73a1 → d2d7na1: query (left, superposed onto the target by USalign) and target (right), coloured by the `--display_map` score (here contrast_decoy). Colours run from near-white at 0 to dark orange for regions that favour the target, and to dark blue for regions that favour the decoy (little here; see the wrong-fold pair above for blue). Each protein is scaled to its own largest absolute value.*

![Linked regions on the structures](imgs/explain_pymol_links.png)

*`pymol_links.png`: the residues of each link, in the link colours from the figure; link 1 (blue) is drawn on top where links overlap. On both β-sandwiches each link colours corresponding parts of the fold: blue and green the central strands of the sheet, orange and yellow the neighbouring strand and the loop beside it. These renders use the crystal `.ent` structures. With the CG production structures (C-alpha only) PyMOL draws tubes instead of secondary structure.*

## Channel breakdown (`--channels`)

The exact split above says *where* the similarity comes from, but not *which channel*: the network's first layer mixes R, G and B, so by the last layer the channels are no longer separate. `--channels` (on by default in `explain_batch.sh`; `CHANNELS=0` to skip) separates them by removing channels from the input and re-running the model.

**How.** The six channels (three per half) are treated as six players:

| Channel (figure label) | Internal name | Half | Image channel |
|---|---|---|---|
| VdW attractive | `vdw_attractive` | upper | R |
| VdW repulsive | `vdw_repulsive` | upper | G |
| Hydrophobicity diff. | `distance` | upper | B |
| Elec. attractive | `elec_attractive` | lower | R |
| Elec. repulsive | `elec_repulsive` | lower | G |
| Hydrophobicity mean | `hydrophobicity` | lower | B |

For each of the 2^6 = 64 combinations of channels, the missing channels are blanked in one protein's native proteogram, and the exact cell x cell split is recomputed against the other, unchanged protein. Blanked means set to 0, the "no interaction" value; `--channel_fill gray` uses 128 instead.

The 64 splits are combined with Shapley weights. Each split is exact and Shapley values add linearly. So every cell pair (and so every region, link and residue) divides **exactly** into six channel values, which sum to the full split minus the split with that protein fully blanked.

This is done twice, once removing the query's channels and once the target's: 128 extra forward passes per pair (a few seconds on a GPU, about 20 s on a laptop CPU).

![Channel breakdown for d2a73a1 -> d2d7na1](imgs/explain_channels.png)

*`channels.png` for the example pair.*
- *Top two rows:* each channel's Shapley map on the query and on the target (orange raises the similarity, blue lowers it), with the channel's share of the explained similarity in the title.
- *Bottom left:* channel totals, which sum to the cosine (0.945) minus the cosine with that protein blanked (0.229 query side / 0.232 target side).
- *Bottom right:* the channel mix of each top link from the main figure.

For this pair the **hydrophobicity mean** carries 57% (query side) and 51% (target side) of the explained similarity, the **hydrophobicity difference** 29% and 36%, VdW attractive 8% and 7%, VdW repulsive 6% and 5%, and the electrostatic channels about 0. The four links are 98-103% hydrophobicity mean: slightly over 100% because the hydrophobicity difference contributes a small *negative* share to three of them, which is possible for Shapley values (see "Reading it" below).

The batch shows the same pattern. Mean query-side shares by stratum are 55-57% hydrophobicity mean and 29-31% hydrophobicity difference; all four VdW and electrostatic channels together contribute 14-16%, nearly all of it VdW. Under the earlier per-image energy scaling the energies took about 9%, and under the original layout about 3%, so the asinh scale is what moved weight onto them.

**Outputs.** The channel split adds columns and files to every output:
- `summary.tsv` gains `ch_<channel>_query` / `_target` (Shapley totals, in cosine units), `ch_share_<channel>_query` / `_target` (shares of the explained part), `cos_blank_query` / `_target`, and `channel_split_error` (the 64-subset reconstruction against the main split, about 1e-9 from float32).
- `links.tsv` gains `ch_share_<channel>` per link.
- `residues_*.tsv` gains `ch_<channel>` per residue.
- `maps.npz` stores the per-channel cell maps.
- `report.txt` lists the mean query-side shares by stratum.

Column names use the internal channel names above.

**Reading it.**
- **Shares are of the explained part.** A blanked proteogram still scores about 0.2 against most targets (median `cos_blank_query` over the batch), so the channels explain cosine minus that baseline. Shares compare channels within a pair; the totals (`ch_<channel>_*`) compare pairs.
- **Why a channel's map covers both triangles.** A channel map is not an image of that channel's pixels.
  - For each last-layer cell, it shows how much that cell's contribution to the cosine changes when the channel is removed, averaged over every combination of the other five channels being present or absent.
  - Each cell's features are computed from a wide region of the image. So blanking the hydrophobicity mean (lower triangle) also changes the features, and so the contributions, of cells that sit over the upper triangle; in the example it lowers the cells along the upper side of the diagonal.
  - The values are this channel's own effect, not the leftover contributions of the other channels. The other channels only set the context in which the removal is measured.
- **Why there are positive and negative values, and the scale.**
  - Orange means the channel raises that cell's contribution; blue means the cell contributes *more* without it. Negative values come from the cosine's normalisation: adding a channel changes the length of the whole embedding, so a cell whose features do not grow with the rest gets a smaller share of the similarity.
  - The maps are not normalised per channel. Values are Shapley values in cosine units spread over each cell's pixels, and a protein's six maps share one colour scale (symmetric around 0), so map intensities can be compared across channels.
  - The percentages in the titles are each channel's share of the explained similarity.
- **Blanked images are unusual inputs.** The model never saw a proteogram with a channel missing, so the values describe how the trained model's score responds to removing a channel, not a physical energy decomposition. Exact Shapley handles interactions between channels correctly, but this caveat remains. Hydrophobicity difference and mean are features rather than forces, so "contribution by channel" is the accurate wording.
- **Shapley shares are not training ablations.** Retraining without a channel (`ablation_train.sh`) measures what the model loses when that channel is never available; the Shapley share measures what *this trained model* relies on. A channel can matter little in the ablation yet get a large share, or the reverse, when another channel carries the same information.

## Interpreting the checks

| Column | Question | Good sign |
|---|---|---|
| `decomposition_error` | Does the split reproduce the search score? | about 1e-16 (always) |
| `auroc_query`, `auroc_target` | Do high-scoring residues sit in the aligned core (pairs within 5 A)? | > 0.5 |
| `contact_enrichment_*`, `contact_p_*` | Share of map mass on contacts conserved under the alignment, against a null that shifts scores along each diagonal | enrichment > 1, p < 0.05 |
| `link_agree_residual` vs `link_base_residual`, `link_base_samecell` | Do the top (residual) links join regions that USalign also pairs, compared with linking to an average target cell, and with linking each cell to the same grid cell of the target? | agree above both |
| `link_agree_contribution`, `link_agree_lift`, `link_agree_centered` | The same for links ranked by raw contribution, by lift, or by the centered-cosine matrix | for comparison |
| `auroc_<map>_query`, `_target` vs `auroc_degree_*`, `auroc_termini_*` | Aligned-core AUROC of each map, against contact count and distance from the chain ends, which find the core without looking at the target | above the baselines |
| `disc_auroc_<map>` vs `disc_auroc_degree` | Target-vs-decoy test ([below](#is-a-map-pair-specific)) | > 0.5 and above the baseline |
| `disc_partial_<map>` | The target-vs-decoy test after removing the map's dependence on contact count | > 0.5 |
| `swap_corr_<map>` | Correlation of the map with the same map computed against the decoy | well below 1 |
| `deletion_auc_exact` vs `deletion_auc_random` | Does removing the top-scoring cells lower the score faster than removing random cells? (see [Faithfulness](#faithfulness-deletion-and-insertion)) | exact below random for the same pair |
| `insertion_auc_exact` vs `insertion_auc_random` | Does restoring only the top cells rebuild the score faster than restoring random cells? | exact above random for the same pair |

### Is a map pair-specific?

A map can sit in the aligned core (AUROC well above 0.5) without saying anything about the target, because the core is where any protein's map is strong. The tests below separate the two. They are reported per map in the "Map tests" section of `report.txt` and in `map_tests.tsv` (query side, medians, overall and per stratum):

- **Baseline (`auroc`, `vs_degree`, `p_degree`).** The map's aligned-core AUROC against that of contact count. A map that does not beat contact count adds nothing to "this is the core".
- **Target-vs-decoy test (`disc`, `disc_gt05`, `p_disc`).** The query is also aligned to its decoy (its best-scoring protein from a fold other than both the query's and the target's). Some query residues align to the target but not the decoy, others to the decoy but not the target. The test is the map's AUROC for telling the first group from the second. A map that ignores which partner it explains has no reason to favour either group, so it scores about 0.5. `p_disc` is a Wilcoxon test of the per-pair values against 0.5; `n_disc` counts pairs with at least 3 residues in each group.
- **The same for contact count (`disc_vs_degree`, `p_disc_degree`).** The residues aligned to the target can simply be more buried than those aligned to the decoy, which would push even a target-blind map above 0.5. So the map must also beat contact count scored the same way.
- **Burial-controlled test (`partial`, `partial_gt05`, `p_partial`).** Within each pair's discriminating residues, the map's ranks are regressed on the contact-count ranks, and the target-vs-decoy AUROC is computed on the residual. Above 0.5 means the map carries information about the target that burial does not. This differs from `disc_vs_degree`: a map can know something beyond burial and still be no better than burial at the task.
- **`swap_corr`** is descriptive: the correlation between the map and the same map computed against the decoy. Close to 1 means the map hardly depends on the partner (the exact map's is about 0.999).

Read a map as showing *why this pair matches* only if it passes the target-vs-decoy test and the burial-controlled test. Otherwise describe it as "where the model looks". Say it is better than burial only if it also beats contact count (`disc_vs_degree`).

**Results for the reported model** (`explain_resize500-scratch-asinh_seed1_20261219-145958`): 458 pairs, 390 of them with the target-vs-decoy test. Values are medians, with Wilcoxon p against 0.5.

| Map | Aligned-core AUROC (contact count 0.702) | Target vs decoy | Burial-controlled | swap_corr |
|---|---|---|---|---|
| exact | 0.657 | 0.515 (p = 0.33) | 0.511 (p = 0.56) | 0.995 |
| centered | 0.674 | 0.520 (p = 0.07) | 0.514 (p = 0.18) | 0.950 |
| contrast_bg | 0.674 | 0.523 (p = 0.06) | 0.522 (p = 0.14) | 0.958 |
| **contrast_decoy** | 0.615 | **0.601** (p = 1e-9) | **0.593** (p = 1e-8) | n/a |
| correspondence | 0.686 | 0.534 (p = 0.001) | 0.526 (p = 0.007) | 0.932 |

Only `contrast_decoy` and `correspondence` are above 0.5 on both tests, and `contrast_decoy` is much the stronger. The exact, centered and background-contrast maps show no significant target-vs-decoy signal at all; under diff-mean all five maps passed, so this model's plain maps are more target-blind, not less. Against contact count, which scores 0.585 on the target-vs-decoy test:
- `contrast_decoy` ties it (median difference +0.016, p = 0.68);
- the other four are significantly below it (p from 0.002 to 4e-8).

So `contrast_decoy` knows something about the target beyond burial, but overall is not better than burial at the task. (It has no swap_corr, because it already uses the decoy.)

By stratum, the signal is strongest in `fold_remote`:

| Stratum | contrast_decoy, burial-controlled | p | Note |
|---|---|---|---|
| fold_remote | 0.637 | 3e-6 | **also beats contact count (+0.080, p = 0.001)**, the only stratum that does |
| superfamily_remote | 0.617 | 3e-4 | passes; `correspondence` also passes (0.548, p = 0.04) |
| family_top1 | 0.598 | 0.02 | passes (30 pairs with the test) |
| novel_superfamily | 0.589 | 0.2 | n.s. (67 pairs); only `correspondence` passes (0.547, p = 0.02) |
| fold_remote_miss (control: the hit is a wrong fold) | 0.527 | 0.6 | n.s.; no map passes |

The remote-fold pairs are where Proteogram is strongest and the aligners miss, and they are where the maps say most about the target: this is the one stratum where the map beats the target-blind contact count, which it did not do under diff-mean. The wrong-fold control shows no significant signal, as it should. The strata that pass have changed between models (diff-mean had `fold_remote` only; run 3 had `superfamily_remote` and `novel_superfamily` too), so treat per-stratum map claims as model-specific and check `map_tests.tsv` for the model you are explaining.

### Faithfulness: deletion and insertion

A map is *faithful* if the regions it ranks highest are the regions the model actually depends on. A map can look plausible without being faithful, so this is tested directly by editing the query image and re-running the model (`--faithfulness`, on by default in `explain_batch.sh`):

- **Deletion.** Rank the query's 256 cells by the exact query map. Blank out the top 0%, 10%, 20%, ... 100% of cells (each cell's block of the input image is set to black, the proteogram's "no interaction" value; `--mask_fill gray` uses the pad value instead). Re-embed the edited query at each step and record its cosine to the unchanged target. If the map is faithful, the cosine falls quickly at first, because the most important regions go first.
- **Insertion.** The reverse: start from a blank image and restore the top cells first. If the map is faithful, the cosine climbs back quickly.
- **Random order.** Repeat both with the cells in random order (`--n_random`, default 5 orders, averaged). This is the reference.

Each curve is summarised by its **AUC**: the area under cosine-versus-fraction-of-cells, with the fraction running from 0 to 1. Since the x-axis has length 1, the AUC is simply the average cosine along the curve. A low deletion AUC means the score dropped early; a high insertion AUC means it recovered early.

**What "deletion below random" means.** Compare `deletion_auc_exact` with `deletion_auc_random` for the same pair; the map is doing better than chance when exact is lower. It is **not** a comparison with 0.5. The 0.5 reference applies to the AUROC columns, where 0.5 is chance, but these AUCs are average cosines. Their level depends on the pair: where the curve starts (the pair's own cosine) and where it ends (the cosine of a fully blanked image to the target, which is not 0). Only the gap between the map's order and the random order means something:

- deletion: exact 0.74 vs random 0.83 → removing the top cells costs the score faster than chance (gap 0.09);
- insertion: exact 0.89 vs random 0.82 → the top cells alone rebuild most of the score;
- exact ≈ random → the map's ranking carries no more information than chance about what the model uses.

Across a batch, report the share of pairs where exact beats random and the mean gap, per stratum. In the 458-pair batch:
- deletion was below random for 100% of pairs (mean gap 0.141);
- insertion was above random for 99.8% (mean gap 0.136).

Gaps were similar across strata, including the wrong-fold control. Faithfulness says the map reflects the model, not that the model is right.

The test masks whole cells (about L/16 residues on each side), so it checks the maps at the resolution they are drawn at, not single residues. Only the query is edited; the target stays fixed.

For the example pair above (one pair, so an illustration only):

| Check | d2a73a1 -> d2d7na1 | d1x58a1 -> d1lqca_ (wrong fold) |
|---|---|---|
| Cosine / TM-score | 0.945 / 0.59 (crystal structures) | 0.889 / 0.33 |
| Residue AUROC, exact map (query / target) | 0.57 / 0.68; contact count 0.81 / 0.74 | 0.87 / 0.57; contact count 0.62 / 0.67 |
| Conserved-contact enrichment (query) | 1.40x, p = 0.001 (the smallest possible with 1,000 shuffles) | 1.74x, p = 0.005 |
| Residual-link agreement vs random cell / same grid cell | 0.34 vs 0.13 / 0.03 | 0.26 vs 0.14 / 0.00 |
| Target-vs-decoy AUROC, contrast_decoy vs contact count | 0.73 vs 0.74 | **0.36** vs 0.44 |
| Margin over the decoy | +0.074 | +0.028 |
| Deletion AUC, exact vs random | 0.55 vs 0.69 | 0.52 vs 0.65 |
| Insertion AUC, exact vs random | 0.81 vs 0.66 | 0.77 vs 0.63 |

Note what does *not* separate these two pairs: both are faithful, both have significant contact enrichment, and both have links that beat the same grid cell. The wrong-fold pair even has the higher query-side residue AUROC. What separates them is the target-vs-decoy AUROC (0.73 against 0.36) and, less sharply, the margin over the decoy. Across the batch the exact map's residue AUROC was below the target-blind contact count (0.657 vs 0.702), so in general the residue AUROC shows where the model looks, not why this target matched. The maps that pass the [pair-specificity tests](#is-a-map-pair-specific) carry that.

**Caveats.**
- **Read the structural checks by TM-score.** For pairs with TM-score >= 0.5 the alignment is a trustworthy reference. For remote pairs (often < 0.5, including most `fold_remote` aligner-miss cases) the alignment is itself weak. Low agreement there is ambiguous, not a failure of the map.
- **The exact maps are mostly target-blind.** Feature values are non-negative and share a dominant direction, so a region that is strong in general scores well against any partner. Before calling a region pair-specific, use the `contrast_decoy` map and check the [map tests](#is-a-map-pair-specific) for that stratum. Its effect is modest, so present it as "why this target rather than the best decoy from a third fold", not as a precise residue map.
- **The decoy can share the target's fold.** The decoy is the query's best hit from a fold other than the *query's*. When the hit itself is a wrong fold (as in the wrong-fold example), the decoy may come from the same wrong fold, and `contrast_decoy` then compares two similar hits.
- **Link ranking.** Residual links (the default, 0.52) agreed with the alignment more than the alternatives:
  - links ranked by raw contribution: 0.47;
  - links from the centered matrix: 0.48;
  - links ranked by lift: 0.38;
  - the same-grid-cell baseline: 0.44.

  Raw contribution favours generally strong "core × core" cells. For proteins of similar length the same-cell baseline is hard to beat, which is why the residual links' margin is significant only in the two remote strata.
- **Faithfulness is measured with the exact ranking.** The deletion and insertion test checks that the exact map's top cells matter to the score. It does not show that they matter to *this* target more than to others.
- **The maps explain the model's score, not biology directly.** They say what the network used; the structural checks say how often that coincides with the shared structural core.

## Picking case studies

`scripts/utilities/select_case_studies.py` picks 10 pairs where Proteogram does well and 10 where it does poorly, then the batch script explains them:

```bash
cd scripts/v2
python ../utilities/select_case_studies.py --run_dir ../data/.../explain_runs/explain_<TAG>_<time>
PAIRS_FILE=../data/.../explain_runs/explain_<TAG>_<time>/case_studies/pairs.tsv \
    OUT_NAME=explain_<TAG>_cases bash explain_batch.sh
```

- **Good:** `fold_remote` pairs from the batch run where all three aligners miss the fold and the hit is at search rank ≤ 3. They are ranked by how well the explanation holds up: faithfulness (deletion gap), links beating the same-cell baseline, the `contrast_decoy` target-vs-decoy AUROC, TM-score and the margin over the decoy.
- **Poor:** from every query in `pairs_<TAG>/candidates.tsv`. Proteogram's first hit outside the superfamily is another fold, while at least one aligner finds the fold, at search rank ≤ 3. They are ordered by the number of aligners that find the fold. USalign drops pairs with TM-score ≥ 0.5, where the structures agree and SCOPe's fold labels are the disagreement.
- Both lists keep one pair per query, at most two per target, and no reciprocal pairs. `case_studies/` gets `pairs.tsv`, `candidates.tsv` (every pair considered, with its diagnostics) and `selection.txt` (the command and rules).

The case-study run for the reported model (`explain_resize500-scratch-asinh_seed1_cases_20261219-163431`) has the standard 20 pairs, 10 good and 10 poor, 11 of them from novel-superfamily queries. The two examples above come from it: d2a73a1 → d2d7na1 is a good novel-superfamily case, and d1x58a1 → d1lqca_ is a poor one. `scripts/tmp/make_cases_doc.py` turns the run into a Word document with all 20 cases, their figures and a recommended shortlist.

Across those 20 cases, the checks separate good from poor like this:

| Check | Good (10) | Poor (10) |
|---|---|---|
| Link agreement / same-grid-cell baseline | 0.51 / 0.34 | 0.21 / 0.16 |
| Target-vs-decoy AUROC (median) | 0.70 (above 0.5 in 9 of 9 scored) | 0.58 (6 of 9) |
| Margin over the decoy | 0.060 | 0.041 |
| Deletion below random | 10 of 10 | 10 of 10 |

In the figures, lead with the links: for this model they separate good from poor more cleanly than the contrastive map does, which reverses the diff-mean result. Show a residue map only if its type passed the map tests for that stratum. A low TM-score with links that join corresponding segments is the strongest example of Proteogram seeing a shared fold that alignment-based scores miss. For a failure, no single check suffices: the clearest wrong-fold signals in this run were a target-vs-decoy AUROC below 0.5 (as in the example above) and a near-zero margin over the decoy, while one wrong-fold hit across a class boundary (d1tz1a2 → d1uhwa1) had the most confident contrastive map of all 20.
