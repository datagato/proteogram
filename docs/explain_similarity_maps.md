# Explaining Proteogram Similarity

*Applies to `scripts/v2/explain_batch.sh`, `select_explain_pairs.py`, `explain_similarity_maps.py` and `proteogram.v2.similarity_maps` / `proteogram.v2.usalign`.*

For a query and a hit, this pipeline shows **which regions of the two proteograms, and so which residues, made the model call them similar**. It then checks those regions against a structural alignment from USalign.

## How it works

Search embeds a proteogram as the average of ResNet18's last feature map (a 16 x 16 grid of cells for a 500 x 500 input). Because the embedding is an average, the cosine similarity splits **exactly** over pairs of cells:

    cos(q, t) = sum_a sum_b F_q(a) . F_t(b) / (256^2 |q| |t|)

where:

- **F_q(a)** is the 512-number feature vector that ResNet18's last convolutional block (`layer4`) outputs at cell *a* of the query's 16 x 16 grid: one value per feature channel, all >= 0 (they follow a ReLU). The network downsamples by 32, so cell *a* is centred on one block of about 31 x 31 pixels of the 500 x 500 input, and so on one block of residue pairs.
- **F_t(b)** is the same for cell *b* of the target.
- **q** and **t** are the search embeddings: the averages of F_q(a) over the query's 256 cells and of F_t(b) over the target's, i.e. q = (1/256) sum_a F_q(a). |q| and |t| are their lengths.
- **F_q(a) . F_t(b)** is the dot product of the two 512-number vectors: how strongly query cell *a* and target cell *b* respond to the same features.

Each term F_q(a) . F_t(b) / (256^2 |q| |t|) is the contribution of the pair (query cell *a*, target cell *b*). There are 256 x 256 such terms, and the query-cell x target-cell matrix they form sums to the search score, with no gradients and no approximation. From it come:

- a **query map** and a **target map** (row and column sums of the matrix, each summing to the cosine);
- **links**: the top cell pairs, read as "this query region matched that target region";
- **centered maps** (optional): the same, minus what every protein shares with the corpus mean embedding;
- **contrastive and correspondence maps**, described next, which ask why this target rather than another.

### Which map answers "why does it match *this* target?"

The exact query and target maps answer "where does the model look in this protein?", not "why does it match this target?". Most of the cosine is shared by any target: top hits score about 0.9, and even a completely blank proteogram still scores about 0.6 against the target. The cell features also share one dominant direction, so a cell's dot product with *any* embedding mostly measures how active that cell is. In the run 3 batch (450 pairs):

- a query's exact residue map computed against its target and against its decoy (a protein from another fold) correlated 0.999 (0.969 for the centered map);
- its AUROC for the aligned core (0.665) was below that of simply counting each residue's contacts (0.698).

The pair-specific information is in *which* cells pair up, which summing a row of the matrix throws away. So the pipeline adds maps that ask a contrastive or correspondence question:

| Map (`summary.tsv` / `residues_*.tsv` name) | What it shows | Sums to |
|---|---|---|
| `exact` (`score`) | The exact split above: where the model looks | cos(q, t) |
| `centered` | Exact split of q · (t − corpus mean) | the centered score |
| `contrast_decoy` | Why the target beats the **decoy**, the query's best-scoring protein from another fold: F_q(a) · (t̂ − r̂) / (256 \|q\|) | cos(q, t) − cos(q, decoy) |
| `contrast_bg` | Why the target beats an average corpus protein: F_q(a) · (t̂ − b̄) / (256 \|q\|), b̄ = mean of unit-length corpus embeddings | cos(q, t) − mean cos(q, corpus) |
| `correspondence` | How strongly a cell has **one specific partner** on the other side: its largest positive entry in the residual matrix | nothing (not a split of the score) |

t̂ is t scaled to unit length. The target side uses the same formulas with the roles swapped, against the target's own decoy. The contrastive maps are signed: a negative cell favours the decoy (or the average protein) over the target.

**Residual matrix and links.** The residual is the cell × cell matrix minus its rank-1 part, the outer product of the query and target maps divided by the cosine. The rank-1 part is what the matrix would be if every query cell matched every target cell in proportion to how active both are ("core × core"), which any target would share. Each row and column of the residual sums to zero. Links are its top entries (`--link_rank residual`, the default). In the run 3 batch, residual links agreed with the alignment 49% of the time, against 38% for links ranked by raw contribution, 41% for linking each cell to the same grid cell of the target, and 14% for a random target cell. The margin over the same-cell baseline is significant overall and in every stratum except novel_superfamily, and largest for remote pairs.

**Centering both sides.** Another way to remove the shared direction is to subtract the corpus mean embedding μ from every cell's features on both sides and split the centered cosine cos(q − μ, t − μ) (`sm.decompose_centered`). Two things limit it:

- *It explains a different score.* Over the 1,707-protein run 3 corpus, the centered cosine keeps the same top hit for 80% of queries (top-10 overlap 0.82). It is not worse for retrieval: with the eval's metric definitions, rP@1 fold rises from 0.565 to 0.611 and rP@1 superfamily is unchanged (seed 0 only; `scripts/tmp/centered_similarity.py` compares the variants). But it ranks the explained target exactly as the search does for only half of the selected pairs: 92% in family_top1 and 74% in novel_superfamily, but 54% in superfamily_remote and 30% in fold_remote. `pairs.tsv` records `centered_cosine` and `centered_rank` (compare with `search_rank`), and `ranked_check.txt` gives the corpus-wide agreement.
- *Its per-cell maps add nothing.* (F_q(a) − μ)·(t − μ) = F_q(a)·(t − μ) − μ·(t − μ), and the second term is the same for every cell. So the query map is the `centered` map shifted by a constant; their residue scores correlate 1.000. It is therefore not offered as a separate residue map.

What centering both sides does change is the cell × cell matrix, since each entry loses its row and column effects along μ. Its top entries are offered as links (`--link_rank centered`). `summary.tsv` gets `link_agree_centered` / `link_base_centered`, `links.tsv` a `centered` column, and `report.txt` compares centered links with residual links per stratum, also on the pairs where the centered cosine keeps the target's rank. `centered_cos_total` is the pair's centered cosine. In the 450-pair run 3 batch, centered links agreed with the alignment less than residual links in every stratum (0.386 vs 0.491 overall, paired p = 2e-37; fold_remote 0.33 vs 0.39). They were also worse on the half of the pairs where the centered cosine keeps the target's search rank (0.46 vs 0.59), so the gap is not only from pairs where centering changes the ranking. Keep residual links as the default.

`figure.png` and the PyMOL B-factors show `--display_map` (default `contrast_decoy`, the one map that passed the pair-specificity tests; `DISPLAY_MAP=` in `explain_batch.sh`). The signed maps (`centered`, `contrast_bg`, `contrast_decoy`) are drawn on a scale centred on 0: orange regions raise the score or margin, blue regions lower it (for `contrast_decoy`, they look more like the decoy than the target). `exact` and `correspondence` are drawn min to max in orange. A pair given with `--pair` has no decoy, so it falls back to `exact`; use a pairs file from `select_explain_pairs.py` to get the decoys. Every map is written to `residues_*.tsv` and tested the same way (see [Is a map pair-specific?](#is-a-map-pair-specific)).

![Cell maps for d1afwb1 -> d2d3tc1](imgs/explain_cell_maps.png)

*Every map type for one pair (run 3 model, both c.95.1.1, cosine 0.963) on the 16 x 16 grid. Top row: the exact query and target maps and the cell x cell matrix, as shares of the cosine (each sums to 1), and the residual matrix (the cell x cell matrix minus its core x core part; rows and columns sum to 0). The 256 x 256 matrices number cells row by row, so neighbouring grid rows are 16 entries apart, which gives the dotted look. Bottom row: the query's centered, contrast_decoy and correspondence maps. The exact and centered maps peak on the same lower-right block, where the model looks in this protein. contrast_decoy (against d2dpyb2, the query's best-scoring protein from another fold) moves most of its weight to the lower-left block, residues 17-34 x 236-253: that region separates the target from the decoy, and it is also residual link 2 in the pair figure below.*

The maps are upsampled to the native L x L proteogram and summed per residue. The proteogram's lower triangle is stored rotated 180 degrees: lower pixel (p, q) is residue pair (L-1-p, L-1-q), and the code handles this. The halves hold different channels:

| Half | Channels |
|---|---|
| Upper | VdW attractive, VdW repulsive, C-alpha distance |
| Lower | Electrostatic attractive, electrostatic repulsive, hydrophobicity |

**Resolution.** One cell covers about L/16 residues per axis (about 10 for a 150-residue domain, 25 for 400). The maps locate segments, not single residues. A cell is centred on its block but sees beyond it, which is why the faithfulness test below exists.

## Running it

Requirements: the trained ResNet18 checkpoint and its `evaluate_methods_v2.py` run, the proteogram images, USalign, and optionally PyMOL. PyMOL is run as a program (`pymol -cq`), so it is not a Python dependency.

**USalign.** `explain_batch.sh` uses `USalign` on `PATH`, else `~/Documents/bin/USalign/USalign`; set `USALIGN=/path/to/USalign` for anything else. If it is not found, the run **stops before doing anything**. Set `USALIGN=none` to run deliberately without the structural checks. Called directly, `explain_similarity_maps.py` behaves the same way: `--usalign PATH`, or `--no_usalign`.

Use the machine that has the SCOPe `.ent` structures. Without them the script falls back to the CG production structures, and about 14% of those do not match their proteogram's residue count. Those structures are skipped, not guessed.

From `scripts/v2`:

```bash
bash explain_batch.sh                       # run 3 model, all strata
USALIGN=$HOME/Documents/bin/USalign/USalign bash explain_batch.sh
MAX_PAIRS=6 bash explain_batch.sh           # smoke test
DISPLAY_MAP=correspondence bash explain_batch.sh   # show a different map on the figures
FAITHFULNESS=0 bash explain_batch.sh        # ~3x faster, no deletion/insertion test
CHANNELS=0 bash explain_batch.sh            # skip the per-channel split
MODEL=.../proteogram_model_..._seed1_....pt \
  EVAL_DIR=.../eval_runs/eval_20261126-002519_superfamily_k10 TAG=run36 bash explain_batch.sh
```

`explain_batch.sh` runs two steps:

1. **`select_explain_pairs.py`** re-embeds the eval corpus with the model and rebuilds each query's full ranked list. It checks the top 10 against the eval run (`ranked_check.txt`; expect about 99% overlap) and samples pairs by stratum. For every pair it also records each side's decoy (`query_decoy`, `target_decoy`: the highest-ranked corpus protein from another fold, not the partner) and saves `corpus_unit_mean_embedding.pt` for `contrast_bg`, plus each pair's centered cosine and the target's rank under it (`centered_cosine`, `centered_rank`). It also writes `candidates.tsv`: every query's first hit outside its superfamily with the same columns, for [picking case studies](#interpreting-the-checks). It is skipped if `pairs_<TAG>/candidates.tsv` exists; set `FORCE_SELECT=1` to redo it. The same seed gives the same pairs on the same machine. A CPU and a GPU can rank a few near-tied hits differently: rerun locally, 442 of run 3's 450 pairs were reproduced.
2. **`explain_similarity_maps.py`** explains every pair.

**Strata.** A *stratum* is a group of pairs chosen by the same rule, such as "the query's first hit outside its own superfamily, when that hit is in the same fold". The pipeline samples pairs separately within each stratum (up to `N` each, default 100) instead of sampling from all pairs together. Two reasons: the groups behave differently (a same-family hit is close to a duplicate, while a remote fold hit is not), and a pooled sample would be dominated by the most common kind of pair. Results are therefore reported per stratum, and the `stratum` column in `summary.tsv` says which group each pair came from. The strata match the remote-homology metrics of `evaluate_methods_v2.py`:

| Stratum | Pair | Purpose |
|---|---|---|
| `family_top1` | top-1 hit, same family | reference: near-duplicate matches |
| `superfamily_remote` | first hit outside the query's family, same superfamily | remote homology |
| `fold_remote` | first hit outside the query's superfamily, same fold | Proteogram's strength. Every case all three aligners miss comes first (`aligners_miss_fold`) |
| `fold_remote_miss` | first hit outside the superfamily, different fold | control: confident errors |
| `novel_superfamily` | top-1 hit of a query whose superfamily was not in training | generalisation |

For a few hand-picked pairs, call the explainer directly:

```bash
python explain_similarity_maps.py --model_file MODEL.pt --pair d1afwb1 d2d3tc1 --faithfulness
```

`--pair` gives no decoys, so `contrast_decoy` and the target-vs-decoy test are skipped, and the figure falls back to the exact map. Without `--center_file` the centered maps and links are skipped too, and without `--contrast_file`, `contrast_bg`. For the full set, pass a pairs file with `query_decoy` / `target_decoy` columns (from `select_explain_pairs.py`, or written by hand) together with the corpus files. The examples below were made this way:

```bash
python explain_similarity_maps.py --model_file MODEL.pt --pairs_file example_pair.tsv \
    --center_file pairs_run3/corpus_mean_embedding.pt --contrast_file pairs_run3/corpus_unit_mean_embedding.pt \
    --channels --faithfulness
```

## Outputs

Each batch writes `evaluation/explain_runs/pairs_<TAG>/` and `evaluation/explain_runs/explain_<TAG>_<time>/`. The second holds:

| File | Contents |
|---|---|
| `summary.tsv` | One row per pair: cosine, alignment, every check below, stratum |
| `report.txt` | Console log, with means by stratum, SCOPe relation, TM-score bin and aligner outcome, then the map tests |
| `map_tests.tsv` | The map-test table ([below](#is-a-map-pair-specific)), overall and per stratum |
| `pairs/<q>__<t>/figure.png` | Both proteograms with the `--display_map` map and numbered links, plus per-residue profiles (ticks = residues USalign aligns within 5 A) |
| `pairs/<q>__<t>/links.tsv` | Top links (`ranked_by`): residue segments on each side, contribution and share of the score, residual, lift, centered-matrix value |
| `pairs/<q>__<t>/residues_*.tsv` | Per-residue exact score (`score`, upper / lower half), `score_<map>` for every other map, alignment partner |
| `pairs/<q>__<t>/query.pdb`, `target.pdb` | `--display_map` scores in the B-factor column (0 to 100 per protein; signed maps -100 to 100, scaled by the largest absolute value so 0 stays 0); the query is superposed onto the target |
| `pairs/<q>__<t>/decoy.pdb`, `decoy_alignment/` | The query's decoy and its USalign alignment to the query (for the target-vs-decoy test) |
| `pairs/<q>__<t>/view_scores.pml`, `view_links.pml` | Open in PyMOL (`pymol view_scores.pml`); PNG renders are saved when PyMOL is found |
| `pairs/<q>__<t>/channels.png` | With `--channels`: the six channel maps per protein, channel totals, and each link's channel mix ([below](#channel-breakdown---channels)) |
| `pairs/<q>__<t>/maps.npz` | Raw cell matrix and cell maps of every type (and per-channel cell maps with `--channels`) |

Link labels read `lower 51-68x101-118`: the lower-triangle pixels for residue segments 51-68 against 101-118. These are electrostatic and hydrophobic interactions between those segments. Residue numbers follow proteogram order (1..L). `residues_*.tsv` gives the original PDB numbering in `resid`.

### Example: `figure.png`

![Pair figure for d1afwb1 -> d2d3tc1](imgs/explain_pair_figure.png)

*Made with the current defaults: the contrast_decoy map (decoy d2dpyb2) and residual links, with the crystal structures for the alignment ticks (TM-score 0.89 / 0.91).*

- **Top row.** Each proteogram is shown in gray with its map on top. A signed map such as contrast_decoy uses one scale for both proteins, centred on 0, in the map's own units (per pixel): orange raises the margin over the decoy, blue lowers it, and clear is 0. Here the target beats the decoy almost everywhere, so there is no blue; in remote pairs the decoy often wins whole segments. (`exact` and `correspondence` are scaled min to max in orange.) The dashed line is the diagonal, upper half above it, lower half below. Numbered boxes are the top links: the same number and colour on both sides, joined by a line, is one query region matched to one target region.
- **Profiles.** Per-residue scores for the query and target (signed maps: divided by the largest absolute score, filled orange above 0 and blue below; other maps: min to max). Shaded bands are the residues each link covers; ticks along the bottom mark residues USalign aligns within 5 A.
- **Legend.** Each link with its residue segments, its share of the score and its lift.

All four links are in the lower triangle (electrostatics and hydrophobicity; the [channel breakdown](#channel-breakdown---channels) shows it is hydrophobicity). Each joins essentially the same segments in both proteins: link 1 is query 51-68 x 101-118 to target 50-66 x 99-115. Link 2 (17-34 x 236-253, a contact between the N- and C-terminal segments) carries only 0.08% of the score, but twice what its two cells' overall strength predicts. Links 1, 3 and 4 are strong cells that match about as strongly as expected (lift 1.15). The contrast_decoy profiles peak at the chain ends (residues 17-50 and 220-250 on both sides), which is what separates the target from the decoy, rather than at the middle of the protein, where the exact map is strongest.

This is a close homolog (same family, nearly the same length), so it illustrates the outputs rather than the method's strength. Here linking each cell to the same grid cell of the target agrees with the alignment more often (0.76) than the residual links do (0.65), because similar-length homologs line up by position. Residual links beat that baseline on remote pairs (see [the residual matrix and links](#which-map-answers-why-does-it-match-this-target)).

### Example: a remote pair, where the decoy wins regions

![Pair figure for d1a66a_ -> d1oiob_](imgs/explain_pair_figure_remote.png)

*d1a66a_ (b.2.5.3, a novel_superfamily query) → d1oiob_ (b.2.3.5): same fold, different superfamily, search rank 2, cosine 0.926, TM-score 0.49 / 0.49. GTalign, USalign and Foldseek all miss the fold for this query (an aligners_miss_fold case). Both sides use the same decoy, d2a73b2 (b.1.29.1, immunoglobulin-like β-sandwich). Crystal structures; made with a pairs file from `select_explain_pairs.py`.*

![Per-residue scores on the structures, remote pair](imgs/explain_pymol_scores_remote.png)

*`pymol_scores.png` for the same pair: query (left, superposed) and target (right), on the signed scale.*

How to read it:

- **The two sides answer different questions.** The query map splits cos(query, target) − cos(query, decoy) = 0.926 − 0.890 = +0.037, so it is mostly orange. Its peaks are residues 45-70 and 100-125, under the links, and only the chain ends (25% of residues) lean slightly to the decoy. The target map splits cos(target, query) − cos(target, decoy) = 0.926 − 0.941 = −0.014. The target is closer to the Ig-like decoy than to the query, so most of it (69% of residues) is blue. Only residues 80-120, the segment the links join to the query's 100-125, favour the query.
- **Blue is information, not absence.** In the old min-to-max display, the target's blue segments (around residues 1-75 and 125-165) were the palest orange and looked like "unimportant". On the signed scale they read correctly: here the target looks more like a β-sandwich of another fold than like the query.
- **Check the pair-level numbers before reading residues.** For this pair the decoy aligns to the query about as well as the target does (TM-score 0.51 vs 0.49). The target-vs-decoy test on the query residues is near chance (0.52, 19 target-only vs 26 decoy-only residues). The residual links agree with the alignment (0.51) far above random cells (0.13), but below the same-cell baseline (0.71). So the figure shows where the model's margin comes from. It is not a residue-level account of the fold match.

### Example: PyMOL renders

![Per-residue scores on the structures](imgs/explain_pymol_scores.png)

*`pymol_scores.png`: query (left, superposed onto the target by USalign) and target (right), coloured by the `--display_map` score (here contrast_decoy): from near-white at 0 to dark orange for regions that favour the target, and to dark blue for regions that favour the decoy (none in d1afwb1 → d2d3tc1; see the remote pair above for blue). Each protein is scaled to its own largest absolute value.*

![Linked regions on the structures](imgs/explain_pymol_links.png)

*`pymol_links.png`: the residues of each link, in the link colours from the figure; link 1 (blue) is drawn on top where links overlap. These renders use the crystal `.ent` structures. With the CG production structures (C-alpha only) PyMOL draws tubes instead of secondary structure.*

## Channel breakdown (`--channels`)

The exact split above says *where* the similarity comes from, but not *which channel*: the network's first layer mixes R, G and B, so by the last layer the channels are no longer separate. `--channels` (on by default in `explain_batch.sh`; `CHANNELS=0` to skip) separates them by removing channels from the input and re-running the model.

**How.** The six channels (three per half) are treated as six players:

| Channel | Half | Image channel |
|---|---|---|
| VdW attractive | upper | R |
| VdW repulsive | upper | G |
| C-alpha distance | upper | B |
| Electrostatic attractive | lower | R |
| Electrostatic repulsive | lower | G |
| Hydrophobicity | lower | B |

For each of the 2^6 = 64 combinations of channels, the missing channels are blanked in one protein's native proteogram (set to 0, the "no interaction" value; `--channel_fill gray` uses 128), and the exact cell x cell split is recomputed against the other, unchanged protein. The 64 splits are combined with Shapley weights. Each split is exact and Shapley values add linearly, so every cell pair (and so every region, link and residue) divides **exactly** into six channel values, which sum to the full split minus the split with that protein fully blanked. This is done twice, once removing the query's channels and once the target's: 128 extra forward passes per pair (a few seconds on a GPU, about 20 s on a laptop CPU).

![Channel breakdown for d1afwb1 -> d2d3tc1](imgs/explain_channels.png)

*`channels.png` for the example pair. Top two rows: each channel's Shapley map on the query and on the target (orange raises the similarity, blue lowers it), with the channel's share of the explained similarity in the title. Bottom left: channel totals, which sum to the cosine (0.963) minus the cosine with that protein blanked (0.597 query side / 0.608 target side). Bottom right: the channel mix of each top link from the main figure.*

For this pair hydrophobicity carries 76% (query side) and 79% (target side) of the explained similarity, the VdW channels and C-alpha distance 6-9% each, and the electrostatic channels almost nothing. So the lower-triangle signal in the main figure is hydrophobicity, not electrostatics. The residual links are 78-81% hydrophobicity, with C-alpha distance the next largest share (10-13%).

**Outputs.** `summary.tsv` gains `ch_<channel>_query` / `_target` (Shapley totals, in cosine units), `ch_share_<channel>_query` / `_target` (shares of the explained part), `cos_blank_query` / `_target` and `channel_split_error` (the 64-subset reconstruction against the main split, about 1e-9 from float32). `links.tsv` gains `ch_share_<channel>` per link, `residues_*.tsv` gains `ch_<channel>` per residue, and `maps.npz` stores the per-channel cell maps. `report.txt` lists the mean query-side shares by stratum.

**Reading it.**
- **Shares are of the explained part.** A blanked proteogram still scores about 0.6 against most targets, so the channels explain cosine minus that baseline. Shares compare channels within a pair; the totals (`ch_<channel>_*`) compare pairs.
- **Why a channel's map covers both triangles.** A channel map is not an image of that channel's pixels. For each last-layer cell, it shows how much that cell's contribution to the cosine changes when the channel is removed, averaged over every combination of the other five channels being present or absent. Each cell's features are computed from a wide region of the image, so blanking hydrophobicity (lower triangle) also changes the features, and so the contributions, of cells that sit over the upper triangle. The values are this channel's own effect, not the leftover contributions of the other channels; the other channels only set the context in which the removal is measured.
- **Why there are positive and negative values, and the scale.** Orange means the channel raises that cell's contribution; blue means the cell contributes *more* without it. Negative values come from the cosine's normalisation: adding a channel changes the length of the whole embedding, so a cell whose features do not grow with the rest gets a smaller share of the similarity. The maps are not normalised per channel: values are Shapley values in cosine units spread over each cell's pixels, and the colour scale is shared by a protein's six maps (symmetric around 0), so map intensities can be compared across channels. The percentages in the titles are each channel's share of the explained similarity.
- **Blanked images are unusual inputs.** The model never saw a proteogram with a channel missing, so the values describe how the trained model's score responds to removing a channel, not a physical energy decomposition. Exact Shapley handles interactions between channels correctly, but this caveat remains. Distance and hydrophobicity are features rather than forces, so "contribution by channel" is the accurate wording.
- **Shapley shares are not training ablations.** Retraining on one channel at a time measures what a channel can support *on its own*; the Shapley share measures what *this trained model* relies on. A channel can be informative alone yet get a small share because another channel carries the same information.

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
- **Target-vs-decoy test (`disc`, `disc_gt05`, `p_disc`).** The query is also aligned to its decoy (its best-scoring protein from another fold). Some query residues align to the target but not the decoy, others to the decoy but not the target. The test is the map's AUROC for telling the first group from the second. A map that ignores which partner it explains has no reason to favour either group, so it scores about 0.5. `p_disc` is a Wilcoxon test of the per-pair values against 0.5; `n_disc` counts pairs with at least 3 residues in each group.
- **The same for contact count (`disc_vs_degree`, `p_disc_degree`).** The residues aligned to the target can simply be more buried than those aligned to the decoy, which would push even a target-blind map above 0.5. So the map must also beat contact count scored the same way.
- **Burial-controlled test (`partial`, `partial_gt05`, `p_partial`).** Within each pair's discriminating residues, the map's ranks are regressed on the contact-count ranks, and the target-vs-decoy AUROC is computed on the residual. Above 0.5 means the map carries information about the target that burial does not. This differs from `disc_vs_degree`: a map can know something beyond burial and still be no better than burial at the task.
- **`swap_corr`** is descriptive: the correlation between the map and the same map computed against the decoy. Close to 1 means the map hardly depends on the partner (the exact map's is about 0.999).

Read a map as showing *why this pair matches* only if it passes the target-vs-decoy test and the burial-controlled test. Otherwise describe it as "where the model looks". Say it is better than burial only if it also beats contact count (`disc_vs_degree`).

**Run 3 results** (450 pairs, 382 with the target-vs-decoy test; medians, Wilcoxon p against 0.5; `explain_run3_20261128-141726`). Ten query–target pairs fall in two strata (mostly `novel_superfamily` plus another), so they count twice in the ALL row and share one `pairs/` folder.

| Map | Aligned-core AUROC (contact count 0.698) | Target vs decoy | Burial-controlled | swap_corr |
|---|---|---|---|---|
| exact | 0.665 | 0.541 | 0.528 | 0.999 |
| centered | 0.675 | 0.540 | 0.545 | 0.969 |
| contrast_bg | 0.678 | 0.545 | 0.544 | 0.981 |
| **contrast_decoy** | 0.633 | **0.569** (p = 5e-8) | **0.562** (p = 1e-7) | n/a |
| correspondence | 0.671 | 0.535 | 0.533 | 0.939 |

Only `contrast_decoy` passes. Contact count itself scores 0.576 on the target-vs-decoy test, so burial alone separates the two groups somewhat. Every other map is significantly below it. `contrast_decoy` ties it (median difference −0.016, p = 0.28), so it knows something about the target beyond burial but is not better than burial at the task. (It has no swap_corr, because it already uses the decoy.) Its burial-controlled AUROC by stratum:

| Stratum | Burial-controlled AUROC | p |
|---|---|---|
| superfamily_remote | 0.589 | 3e-5 |
| fold_remote | 0.577 | 0.008 |
| novel_superfamily | 0.615 | 0.01 |
| family_top1 | 0.480 | n.s. |
| fold_remote_miss (control: the hit is a wrong fold) | 0.522 | n.s. |

The signal is present in the remote strata and absent in the control, which is the pattern a real effect should have. In `fold_remote_miss` the target-blind maps reach about 0.55 on this test, so read that stratum's numbers for those maps as a property of the test, not of the maps.

### Faithfulness: deletion and insertion

A map is *faithful* if the regions it ranks highest are the regions the model actually depends on. A map can look plausible without being faithful, so this is tested directly by editing the query image and re-running the model (`--faithfulness`, on by default in `explain_batch.sh`):

- **Deletion.** Rank the query's 256 cells by the exact query map. Blank out the top 0%, 10%, 20%, ... 100% of cells (each cell's block of the input image is set to black, the proteogram's "no interaction" value; `--mask_fill gray` uses the pad value instead). Re-embed the edited query at each step and record its cosine to the unchanged target. If the map is faithful, the cosine falls quickly at first, because the most important regions go first.
- **Insertion.** The reverse: start from a blank image and restore the top cells first. If the map is faithful, the cosine climbs back quickly.
- **Random order.** Repeat both with the cells in random order (`--n_random`, default 5 orders, averaged). This is the reference.

Each curve is summarised by its **AUC**: the area under cosine-versus-fraction-of-cells, with the fraction running from 0 to 1. Since the x-axis has length 1, the AUC is simply the average cosine along the curve. A low deletion AUC means the score dropped early; a high insertion AUC means it recovered early.

**What "deletion below random" means.** Compare `deletion_auc_exact` with `deletion_auc_random` for the same pair; the map is doing better than chance when exact is lower. It is **not** a comparison with 0.5. The 0.5 reference applies to the AUROC columns, where 0.5 is chance, but these AUCs are average cosines. Their level depends on the pair: where the curve starts (the pair's own cosine) and where it ends (the cosine of a fully blanked image to the target, which is not 0). Only the gap between the map's order and the random order means something:

- deletion: exact 0.72 vs random 0.81 → removing the top cells costs the score faster than chance (gap 0.09);
- insertion: exact 0.91 vs random 0.79 → the top cells alone rebuild most of the score;
- exact ≈ random → the map's ranking carries no more information than chance about what the model uses.

Across a batch, report the share of pairs where exact beats random and the mean gap, per stratum. In the 450-pair run 3 batch, deletion was below random for 99.6% of pairs (mean gap 0.10) and insertion above random for 99.1%. The test masks whole cells (about L/16 residues on each side), so it checks the maps at the resolution they are drawn at, not single residues. Only the query is edited; the target stays fixed.

For the example pair above (one pair, so an illustration only):

| Check | d1afwb1 -> d2d3tc1 |
|---|---|
| Cosine / TM-score | 0.963 / 0.89 (crystal structures) |
| Residue AUROC, exact map (query / target) | 0.58 / 0.55; contact count 0.84 |
| Conserved-contact enrichment (query) | 1.65x, p = 0.001 (the smallest possible with 1,000 shuffles) |
| Residual-link agreement vs random cell / same grid cell | 0.65 vs 0.13 / 0.76 |
| Deletion AUC, exact vs random | 0.72 vs 0.81 |
| Insertion AUC, exact vs random | 0.91 vs 0.79 |

The split is faithful and the links join matching segments, but for a close homolog nearly every residue aligns, so the target-blind baselines (contact count, same grid cell) are hard to beat. Across the 450-pair run 3 batch, the exact map's residue AUROC was matched by target-blind baselines (contact count 0.698 vs 0.665), so the residue AUROC above shows where the model looks, not why this target matched. The links, and the maps that pass the [pair-specificity tests](#is-a-map-pair-specific), carry that.

**Caveats.**
- **Read the structural checks by TM-score.** For pairs with TM-score >= 0.5 the alignment is a trustworthy reference. For remote pairs (often < 0.5, including most `fold_remote` aligner-miss cases) the alignment is itself weak. Low agreement there is ambiguous, not a failure of the map.
- **The exact maps are mostly target-blind.** Feature values are non-negative and share a dominant direction, so a region that is strong in general scores well against any partner. Before calling a region pair-specific, use the `contrast_decoy` map (the only one that passed in run 3) and check the [map tests](#is-a-map-pair-specific). Its effect is modest, so present it as "why this target rather than the best other-fold decoy", not as a precise residue map.
- **Link ranking.** Residual links (the default) agreed with the alignment more than links ranked by raw contribution (0.49 vs 0.38), by the centered matrix (0.39) or by lift (0.21), and more than the same-grid-cell baseline (0.41). Raw contribution favours generally strong "core × core" cells. For a single close homolog of similar length, the same-cell baseline can win, as in the example above.
- **Faithfulness is measured with the exact ranking.** The deletion and insertion test checks that the exact map's top cells matter to the score. It does not show that they matter to *this* target more than to others.
- **The maps explain the model's score, not biology directly.** They say what the network used; the structural checks say how often that coincides with the shared structural core.

**Picking case studies.** `scripts/utilities/select_case_studies.py` picks 10 pairs where Proteogram does well and 10 where it does poorly, then the batch script explains them:

```bash
cd scripts/v2
python ../utilities/select_case_studies.py --run_dir ../data/.../explain_runs/explain_run3_<time>
PAIRS_FILE=../data/.../explain_runs/explain_run3_<time>/case_studies/pairs.tsv \
    OUT_NAME=explain_run3_cases bash explain_batch.sh
```

- **Good:** `fold_remote` pairs from the batch run where all three aligners miss the fold and the hit is at search rank ≤ 3. They are ranked by how well the explanation holds up: faithfulness (deletion gap), links beating the same-cell baseline, the `contrast_decoy` target-vs-decoy AUROC, TM-score and the margin over the decoy.
- **Poor:** from every query in `pairs_<TAG>/candidates.tsv`. Proteogram's first hit outside the superfamily is another fold, while at least one aligner finds the fold, at search rank ≤ 3. They are ordered by the number of aligners that find the fold. USalign drops pairs with TM-score ≥ 0.5, where the structures agree and SCOPe's fold labels are the disagreement.
- Both lists keep one pair per query, at most two per target, and no reciprocal pairs. `case_studies/` gets `pairs.tsv`, `candidates.tsv` (every pair considered, with its diagnostics) and `selection.txt` (the command and rules).

In the figures, lead with the links. Show a residue map only if its type passed the map tests for that stratum. A low TM-score with links that join corresponding segments is the strongest example of Proteogram seeing a shared fold that alignment-based scores miss.
