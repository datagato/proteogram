# Proteogram: an image embedding-based search approach to protein structure similarity

## Introduction

Proteogram is a novel approach to protein structure similarity search that represents protein structures as image data, enabling the use of computer vision models for efficient and accurate similarity detection. This repository leverages the SCOPe 2.08 protein structure dataset and classification hierarchy (https://scop.berkeley.edu) both to train as well as evaluate models.

### Overview

<img src="assets/figures/workflow-layers-cgmin.png" width="80%" alt="Proteogram workflow: training, inference, Proteogram layout and a coarse-grained Martini model">

The workflow has two parts (panel a); the numbers below match the figure's steps:

- **Training** (top):
  - **1:** The training set comes from SCOPe 2.08 domains (≤40% sequence identity, ≤500 residues). Whole families and superfamilies are held out for testing, and a BLAST screen removes test proteins that resemble the training set.
  - **2:** Each structure becomes a Proteogram, an image of physicochemical properties of its residue pairs, resized to 500 × 500 × 3.
  - **3:** A ResNet18, trained from random initialization, learns to predict the SCOPe superfamily (with fold and class as auxiliary targets). Training stops when remote-superfamily retrieval on the validation set stops improving.
  - **4:** The search corpus is converted once into Proteograms with the same pipeline.
- **Inference** (bottom):
  - **1–2:** A query structure (a PDB chain or a predicted model) is converted into a Proteogram the same way, in about 13–37 s on a GPU.
  - **3–4:** The trained network, with its classification layer removed, acts as an image-to-vector (Image2Vec) encoder and maps the Proteogram to a 512-dimensional embedding. The corpus Proteograms are embedded once with the same weights into a vector database.
  - **5:** The query embedding is searched against that database by cosine similarity (top 10).
  - **6:** The SCOPe classes, folds, superfamilies and GO terms of the closest hits characterize the query, including proteins that are not yet annotated.

A Proteogram stores each residue pair $(i, j)$ twice, once in each triangle, with different properties in the red, green and blue channels (panel b):

- **Upper triangle:** attractive and repulsive van der Waals energies, and the hydrophobicity difference.
- **Lower triangle:** attractive and repulsive electrostatic energies, and the hydrophobicity mean.

The four energies are averaged over a short molecular dynamics simulation of a coarse-grained Martini 3 model of the protein (panel c). The two hydrophobicity maps come from the residue sequence and the structure's contacts. The sections below describe each channel.

### Proteogram v2: Incorporating MD Simulations

Proteogram v2 extends the original approach by incorporating molecular dynamics (MD) simulations to compute physics-based residue-residue interaction energies. Instead of using static distance and property maps, v2 runs a short MD simulation of a coarse-grained Martini 3 model of the protein in OpenMM to calculate:

- **Van der Waals energies** - Attractive and repulsive Lennard-Jones interactions
- **Electrostatic energies** - Attractive and repulsive reaction-field Coulomb interactions

Each residue is represented by 1–6 beads, and the protein is simulated in explicit coarse-grained water with 0.15 M NaCl. The bonded model follows martinize2's `martini3001` topology: backbone terms depend on the secondary structure assigned by DSSP, and a backbone elastic network (`--no_elastic_network` turns it off) and disulfide bridges hold the fold. Missing residues are treated as chain breaks. The pipeline runs energy minimization, NVT and NPT equilibration (250 ps each, with the backbone restrained to the input structure until the last 100 ps; `--no_position_restraints` turns this off) and 2 ns of production dynamics by default (`--production_ns`); the bead-pair energies are averaged over production snapshots and summed to residue pairs. The resulting 3-channel data (with 6 attributes in total) provides a richer representation of protein structure that accounts for dynamic conformational sampling and solvent effects.

> **All-atom alternative.** The package also supports an all-atom pipeline (OpenMM with the AMBER ff19SB force field and explicit TIP3P water). It produces the same four energy maps at atomic resolution but is far slower (minutes to about an hour per protein, against seconds for Martini; see the timing tables under [System Requirements](#system-requirements)). **Coarse graining is the recommended path**, and the trained models and results in this repository use Martini Proteograms. Select the all-atom path by leaving `cg_method` empty in `config.yml` (or, for a single query, `--cg_method atomistic`).

For detailed information on the MD simulation methodology, see the two available pipelines:

- [Martini MD Simulation Methodology](docs/martini_md_simulation_methodology.md) (recommended) — the coarse-grained pipeline using the Martini 3 force field, which groups atoms into beads for substantially faster simulations at the cost of atomic detail.
- [Atomistic MD Simulation Methodology](docs/atomistic_md_simulation_methodology.md) — the all-atom pipeline using OpenMM with the AMBER ff19SB force field and explicit solvent, providing the highest-resolution physics-based interaction energies.

The v2 Proteogram approach creates an NxN 3-channel image representation (where N is the residue length) by stacking three categories of physicochemical residue-level information in the upper triangle and three categories in the lower triangle, making v2 proteograms **asymmetric**:

**Upper triangle** — MD-derived pairwise energies (Martini 3, averaged over the 2 ns production trajectory) and the hydrophobicity difference:

| Channel | Property | Description |
|---------|----------|-------------|
| R | VdW attractive energy | Dispersion ($r^{-6}$ term), kJ/mol; protein bead pairs within the 1.1 nm cutoff, summed per residue pair |
| G | VdW repulsive energy | Steric repulsion ($r^{-12}$ term), kJ/mol; protein bead pairs within the 1.1 nm cutoff, summed per residue pair |
| B | Hydrophobicity difference | $\lvert h_i - h_j \rvert$ for residue pairs within 10 Å (Cα–Cα, crystal structure); 0 elsewhere |

**Lower triangle** — complementary MD-pairwise energies and the hydrophobicity mean:

| Channel | Property | Description |
|---------|----------|-------------|
| R | Electrostatic attractive energy | Opposite-charge bead pairs ($q_i \cdot q_j < 0$), kJ/mol; reaction-field Coulomb within the 1.1 nm cutoff, summed per residue pair |
| G | Electrostatic repulsive energy | Like-charge bead pairs ($q_i \cdot q_j > 0$), kJ/mol; reaction-field Coulomb within the 1.1 nm cutoff, summed per residue pair |
| B | Hydrophobicity mean | $(h_i + h_j)/2$ for residue pairs within 10 Å (Cα–Cα, crystal structure); 0 elsewhere |

(The all-atom pipeline instead records atom pairs within 0.8 nm for VdW and uses direct Coulomb with no cutoff for the electrostatic maps, averaged over a 1 ns production run; see its methodology document.)

The four energy maps are scaled to [0–255] per image by default (Martini: clipped at the 99th percentile of non-zero values, then min-max). For scaling experiments, `create_v2_proteograms.py --save_raw_energies` also writes the raw energies to a `.npz` beside each image, and `scripts/v2/rescale_energy_channels.py` rebuilds the energy channels from them without rerunning MD. With per-image scaling, a pixel value only says how strong a pair is compared with the same protein's strongest pairs. The two other schemes put every protein on one scale, so the same energy gives the same pixel value everywhere. For a pair's energy magnitude $m$ and two constants per channel, *clip* (the magnitude drawn at 255; stronger pairs are cut) and *scale*:
- `--scheme fixed` is linear, $255 \cdot \min(m, \text{clip})/\text{clip}$. Weak contacts stay dark, since most pairs are far below clip.
- `--scheme asinh` is $255 \cdot \operatorname{asinh}(\min(m, \text{clip})/\text{scale}) / \operatorname{asinh}(\text{clip}/\text{scale})$. It is close to linear below *scale* and logarithmic above it, so weak contacts get more of the 0–255 range and strong ones are compressed.
- `--scheme p99` rebuilds the current per-image scaling, as the control.

The constants are fitted on the training list: per channel, clip is the 99.9th percentile and scale the median of the non-zero magnitudes pooled over the training proteins. The constants are saved as `energy_scaling.json` in the image folder; training copies them into the checkpoint, and `query_similar_proteins.py` applies them to new queries. The two hydrophobicity maps use a fixed scale instead, so the same residue pair has the same value in every protein: $h$ is the pH 7 hydrophobicity index (Monera et al. 1995; Asp −55 … Phe 100, `HYDROPHOBICITY_LIST`) rescaled to [0, 1], and inside a contact each map is lifted to $0.25 + 0.75 \cdot v$, so a contact is never 0 (pixel values 64–255). The internal channel names for `--drop_channels` remain `distance` (upper B) and `hydrophobicity` (lower B).

Example Proteogram v2 (asymmetric):

<img src="assets/figures/d3kfda_.png" width="50%" alt="Example v2 proteogram (d3kfda_)">

### Proteogram v1: Distance, Hydrophobicity, and Charge Maps

The original Proteogram approach creates an NxN 3-channel image representation (where N is the residue length) by stacking three categories of residue-level information:

1. **Alpha-carbon backbone distances** - Pair-wise residue Cα distances (distogram)
2. **Hydrophobicity similarities** - Residue-residue hydrophobicity comparisons
3. **Charge similarities** - Residue-residue charge state comparisons

This representation captures both spatial similarity through distograms and physicochemical properties through hydrophobicity and charge maps. The resulting RGB image is inherently sequence-alignment independent and can be processed by standard computer vision models to generate embedding vectors for cosine-similarity-based search.

Example proteogram v1 (symmetric):

<img src="assets/figures/3KFD_A.jpg" width="50%" alt="Example of v1 proteogram for PDB 3KFD chain A">

## Getting started with Proteogram v2

This repo uses Python 3.11+.

### System Requirements

**Operating System**
- Ubuntu 22.04.5 LTS or 24.04 LTS

**GPU (required for MD simulations and recommended for training/inference):**
- NVIDIA GPU with CUDA 12 support (e.g. RTX 3090, A100, H100)
- NVIDIA driver ≥ 525.x (required for CUDA 12)
- NVIDIA Container Toolkit (for Docker GPU workflows)

**CPU and RAM:**
- x86-64 CPU (AVX2 recommended for PyTorch performance)
- Minimum 32 GB system RAM; 64 GB recommended for large proteogram datasets (with creation run in parallel)

**Software:**
- Python 3.11+
- CUDA Toolkit 12.x (non-Docker GPU workflows) - see below for Docker instructions
- `uv` package manager (see [installation instructions](https://docs.astral.sh/uv/getting-started/installation/))
- DSSP (`mkdssp`), for the Martini pipeline: `apt install dssp` or `conda install -c conda-forge dssp`. Without it the simulation still runs, but prints a warning and treats every residue as coil. The Docker images include it.

**MD simulation resource usage by protein length (atomistic)** (GPU-accelerated with an NVIDIA GeForce RTX 4090, Driver Version 535.288.01, CUDA Version 12.2, via OpenMM CUDA platform):

| Protein Length | Approx. Max RAM | Approx. Max GPU VRAM |
|----------------|---------|--------------|
| 50 residues   |    900 MB     |      800 MB        |
| 200 residues   |    1 GB     |      900 MB        |

**Atomistic vs. Martini CG timing**. Both columns are mean end-to-end wall-clock time (proteogram creation + embedding load + retrieval search); embedding load and retrieval are negligible relative to proteogram creation, so the atomistic MD-simulation times from the table above are used as an end-to-end proxy. Martini CG is averaged over 17–20 distinct proteins per size bucket:

| Protein Length | Atomistic (end-to-end) | Martini CG (end-to-end) | Approx. speedup |
|----------------|------------------------|-------------------------|-----------------|
| 50 residues    |          5 min         |     ~0.2 min (13 s)     |      ~23×       |
| 200 residues   |         53 min         |     ~0.4 min (26 s)     |     ~120×       |
| 500 residues   |           —            |     ~0.6 min (37 s)     |       —         |

> These times were measured in August 2026, before the Martini model changed (full `martini3001` topology, 2 ns production, position restraints), so current Martini times may differ.
>
> Martini CG runtime also scales far more gently with protein length (≈13 s → 37 s from 50 → 500 residues), whereas the atomistic path grows steeply (5 min → 53 min from 50 → 200 residues).

### Installing the package

This project uses [uv](https://docs.astral.sh/uv/) as the package manager. To install `uv`, follow the [installation instructions](https://docs.astral.sh/uv/getting-started/installation/).

#### Create a virtual environment

Create and activate a uv-managed virtual environment:
```bash
uv venv
source .venv/bin/activate  # On Unix/macOS
# or
.venv\Scripts\activate     # On Windows
```

#### GPU installation (CUDA 12)

For systems with NVIDIA GPUs, install with CUDA 12 support for accelerated MD simulations:
```bash
uv sync --extra cuda12
```

This uses the optional `cuda12` dependencies defined in `pyproject.toml` to install `openmm-cuda-12` and related CUDA packages.

> **Note:** Ensure you have compatible NVIDIA drivers and CUDA 12 toolkit installed. See the [OpenMM documentation](http://docs.openmm.org/latest/userguide/application/01_getting_started.html#installing-openmm) for GPU requirements.

#### CPU-only installation

For systems without a GPU or for development/testing on CPU (installs OpenMM with CPU-only support):
```bash
uv sync
```

#### [Optional] Extras

- `search`: FAISS, needed only for `measure_similarity_v2.py --faiss`
- `test`: pytest, for running the tests in `tests/`
- `notebook`: JupyterLab and nglview

`uv sync` removes extras that are not named, so list all you need in one command:
```bash
uv sync --extra cuda12 --extra search --extra test
```

#### [Optional] Adding dependencies

To add a package dependency:
```bash
uv add <packagename>
```

To add a development dependency:
```bash
uv add --dev <packagename>
```

### Set up configuration

Copy the example configuration file and edit it before running any pipeline step:
```bash
cp scripts/v2/config.example.yml scripts/v2/config.yml
```

All scripts read from `scripts/v2/config.yml`. The keys used at each pipeline step are listed below alongside the relevant step. A full reference is in `scripts/v2/config.example.yml`.

### Single protein inference demo

`query_similar_proteins.py`, a demo of the project inference workflow, takes a single PDB file, builds its v2 proteogram, embeds it with the trained model, and returns the top-K most similar proteins from a pre-computed corpus using cosine similarity.

This demo focuses on the **coarse-grained (CG) Martini** pipeline via `--cg_method martini`, which groups atoms into beads for substantially faster proteogram creation than the all-atom pipeline — the recommended path for interactive, single-protein inference. (Pass `--cg_method atomistic` to force the slower all-atom simulation instead.)

**Model and corpus files.** The demo needs a trained model and a matching file of corpus embeddings. `<model>.pt` and `<corpus_embeddings>.pkl` below are placeholders for their names.

> **Note:** Check the [latest release](https://github.com/datagato/proteogram/releases/latest) of this repository for the latest model and corpus embeddings files, and use the two from the same release together.

> **Match the query to the corpus.** Query Proteograms are made with the current pipeline, so the model and corpus embeddings should come from Proteograms made the same way. For comparable scores, use a model and embeddings built from current Proteograms.

**Prerequisites:**

1. A trained model, `<model>.pt`, set as `model_file` in `config.yml`. Download it from the latest release, or train your own with `train_batch.sh` (pipeline [Step 3](#step-3--train)).
2. The corpus embeddings, `<corpus_embeddings>.pkl`, made with that model and set as `embed_file` in `config.yml`. Download them from the latest release, or build your own with `create_corpus_embeddings.py` (see below).

**Building the corpus embeddings** (skip if using the released pickle). From `scripts/v2/`, run `create_corpus_embeddings.py` against the directory of corpus proteograms. Preprocessing (grid size, resize vs. pad, size cutoff) is read from the checkpoint's own metadata, so it always matches how the model was trained:
```bash
python ../utilities/create_corpus_embeddings.py \
  --model_file /path/to/<model>.pt \
  --embed_file /path/to/<corpus_embeddings>.pkl \
  --dirs /path/to/corpus/proteograms
```
The script prints the checkpoint's metadata and leaves out Proteograms larger than the model's size cutoff (`max_image_size`), so the file can hold fewer embeddings than there are images.

**Add the following to `scripts/v2/config.yml`** if not already present:
```yaml
model_file: /path/to/<model>.pt
embed_file: /path/to/<corpus_embeddings>.pkl
top_k: 5
cg_method: martini  # coarse-grained Martini pipeline for query proteogram creation
proteograms_for_sim_dir: /path/to/corpus/proteogram/images  # optional: parent or root dir containing corpus .png/.jpg files (searched recursively)
```

> **Note:** `proteograms_for_sim_dir` is optional (allows the retrieval of the actual images themselves to build a composite image with query and targets). Set it to any directory that contains (or recursively contains) the corpus proteogram `.png` files (`.jpg` is also accepted, for corpora built before png became the default). Without it, the side-by-side result image will show only the query proteogram, since the matching corpus images cannot be located on disk.


**Run from the `scripts/v2/` folder:**
```bash
cd scripts/v2
python query_similar_proteins.py \
  --pdb_file /path/to/myprotein.pdb \
  --chain_id A \
  --cg_method martini \
  --output_dir /path/to/results \
  --top_k 5
```

Arguments:
- `--pdb_file / -p`: Path to the query PDB file (required)
- `--chain_id / -c`: Chain ID to extract, e.g. `A` (required)
- `--cg_method`: `martini` (fast, coarse-grained; recommended) or `atomistic` (slow, all-atom). Defaults to `cg_method` in `config.yml`, or atomistic if unset
- `--no_position_restraints`: Martini only: create the query without backbone position restraints during equilibration. Use it when the corpus Proteograms were made without them, which includes all made before December 30, 2026
- `--output_dir / -o`: Directory to save the query proteogram PNG and result images (default: current directory)
- `--top_k / -k`: Number of top results to return (default: `top_k` from `config.yml`)
- `--model_file` / `--embed_file`: Override the model checkpoint / corpus embeddings from `config.yml`
- `--annot_file`: Optional SCOPe label file (`scope_eval_set_labels.tsv` format) — when provided and the query is present in it, prints a class/fold/superfamily/family agreement report for the top-K results

> **Note:** The `--annot_file` label file is `scope_eval_set_labels.tsv`, which is generated by `evaluate_methods_v2.py` (pipeline [Step 4](#step-4--search-and-evaluate), in each eval run folder) — run that at least once to produce it. It has columns `pdb_id_chain`, `proteogram_file`, `class`, `fold`, `superfamily`, `family`. This is **not** the annotation lookup produced by `create_scope_annotation_file.py` (which holds GO terms and has different columns); that file will not work here.

> The query preprocessing (grid size, resize vs. pad, and the accepted chain-length cutoff) is read from the checkpoint metadata so the query is prepared exactly as the model was trained; the flags above are only needed to override that for legacy checkpoints.

**Output:**
- The query proteogram saved as `<pdb_basename>.png` in `--output_dir`
- A ranked list of top-K similar proteins with cosine similarity scores printed to the console
- A side-by-side result image saved to `<output_dir>/search_results/`
- A per-step performance report (timings), plus the optional structural agreement report when `--annot_file` is given


### v2 End-to-End Train and Eval Pipeline

This reproduces the paper's benchmark. It builds Proteograms for SCOPe 2.08 and makes the held-out split. It then runs GTalign, US-align and Foldseek on the evaluation corpus, trains five seeds of the model, and evaluates retrieval and GO transfer.

Steps 1–2 run Python scripts directly. Steps 3–6 use the batch scripts in `scripts/v2/`. These scripts take their paths from [batch_common.sh](scripts/v2/batch_common.sh) and [eval_config.yml](scripts/v2/eval_config.yml), not from `config.yml`. Each skips work that is already done, so an interrupted run can simply be restarted.

**Inputs**, under `scripts/data/`:
- the SCOPe 2.08 domain structures (`pdbstyle-2.08/`);
- the SCOPe `dir.cla`, `dir.des` and `dir.hie` files;
- `go/go-basic.obo` and `go/goslim_generic.obo`;
- a list of domain IDs to include. We used CD-HIT clusters at 40% sequence identity.

Run everything from `scripts/v2/`. The commands use the same names as `batch_common.sh`:
```bash
cd scripts/v2
DATA=../data/cdhits_protein_lists/scope2.08_all_40_pdb_filtered_cg   # every output goes here
SPLIT=level-superfamily_holdout-family_seed0_max_image_size500_clean_blast0.001_eval_min_train20_ood-superfamily0.3
TSV=../data/annot_files/ProteogramData_RCSB_PDBe_AnnotationsLookup_scope2.08_all_40_pdb_filtered_cg_Chains-2.tsv
```
To use another folder or other split settings, change `DATA`, `SPLIT` and `TSV` in `batch_common.sh` and the paths in `eval_config.yml`.

---

#### Step 1 — Create Proteograms and the annotation file

`create_v2_proteograms.py` reads its paths from `config.yml`:
```yaml
scope_structures_dir: ../data/pdbstyle-2.08/
all_proteograms_dir:  ../data/cdhits_protein_lists/scope2.08_all_40_pdb_filtered_cg/proteograms_v2
cg_method: martini              # coarse-grained (recommended); null for the all-atom path
limit_file: /path/to/domain_ids.lst   # one SCOPe ID per line; null for every structure
```
```bash
python create_v2_proteograms.py --sequence_len_upper_cutoff 10000
```
- **Size limit:** the upper cutoff is lifted here because the split in Step 2 applies the size limit (500 residues).
- **Run time:** each protein goes through a full MD run (minimization, equilibration, production), one structure at a time. To run several at once, use `create_proteograms_batch.sh`. It splits the id list into `N` parts and runs one process per part on the same GPU. It also resumes where it stopped and lists the ids still missing at the end:
  ```bash
  IDS=/path/to/domain_ids.lst OUT=$DATA/proteograms_v2 N=16 bash create_proteograms_batch.sh
  ```
  Without `IDS`, it takes the split's eligible pool (13,149 domains), which is the list to use when Proteograms are recreated for an existing split. It saves the raw energies (`RAW=1`) for [energy rescaling](#scripts-reference) by default.
- **Image format:** images are written as lossless PNG. Keep that default: JPEG blurs the differences between channels.
- **Other flags** are listed in the [Scripts reference](#scripts-reference).

The annotation file `$TSV` holds each domain's SCOPe labels and GO terms. Create it with `create_scope_annotation_file.py`, which reads its paths from `config.yml`:
- `annot_file`, `fasta_style_file`, `limit_file`, `scope_structures_dir`;
- `scope_cla_file`, `scope_des_file`, `scope_hie_file`;
- `go_obo_file`, `goslim_obo_file`.

#### Step 2 — Make the held-out split and run the aligners

`create_heldout_family_list.py` holds out whole families for validation and test, and about 30% of the eligible superfamilies as novel superfamilies. BLAST then removes any held-out protein that matches the training set (E ≤ 0.001); this needs `blastp` ([BLAST+](https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Web&PAGE_TYPE=BlastDocs&DOC_TYPE=Download)) on your `PATH`, or its location in `--blastp`. It writes the train, validation and test lists, the evaluation corpus (1,707 domains) and the query-type table to `$DATA`.
```bash
python ../utilities/create_heldout_family_list.py --clean_split --ood_level superfamily \
  -d $DATA/proteograms_v2 -t $TSV --level superfamily --max_image_size 500 \
  --min_train_per_class 5,10,20 --seed 0   # training uses the min_train20 list
```

Next, run the structure aligners all-vs-all on the corpus's structures. These baseline results do not depend on the model, so this is done once. Install [GTalign](https://github.com/minmarg/gtalign_alpha/releases), [US-align](https://github.com/pylelab/USalign) and [Foldseek](https://github.com/steineggerlab/foldseek/releases), and put them on your `PATH`. Write the outputs to the paths in `eval_config.yml`:
```bash
CORPUS=$DATA/heldout_family_eval_corpus_list_$SPLIT
python ../utilities/copy_structures_by_prefix.py --prefix_file $CORPUS.lst \
  --src_dir ../data/pdbstyle-2.08/ --dst_dir ${CORPUS}_structures/

gtalign --qrs=${CORPUS}_structures/ --rfs=${CORPUS}_structures/ -s 0.0 \
  -o $DATA/gtalign_out_heldout_family_eval_corpus_list_$SPLIT

ls -1 ${CORPUS}_structures/ > ${CORPUS}_structures_for_usalign.lst
USalign -mol prot -outfmt 2 -dir ${CORPUS}_structures/ ${CORPUS}_structures_for_usalign.lst \
  > $DATA/usalign_out_on_heldout_family_eval_corpus_list_${SPLIT}_structures.tsv

foldseek easy-search ${CORPUS}_structures/ ${CORPUS}_structures/ \
  $DATA/foldseek_out_heldout_family_eval_corpus_list_$SPLIT.tsv $DATA/tmp_foldseek/ \
  --format-output "query,target,qtmscore" --alignment-type 1 --exhaustive-search 1 \
  -e inf --max-seqs 10000      # add --gpu 1 on a GPU
```
The Foldseek flags make it a true all-vs-all, TM-align based search:
- `--format-output "query,target,qtmscore"` outputs the TM-score normalized by the query, the counterpart of US-align's TM1.
- `--alignment-type 1` uses TM-align. The default 3Di mode can give near-zero scores for distant pairs.
- `--exhaustive-search 1`, `-e inf` and `--max-seqs 10000` turn off the prefilter, the E-value cutoff and the cap on hits.

#### Step 3 — Train

[configs.sh](scripts/v2/configs.sh) names the candidate configurations. Settings shared by all of them:
- ResNet18 with fold and class auxiliary heads;
- cross-entropy at the superfamily level with label smoothing 0.1;
- early stopping on validation remote-superfamily capped P@10.

A `-scratch` suffix (e.g. `resize500-scratch`) trains from random initialization instead of ImageNet weights, and `-cnn` trains the from-scratch ConvNet control. A final `-p99`, `-fixed` or `-asinh` (e.g. `resize500-scratch-asinh`) trains on images rescaled with that scheme, which `rescale_energy_channels.py` must first write to `$DATA/proteograms_v2_<scheme>`. The evaluation, explanation and ablation scripts pick the same images from the name.

> **Note:** Experiments are still running, so the final reported model is not settled. The commands below use `resize500-scratch` for now; [docs/explain_similarity_maps.md](docs/explain_similarity_maps.md) uses `resize500-scratch-asinh` (the same configuration with asinh energy scaling).

To reproduce the reported model, train it with five seeds:
```bash
CONFIG=resize500-scratch SEEDS="0 1 2 3 4" nohup bash train_batch.sh > train_logs/resize500-scratch.log 2>&1 &
```
Each seed takes about 40 min on one RTX 4090. Each seed writes a log to `train_logs/`, and the script adds a row per seed to `train_logs/resize500-scratch_summary.tsv`. Models are saved in `$DATA` with their preprocessing recorded in the checkpoint.

To repeat the model selection instead, run `confirm_configs.sh`. It trains `resize500`, `resize352` and `pad500`, each with and without ImageNet weights (5 seeds each), and ranks them on the validation set only, by mean remote-superfamily capped P@10 per superfamily. Set `CONFIGS` to compare others. Test data is not used.
```bash
nohup bash confirm_configs.sh > train_logs/confirm_configs.log 2>&1 &
SUMMARY_ONLY=1 bash confirm_configs.sh      # comparison table -> train_logs/confirm_configs.tsv
```

#### Step 4 — Search and evaluate

Evaluate every finished seed with `eval_batch.sh`:
```bash
TAG=resize500-scratch BOOTSTRAP=1 GO=1 nohup bash eval_batch.sh > eval_logs/eval_resize500-scratch.log 2>&1 &
```
For each seed, it does the following in `$DATA/evaluation/model_runs/resize500-scratch_seed<s>/`:
1. Copies the corpus's Proteograms into their own folder, the first time only.
2. Writes a `config.yml` for that model.
3. Embeds and searches the corpus (`measure_similarity_v2.py`) and writes `embeddings.pkl`.
4. Scores retrieval for the Proteogram model and the three aligners (`evaluate_methods_v2.py`). Results go to `eval/eval_<time>_superfamily_k10/`.

The two options add:
- `BOOTSTRAP=1`: paired bootstrap confidence intervals and Wilcoxon tests against each aligner.
- `GO=1`: GO-term transfer (`evaluate_go_v2.py`), written to `go/`.

The evaluation writes `scope_eval_set_labels.tsv`, which is the `--annot_file` for the [inference demo](#single-protein-inference-demo).

#### Step 5 — Explanations and channel ablation (optional)

`explain_batch.sh` splits a model's similarity scores over pairs of image regions and checks them against US-align. Step 1 selects query–target pairs by stratum, and step 2 explains each pair:
```bash
CONFIG=resize500-scratch SEED=2 USALIGN=$(command -v USalign) nohup bash explain_batch.sh \
  > eval_logs/explain_resize500-scratch_seed2.log 2>&1 &
```
Output goes to `$DATA/evaluation/explain_runs/`. The header of [explain_batch.sh](scripts/v2/explain_batch.sh) shows how to explain only selected case studies, and [docs/explain_similarity_maps.md](docs/explain_similarity_maps.md) describes the method and how to read the results.

The channel ablation retrains the model with each channel blanked: the six channels, then all four energies and both hydrophobicity channels as groups. That is 40 runs. `ablation_eval.sh` then evaluates them and draws the figures in `$DATA/evaluation/ablation_runs/`:
```bash
CONFIG=resize500-scratch nohup bash ablation_train.sh > train_logs/ablation.log 2>&1 &
CONFIG=resize500-scratch bash ablation_eval.sh
```

#### Step 6 — Corpus embeddings for inference

`eval_batch.sh` already embeds the evaluation corpus. To embed a different set of Proteograms for the [inference demo](#single-protein-inference-demo), use `create_corpus_embeddings.py`. It reads the grid size, resize mode and size cutoff from the checkpoint:
```bash
python ../utilities/create_corpus_embeddings.py --model_file /path/to/model.pt \
  --embed_file /path/to/corpus_embeddings.pkl --dirs /path/to/proteograms
```

**Running the steps by hand:** each batch script prints the Python commands it runs. Use `DRY_RUN=1` with the training scripts, or read the command at the top of each log. The [Scripts reference](#scripts-reference) lists every script's `config.yml` keys and flags, for example for running `measure_similarity_v2.py` with FAISS ([docs/faiss_search.md](docs/faiss_search.md)).

### Running an MD simulation (without creating a Proteogram)

Each MD engine can be run on its own — outside proteogram creation — to run a molecular dynamics simulation and compute the residue-residue interaction energy matrices (Van der Waals and electrostatics) directly. There are two engines: `MartiniNonBondedForceModel` (coarse-grained Martini; the fast, recommended path) and `AtomisticNonBondedForceModel` (all-atom). Both share the same `run_full_pipeline()` interface and return the same set of NxN matrices.

**Coarse-grained (Martini):**

```python
from proteogram.v2 import MartiniNonBondedForceModel

model = MartiniNonBondedForceModel(
    pdb_path='protein.pdb',
    temperature=310.15,   # Kelvin (37 °C, physiological)
    timestep=10.0,        # femtoseconds (CG allows a larger timestep than all-atom)
    use_gpu=False,
    output_dir='output',
)

# Full CG MD pipeline. Returns 5 NxN matrices:
# vdw attractive/repulsive, es attractive/repulsive, and frame-averaged Cα distances
# (the distances are returned but are not part of the Proteogram image).
vdw_attractive, vdw_repulsive, es_attractive, es_repulsive, dist_avg = model.run_full_pipeline(
    npt_steps=25000,            # NPT equilibration (25,000 steps ≈ 250 ps)
    nvt_steps=25000,            # NVT equilibration (25,000 steps ≈ 250 ps)
    production_steps=100000,    # production run (100,000 steps = 2 ns at 20 fs/step)
    energy_calc_interval=5000,  # steps between energy-snapshot frames
    return_simulated_pdb=False,
    debug=True,
)

print('VdW attractive matrix shape:', vdw_attractive.shape)
print('Electrostatic repulsive matrix shape:', es_repulsive.shape)

model.cleanup_all_resources()
```

> The Martini engine works in explicit solvent on a coarse-grained bead representation, so it runs markedly faster than the all-atom engine. `subtract_solvent_energies` is accepted for API compatibility but is a no-op for CG.

**All-atom (atomistic):**

To run the full-resolution all-atom simulation instead, swap in `AtomisticNonBondedForceModel`. Its constructor also takes `pressure` (atm) and `padding` (nm, water-box padding), uses a smaller `timestep` (2.0 fs), and its `run_full_pipeline()` honors `subtract_solvent_energies=True`. It returns the same 5 matrices and is cleaned up with `model.cleanup()`.

```python
from proteogram.v2 import AtomisticNonBondedForceModel

model = AtomisticNonBondedForceModel(
    pdb_path='protein.pdb',
    temperature=311.75,   # Kelvin
    pressure=1.0,         # atmospheres
    padding=1.0,          # nanometers (water box padding around protein)
    timestep=2.0,         # femtoseconds
    use_gpu=False,
    output_dir='output',
)

vdw_attractive, vdw_repulsive, es_attractive, es_repulsive, dist_avg = model.run_full_pipeline(
    npt_steps=50000,            # NPT equilibration (50,000 steps ≈ 100 ps)
    nvt_steps=50000,            # NVT equilibration (50,000 steps ≈ 100 ps)
    production_steps=500000,    # production run (500,000 steps ≈ 1 ns at 2 fs/step)
    energy_calc_interval=10000, # steps between energy snapshots
    return_simulated_pdb=False,
    subtract_solvent_energies=True,
    debug=True,
)

model.cleanup()
```

For detailed information on the MD simulation methodology, force calculations, and energy validation, see the [Martini MD Simulation Methodology](docs/martini_md_simulation_methodology.md) (coarse-grained) and the [Atomistic MD Simulation Methodology](docs/atomistic_md_simulation_methodology.md) (all-atom).

## Scripts reference

Scripts are organized into three subfolders under `scripts/`:

- `scripts/v2/` — Proteogram v2 pipeline (MD-based, recommended)
- `scripts/v1/` — Proteogram v1 pipeline (distance/hydrophobicity/charge maps)
- `scripts/utilities/` — Data preparation utilities

The `v1` and `v2` subfolders have their own `config.yml` (copy from the corresponding `config.example.yml`). The following table lists all scripts, their purpose, and the configuration variables or command-line arguments they use. It is recommended to have the main `data` folder directly under the `scripts` folder for common access.

### `scripts/v2/`

| Script | Purpose | Config Variables (`config.yml`) | Command-Line Arguments |
|--------|---------|--------------------------------|------------------------|
| `v2/create_v2_proteograms.py` | Create proteograms using MD-based nonbonded energy calculations and the hydrophobicity difference and mean maps. `cg_method: martini` selects the fast coarse-grained path; null/empty uses the all-atom path. Note: `calpha_atom_distance_cutoff=10` Å is **hard-coded** in the script (not config/CLI) | `limit_file`, `scope_structures_dir`, `all_proteograms_dir`, `cg_method` | `--limit_file`, `--structures_dir`, `--output_dir`, `--cg_method` (override `config.yml`), `--production_ns` (Martini only, default 2), `--no_elastic_network` (Martini only), `--no_position_restraints` (Martini only), `--overwrite`, `--verbose`, `--debug`, `--memory-efficient`, `--save_simulated_pdb`, `--sequence_len_lower_cutoff` (default 20), `--sequence_len_upper_cutoff` (default 200), `--image-format {png,jpg}` (**default png**, lossless; `jpg` only to reproduce pre-switch datasets), `--save_raw_energies` (raw energy `.npz` beside each image) |
| `v2/create_proteograms_batch.sh` | Run `N` `create_v2_proteograms.py` processes in parallel on one GPU, each on a share of the ids (default: the split's eligible pool). Resumes: ids with an image in `OUT` are skipped. Logs, the id lists for each process and `missing.lst` go in `proteogram_logs/<OUT name>/` | `config.yml` is read but its paths are overridden | env: `OUT` (default `$DATA/proteograms_v2_md`), `N` (16), `IDS`, `LIMIT`, `RAW` (1 = `--save_raw_energies`), `STRUCTURES`, `CG_METHOD` (martini), `PROD_NS` (2), `EN` (1; 0 = `--no_elastic_network`), `POSRES` (1; 0 = `--no_position_restraints`), `LOGS`, `DRY_RUN` |
| `v2/rescale_energy_channels.py` | Rebuild the four energy channels of existing Proteograms from their raw-energy `.npz` files with another scaling (`p99` per image, as generated; `fixed` or `asinh` on one corpus-wide scale), copying the hydrophobicity channels. Writes `energy_scaling.json` into `--out_dir`, which the trainer stores in the checkpoint. Train on the result with `IMAGES=<out_dir>` (the corpus copy follows `IMAGES`) | None | `--src_dir`, `--out_dir`, `--scheme {p99,minmax,fixed,asinh}`, `--fit_list` (training ids) or `--constants`, `--clip_pct` (99.9), `--scale_pct` (50), `--npz_dir`, `--ids`, `--limit`, `--workers`, `--overwrite` |
| `v2/query_similar_proteins.py` | Create a proteogram for a single query PDB and find the top-K most similar proteins from a pre-computed corpus | `top_k`, `model_file`, `embed_file`, `cg_method`, `proteograms_for_sim_dir` (optional — parent or root directory containing corpus `.png`/`.jpg` files, searched recursively, needed for result image) | `--pdb_file/-p`, `--chain_id/-c`, `--cg_method` (`martini`\|`atomistic`), `--no_position_restraints`, `--output_dir/-o`, `--top_k/-k`, `--model_file`, `--embed_file`, `--annot_file` (optional agreement report), `--target_size`, `--resize/--no-resize`, `--sequence_len_lower_cutoff`, `--sequence_len_upper_cutoff`. Preprocessing (grid/resize/cutoff) defaults to the checkpoint meta |
| `v2/measure_similarity_v2.py` | Batch similarity search across all proteograms. Brute-force cosine by default; `--faiss` switches to an ANN index (see [docs/faiss_search.md](docs/faiss_search.md)) | `top_k`, `model_file`, `embed_file`, `proteogram_sim_results`, `proteograms_for_sim_dir`, `search_images_dir`, `scope_cla_file` (with `--exclude_classes`) | `--config`, `--exclude_classes/-x`, `--overwrite`, `--embed/--no-embed`, `--faiss`, `--faiss_top_k`, `--faiss_pq`, `--faiss_index_file` |
| `v2/train_multiple_models_randomized_eval.py` | **Current trainer.** Train ResNet18/ConvNet/ViT-B/16 with a reproducible seeded train/val/**test** split from a single directory; writes a self-describing checkpoint (grid/resize/cutoff in `meta`). Supports classification (`ce`/`focal`) and retrieval (`triplet_hierarchy`) losses | `training_data_dir`, `model_file_prefix`, `num_epochs`, `learning_rate` | `--data_dir/-d`, `--model/-m` (`cnn`\|`resnet18`\|`vit`), `--epochs/-e`, `--batch_size/-b`, `--lr/-l`, `--pretrained/--no-pretrained`, `--seed`, `--max_image_size`, `--input_size`, `--resize`, `--level`, `--min_class_size`, `--loss` (`ce`\|`focal`\|`triplet_hierarchy`), `--patience`, `--val_size`, `--test_size`, `--save_test_list/--no-save_test_list`, `--save_train_list`, `--train_list`, `--val_list`, `--test_list`, `--early_stop_metric` (`val_loss`\|`remote_superfamily`), `--early_stop_k`, `--label_smoothing`, `--sampling` (`natural`\|`balanced`), `--aux_heads`, `--aux_weights`, `--drop_channels`, `--vit_unfrozen_blocks`, `--exclude_classes/-x`, `--tsv_file/-t`, `--overwrite/-o`, `--verbose/-v` (plus `--triplet_*`, `--focal_gamma`, `--embed_dim` for the respective losses) |
| `v2/evaluate_methods_v2.py` | Evaluate proteogram approach vs GTalign, USalign, and Foldseek | `top_k`, `scope_level`, `scope_eval_set`, `proteogram_sim_results`, `gtalign_results_dir`, `usalign_results`, `foldseek_results` (optional), `search_images_dir`, `eval_output_dir` (optional), `scope_cla_file`, `scope_des_file`, `scope_hie_file` | `--config`, `--out_dir`, `--train_list`, `--query_types`, `--remote_depth`, `--exclude_classes/-x`, `--bootstrap`, `--n_boot` (default 10000), `--boot_seed` (default 0) |
| `v2/evaluate_go_v2.py` | Evaluate GO-term retrieval and neighbor-based GO prediction for Proteogram and the aligners | As `evaluate_methods_v2.py`, plus `annot_file`, `embed_file`, `go_obo_file` | `--config`, `--annot_file`, `--go_source` (`uniprot`\|`pdbe`), `--evidence`, `--k`, `--methods`, `--knn_weight`, `--no_embedding`, `--exclude_classes/-x`, `--bootstrap`, `--out_dir` and others (see `--help`) |
| `v2/create_scope_annotation_file.py` | Generate an annotation lookup file (SCOPe pipeline) from SCOPe-named structures, with GO terms | `limit_file`, `scope_structures_dir`, `annot_file`, `fasta_style_file`, `scope_cla_file`, `scope_des_file`, `scope_hie_file`, `go_obo_file`, `goslim_obo_file` | None |
| `v2/create_pdb_annotation_file.py` | Generate an annotation lookup file (PDB pipeline, no SCOPe) from per-chain monomer PDBs, with GO terms | `pdb_monomers_dir`, `annot_file`, `fasta_style_file`, `limit_file`, `go_obo_file`, `goslim_obo_file` | None |
| `v2/train_batch.sh`, `v2/confirm_configs.sh` | Train a named configuration ([configs.sh](scripts/v2/configs.sh)) for several seeds; run and rank the confirmation round on validation | None (paths in `batch_common.sh`) | Environment: `CONFIG`, `SEEDS`, `DROP`, `TAG`, `IMAGES`, `EXTRA_ARGS`, `DRY_RUN`, `FORCE`, `SUMMARY_ONLY`; `CONFIGS` for the confirmation round (see each script's header) |
| `v2/eval_batch.sh` | Search, retrieval eval and optional GO eval of every seed of a trained configuration, into `evaluation/model_runs/<TAG>_seed<s>/` | None (`eval_config.yml`, `batch_common.sh`) | Environment: `TAG`, `SEEDS`, `BOOTSTRAP`, `GO`, `FORCE` |
| `v2/explain_batch.sh`, `v2/ablation_train.sh`, `v2/ablation_eval.sh` | Similarity-map explanations for one model; channel ablation training and evaluation | None (`eval_config.yml`, `batch_common.sh`) | Environment: `CONFIG`, `SEED`, `USALIGN`, `PAIRS_FILE`, `CHANNELS` and others (see each script's header) |
| `v2/select_explain_pairs.py`, `v2/explain_similarity_maps.py` | The two steps of `explain_batch.sh`: choose query–target pairs from an eval run, then map each pair's similarity onto regions and residues (see [docs/explain_similarity_maps.md](docs/explain_similarity_maps.md)) | `all_proteograms_dir`; also `scope_structures_dir`, `annot_file` for the maps | `--model_file`, `--eval_dir`, `--out_dir`, `--n`; `--model_file`, `--pair` or `--pairs_file`, `--display_map`, `--usalign`, `--channels`, `--faithfulness`, `--out_dir` and others (see `--help`) |
| `v2/plot_ablation.py` | Ablation figures and table (run by `ablation_eval.sh`) | None | `--index`, `--out_dir`, `--subsets`, `--metrics` |
| `v2/tune_min_train20.sh` | The earlier hyperparameter search that produced the candidate configurations | None | Environment: `RUNS`, `DRY_RUN`, `FORCE`, `SUMMARY_ONLY`, `LOG_DIR`, `TOP_N` |
| `v2/extract_martini3_pair_table.py` | Print the Martini 3 pair tables in `proteogram/common/constants.py` from `martini_v3.0.0.itp` | None | path to the `.itp` file (positional) |

### `scripts/v1/`

| Script | Purpose | Config Variables (`config.yml`) | Command-Line Arguments |
|--------|---------|--------------------------------|------------------------|
| `v1/create_proteograms.py` | Create proteograms using distances, hydrophobicity deltas, and charge maps | `scope_structures_dir`, `eval_proteograms_dir`, `limit_file` | None |
| `v1/measure_similarity_single_domain.py` | Search a single structure against a proteogram database (query path hardcoded in script) | `top_k`, `model_file`, `embed_file`, `embed_file_exists`, `proteogram_sim_results`, `proteograms_dir_single_search` | None |
| `v1/measure_similarity.py` | Batch similarity search across all proteograms | `top_k`, `model_file`, `embed_file`, `proteogram_sim_results`, `proteograms_for_sim_dir`, `search_images_dir` | None |
| `v1/evaluate_methods.py` | Evaluate proteogram approach vs GTalign and USalign | `top_k`, `scope_eval_set`, `proteogram_sim_results`, `gtalign_results_dir`, `usalign_results`, `search_images_dir`, `save_bad_searches_dir`, `save_good_searches_dir`, `scope_cla_file`, `scope_des_file`, `scope_hie_file` | None |
| `v1/make_training_and_eval_data.py` | Create training/validation datasets with SCOPe annotations | `scope_eval_set`, `scope_structures_dir`, `scope_cla_file`, `scope_des_file`, `scope_hie_file`, `training_structures_dir`, `training_proteograms_dir`, `eval_structures_dir`, `eval_proteograms_dir`, `label_df_out` | None |
| `v1/make_training_data_exclude_eval.py` | Create training data excluding evaluation set proteins | `scope_eval_set`, `scope_structures_dir`, `scope_cla_file`, `scope_des_file`, `scope_hie_file`, `training_structures_dir`, `training_proteograms_dir`, `eval_structures_dir`, `eval_proteograms_dir`, `label_df_out`, `scope_level` | None |

### `scripts/utilities/`

| Script | Purpose | Config Variables | Command-Line Arguments |
|--------|---------|-----------------|------------------------|
| `utilities/create_corpus_embeddings.py` | Embed all proteograms found recursively across one or more directories into a single portable `{filename: embedding}` corpus pickle; preprocessing is read from the checkpoint meta | None | `--model_file/-m`, `--embed_file/-e`, `--dirs/-d` (one or more), `--target_size`, `--resize/--no-resize`, `--max_image_size` (last three override legacy checkpoints without meta), `--output_corpus_list` |
| `utilities/create_heldout_family_list.py` | Held-out split: families held out for validation and test, a share of superfamilies held out as novel, BLAST screen against training; writes the train/val/test lists, evaluation corpus and query types | None | `--data_dir/-d`, `--tsv_file/-t`, `--level`, `--max_image_size`, `--clean_split`, `--ood_level`, `--ood_frac`, `--min_train_per_class`, `--blast_evalue`, `--seed`, `--out_dir/-o` (see the script's docstring) |
| `utilities/create_ablation_proteograms.py` | Create per-channel ablation image sets (each of the 6 channel/triangle combinations isolated, others set to the dataset mean) for interpretability studies. **PNG in and PNG out** — matches `create_v2_proteograms.py`'s default output format, since JPEG chroma subsampling erases much of the difference between the channels being compared | None | `input_dir` (positional), `output_dir` (positional) |
| `utilities/select_case_studies.py` | Pick case-study pairs from an `explain_batch.sh` run, where Proteogram does well and where it does poorly | `scope_structures_dir` | `--run_dir`, `--pairs_dir`, `--n`, `--max_rank`, `--max_per_target`, `--poor_max_tm`, `--usalign`, `--structures_dir`, `--config`, `--out_dir` |
| `utilities/benchmark_retrieval.py` | Time end-to-end search against protein length for Proteogram and, optionally, Foldseek, US-align and GTalign | Uses `query_similar_proteins.py`'s | `--tsv_file`, `--pdb_dir`, `--cg_method`, `--bench_foldseek`, `--bench_usalign`, `--bench_gtalign`, `--corpus_structures_dir`, `--dry_run`, `--resume` and others (see `--help`) |
| `utilities/benchmark_plot_utils.py` | Replot a saved `benchmark_retrieval.py` CSV | None | results CSV (positional), `--out_plot`, `--title`, `--linear` |
| `utilities/convert2fasta.sh` | Convert a folder of structures to one FASTA file with `pdb2fasta` | None (hardcoded paths in script) | None |
| `utilities/split_pdb_into_chains.py` | Split downloaded PDB files into per-chain monomer files (`{PDBID}_{CHAIN}.pdb`) | `pdb_download_dir`, `pdb_monomers_dir` | None |
| `utilities/download_pdb_before_date.py` | Download all RCSB PDB structures deposited before a given date | None | `--before` (YYYY-MM-DD, required), `--output-dir` (required), `--format` (`pdb`\|`cif`), `--workers`, `--ids-file` |
| `utilities/copy_structures.py` | Copy structure files filtered by amino acid length | None (hardcoded paths in script) | None |
| `utilities/copy_structures_by_prefix.py` | Copy structure files matching a prefix list from a source to destination directory | None | `--prefix_file/-p`, `--src_dir/-s`, `--dst_dir/-d`, `--overwrite/-o` |
| `utilities/find_structures_in_scope.py` | Find PDB structures present in the SCOPe 2.08 database | None (hardcoded paths in script) | None |
| `utilities/get_structures_scope20840_list.py` | Download and parse PDB structures by chain from SCOPe 2.08 | None (hardcoded paths in script) | None |

> **Note:** Scripts with "None (hardcoded paths in script)" require editing the script directly to set file paths. See `config.example.yml` in the relevant subfolder for descriptions of all configuration variables.

## References

1. **GTalign** - Margelevicius, M. (2024). GTalign: High-performance protein structure alignment, superposition, and search. *Nature Communications*, 15, 1261. https://doi.org/10.1038/s41467-024-45653-4

2. **US-align** - Zhang, C., Shine, M., Pyle, A.M., & Zhang, Y. (2022). US-align: universal structure alignments of proteins, nucleic acids, and macromolecular complexes. *Nature Methods*, 19, 1109–1115. https://doi.org/10.1038/s41592-022-01585-1

3. **SCOPe 2.08** - Chandonia, J.M., Fox, N.K., & Brenner, S.E. (2017). SCOPe: Manual curation and artifact removal in the Structural Classification of Proteins - extended database. *Journal of Molecular Biology*, 429(3), 348-355. https://doi.org/10.1016/j.jmb.2016.11.023

4. **OpenMM** - Eastman, P., Swails, J., Chodera, J.D., McGibbon, R.T., Zhao, Y., Beauchamp, K.A., Wang, L.P., Simmonett, A.C., Harrigan, M.P., Stern, C.D., Wiewiora, R.P., Brooks, B.R., & Pande, V.S. (2017). OpenMM 7: Rapid development of high performance algorithms for molecular dynamics. *PLOS Computational Biology*, 13(7), e1005659. https://doi.org/10.1371/journal.pcbi.1005659

5. **AMBER ff19SB** - Tian, C., Kasavajhala, K., Belfon, K.A.A., Raguette, L., Huang, H., Migues, A.N., Bickel, J., Wang, Y., Pincay, J., Wu, Q., & Simmerling, C. (2020). ff19SB: Amino-Acid-Specific Protein Backbone Parameters Trained against Quantum Mechanics Energy Surfaces in Solution. *Journal of Chemical Theory and Computation*, 16(1), 528-552. https://doi.org/10.1021/acs.jctc.9b00591

6. **Foldseek** - van Kempen, M., Kim, S.S., Tumescheit, C., Mirdita, M., Lee, J., Gilchrist, C.L.M., Söding, J., & Steinegger, M. (2024). Fast and accurate protein structure search with Foldseek. *Nature Biotechnology*, 42, 243–246. https://doi.org/10.1038/s41587-023-01773-0

7. **ResNet** - He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770-778. https://doi.org/10.1109/CVPR.2016.90

8. **Martini 3** - Souza, P.C.T., Alessandri, R., Barnoud, J., Thallmair, S., Faustino, I., Grünewald, F., Patmanidis, I., Abdizadeh, H., Bruininks, B.M.H., Wassenaar, T.A., Kroon, P.C., Melcr, J., Nieto, V., Corradi, V., Khan, H.M., Domański, J., Javanainen, M., Martinez-Seara, H., Reuter, N., Best, R.B., Vattulainen, I., Monticelli, L., Periole, X., Tieleman, D.P., de Vries, A.H., & Marrink, S.J. (2021). Martini 3: a general purpose force field for coarse-grained molecular dynamics. *Nature Methods*, 18(4), 382–388. https://doi.org/10.1038/s41592-021-01098-3

# Docker Guide (uv based)

This repo is dockerized to run scripts under `/scripts` (e.g. measure_similarity.py, create_proteograms.py etc.)

## CPU vs GPU containers (important)

Docker images do **not** automatically get GPU access at build time.
GPU access is assigned **when you run the container**.

- Use a CPU image/container for CPU workflows.
- Use a GPU-capable image/container for GPU workflows.
- Start the GPU container with `--gpus ...` (or the equivalent in Compose/Kubernetes).

Also note: `--platform` (for example `linux/amd64` or `linux/arm64`) controls CPU architecture, **not** whether GPU is attached.

## Prerequisites
- Docker installed
- `uv.lock` present in repo root (recommended for reproducible builds)
- For GPU containers: NVIDIA driver + NVIDIA Container Toolkit installed on the host

## `uv.lock` usage (important for Docker builds)

Both Dockerfiles install dependencies with:

```bash
uv sync --active --frozen ...
```

`--frozen` means the build will fail if `uv.lock` is missing or out of sync with
`pyproject.toml`.

### When you change dependencies

If you edit `pyproject.toml` (or dependency extras), regenerate and commit the lockfile:

```bash
uv lock
uv sync --frozen
git add pyproject.toml uv.lock
```

### Common error: lockfile mismatch

If Docker build fails around `uv sync --frozen`, run:

```bash
uv lock
```

Then rebuild the image.

## Supported Docker platforms

- **CPU image (`Dockerfile`)**
  - Intended for standard Linux Docker platforms.
  - Commonly works on: `linux/amd64`, `linux/arm64`.

- **GPU image (`Dockerfile.gpu`)**
  - Intended for Linux hosts with NVIDIA GPU runtime support.
  - Primary supported platform: `linux/amd64`.

### Notes on platform vs GPU

- `--platform` selects CPU architecture (for example `linux/amd64`, `linux/arm64`).
- GPU access is assigned at runtime with `--gpus ...`.
- GPU use also depends on host setup (NVIDIA drivers + NVIDIA Container Toolkit).

---

## Build the Docker image

From the repo root (the folder that contains `Dockerfile`, `pyproject.toml`, `uv.lock`):

```
sudo docker build -t proteogram:dev .
```

For clarity, build/tag CPU and GPU images explicitly:

```bash
sudo docker build -t proteogram:cpu .
```

GPU image (uses `Dockerfile.gpu` and installs `cuda12` extra dependencies via uv):

```bash
sudo docker build -f Dockerfile.gpu -t proteogram:gpu .
```

> `Dockerfile` = CPU image; `Dockerfile.gpu` = GPU-capable Python environment.
> GPU access is still granted only at runtime with `--gpus ...`.

## Verify the image

Verify Python and package import
```
docker run --rm proteogram:dev python -c "import proteogram; print('import ok')"
```

Verify scripts inside the container
```
docker run --rm proteogram:dev python scripts/v2/create_v2_proteograms.py --help
```

## Run CPU container

Run normally (no GPU flags):

```bash
docker run --rm -it proteogram:cpu bash
```

## Run GPU container

Assign GPU at runtime with Docker's `--gpus` flag:

```bash
docker run --rm --gpus all -it proteogram:gpu bash
```

Use a specific GPU device (example GPU 0 only):

```bash
docker run --rm --gpus '"device=0"' -it proteogram:gpu bash
```

Verify OpenMM can see CUDA platform in GPU container:

```bash
docker run --rm --gpus all proteogram:gpu \
  python -c "from openmm import Platform; print([Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())])"
```

You should see `CUDA` in the printed platform list.

For CPU-only service, use `proteogram:cpu` and omit GPU device reservations.

Interactively login to container and inspect the contents to see expected files.
```
docker run --rm -it proteogram:dev bash
```

### Mount the datasets 
Note: `-v` bind mounts are applied **only at container run time**. The data is
not stored in the image and will not be present unless you start the container
with the `-v` flag.
```
sudo docker run --rm -it \
  -v "$(pwd)/scripts/data/pdbstyle-2.08:/app/scripts/data/pdbstyle-2.08" \
  proteogram:dev \
  bash
```

# Troubleshooting

## OpenMM CUDA error: `CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)`

**Symptom** — MD simulation (e.g. energy minimization in `query_similar_proteins.py` or `create_v2_proteograms.py`) crashes when the OpenMM `Simulation`/`Context` is created:

```
openmm.OpenMMException: Error loading CUDA module: CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)
```

**Cause** — This is *not* an OpenMM-version problem. OpenMM JIT-compiles its CUDA kernels at runtime, and the PTX ISA it emits is determined by the `nvidia-cuda-nvrtc-cu12` / `nvidia-cuda-nvcc-cu12` toolchain packages. A CUDA driver only JITs PTX from its own CUDA version and older — a driver reporting **CUDA 12.2** (e.g. NVIDIA driver 535.x) accepts PTX from toolkits 12.0–12.2 but **not** 12.3+. If the nvrtc/nvcc packages resolve to a newer build (12.6+/12.9), the emitted PTX is too new and the driver's JIT rejects it with error 222.

**Fix** — Pin the JIT toolchain (and the paired torch cu121 runtime) to a CUDA ≤12.2 build. This is already done in the `cuda12` optional-dependencies extra in [`pyproject.toml`](pyproject.toml):

```toml
[project.optional-dependencies]
cuda12 = [
  "openmm==8.4.0",
  "openmm-cuda-12==8.4.0.post2",
  "nvidia-cuda-nvrtc-cu12==12.1.105",  # emit PTX loadable by CUDA 12.2 drivers
  "nvidia-cuda-nvcc-cu12==12.1.105",
  "torch==2.3.0",                       # cu121 runtime, coherent with the pins above
  "torchvision==0.18.0",
]
```

If you hit this on an existing environment, reinstall the toolchain at the pinned versions:

```bash
uv sync --extra cuda12
# or, for a plain pip venv:
pip install nvidia-cuda-nvrtc-cu12==12.1.105 nvidia-cuda-nvcc-cu12==12.1.105
```

Then verify:

```bash
python -m openmm.testInstallation
```

**Check your driver's CUDA ceiling** with `nvidia-smi` (top-right "CUDA Version"). The pins above target the 12.2 ceiling of the 535.x driver line. If instead you have **root and a newer driver** (550+/CUDA 12.4+), the more durable fix is to update the driver and keep the newer toolchain — the driver's JIT will then accept the newer PTX and these pins become unnecessary.