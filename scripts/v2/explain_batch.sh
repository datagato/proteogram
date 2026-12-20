#!/bin/bash
# Batch run of the similarity-map explanation for one trained model.
#
# 1. select_explain_pairs.py re-embeds the model's eval corpus, checks the
#    ranking against the eval run, and samples query -> target pairs by stratum
#    (family top-1, remote superfamily, remote fold incl. every query all three
#    aligners miss, remote-fold misses, novel superfamily), with each pair's
#    decoys and centered-cosine rank, plus candidates.tsv (every query's first
#    hit outside its superfamily) for case studies. Skipped when pairs_<TAG>/
#    already has candidates.tsv (FORCE_SELECT=1 to redo; the same seed gives the
#    same pairs).
# 2. explain_similarity_maps.py splits each pair's similarity over regions,
#    checks it against USalign, and (FAITHFULNESS=1) runs deletion/insertion.
#    Figures and PyMOL renders for the first MAX_FIGURES pairs; the aligner-miss
#    fold cases are listed first, so they get them.
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   CONFIG=resize500-scratch   training TAG of the model (train_batch.sh / eval_batch.sh)
#   SEED=2             which seed's model to explain
#   MODEL=...          checkpoint (default: CONFIG's SEED model from
#                      train_logs/<CONFIG>_summary.tsv)
#   EVAL_DIR=...       evaluate_methods_v2.py run for that model (default: the newest
#                      in model_runs/<CONFIG>_seed<SEED>/eval/)
#   TAG=<CONFIG>_seed<SEED>   names the output folders
#   N=100              pairs per stratum (family top-1 gets N/2)
#   FAITHFULNESS=1     deletion/insertion test (0 to skip; ~3x faster)
#   CHANNELS=1         split every map over the six channels (exact Shapley,
#                      128 extra forward passes per pair; 0 to skip)
#   MAX_FIGURES=100    pairs with figure.png and PyMOL renders
#   MAX_PAIRS=         cap on pairs explained (e.g. 6 for a smoke test)
#   PAIRS_FILE=...     explain these pairs instead (rows of a pairs.tsv, e.g. from
#                      ../utilities/select_case_studies.py); skips selection but
#                      still uses pairs_<TAG>/ for the corpus mean embeddings.
#                      A relative path is taken from scripts/v2.
#   OUT_NAME=explain_<TAG>   output folder name (a timestamp is appended)
#   DEVICE=cuda|cpu    default: cuda if available
#   USALIGN=...        USalign path or command (default: USalign on PATH, else
#                      ~/Documents/bin/USalign/USalign). The run stops if it is
#                      not found; USALIGN=none runs without the structural checks.
#   DISPLAY_MAP=contrast_decoy   map on figure.png and in PyMOL (exact, centered,
#                      contrast_bg, contrast_decoy, correspondence; the centered and
#                      contrast maps are drawn signed, blue below 0, orange above)
#   IMAGES=...         Proteogram images (default: $DATA/proteograms_v2, as in
#                      batch_common.sh, or $DATA/proteograms_v2_<scheme> for a
#                      -<scheme> CONFIG such as resize500-scratch-asinh); structures and annotations come from
#                      eval_config.yml, not config.yml
#   PYTHON=python
#
# Examples:
#   CONFIG=resize500-scratch SEED=2 bash explain_batch.sh        # all strata
#   MAX_PAIRS=6 bash explain_batch.sh                      # smoke test
#   Case studies, after a batch run (from scripts/v2):
#     python ../utilities/select_case_studies.py --run_dir ../data/.../explain_runs/explain_resize500-scratch_seed2_<time>
#     PAIRS_FILE=../data/.../explain_runs/explain_resize500-scratch_seed2_<time>/case_studies/pairs.tsv \
#       OUT_NAME=explain_resize500-scratch_seed2_cases bash explain_batch.sh
#
# Outputs: ../data/.../evaluation/explain_runs/pairs_<TAG>/ (pairs.tsv, candidates.tsv,
#          ranking check)
#          ../data/.../evaluation/explain_runs/explain_<TAG>_<time>/ (summary.tsv, report.txt, pairs/)
# Note: each structure comes from the crystal .ent when it is present and
# matches the proteogram, otherwise the CG production structure; summary.tsv
# records which (structure_query / structure_target).

cd "$(dirname "$0")" || exit 1

source batch_common.sh
CONFIG=${CONFIG:-resize500-scratch}
use_energy_images "$CONFIG" || exit 1   # a -<scheme> CONFIG explains on that scheme's images
SEED=${SEED:-2}
MODEL=${MODEL:-$(model_of "$CONFIG" "$SEED")}
EVAL_DIR=${EVAL_DIR:-$(latest_run "$MODEL_RUNS/${CONFIG}_seed$SEED/eval")}
TAG=${TAG:-${CONFIG}_seed$SEED}
N=${N:-100}
FAITHFULNESS=${FAITHFULNESS:-1}
CHANNELS=${CHANNELS:-1}
MAX_FIGURES=${MAX_FIGURES:-100}
DISPLAY_MAP=${DISPLAY_MAP:-contrast_decoy}
RUNS_DIR=$DATA/evaluation/explain_runs
PAIRS_DIR=$RUNS_DIR/pairs_$TAG
OUT=$RUNS_DIR/${OUT_NAME:-explain_$TAG}_$(date +%Y%m%d-%H%M%S)

for f in "$MODEL" "$EVAL_DIR"; do
  [ -n "$f" ] && [ -e "$f" ] || { echo "Missing model or eval for $CONFIG seed $SEED: '$f'" \
    "(train with train_batch.sh, evaluate with eval_batch.sh, or set MODEL and EVAL_DIR)" >&2; exit 1; }
done
DEV_ARGS=()
[ -n "$DEVICE" ] && DEV_ARGS=(--device "$DEVICE")
# Inputs come from batch_common.sh and eval_config.yml (structures, annotations),
# not from scripts/v2/config.yml, so a personal config cannot point them elsewhere.
[ -d "$IMAGES" ] || { echo "Missing image folder: $IMAGES (set IMAGES=...)" >&2; exit 1; }
CFG_ARGS=(--config eval_config.yml --proteograms_dir "${IMAGES%/}")

# USalign: fail now rather than after a run without structural checks.
if [ "$USALIGN" = none ]; then
  US_ARGS=(--no_usalign)
  echo "== USALIGN=none: structural checks off"
else
  if [ -z "$USALIGN" ]; then
    USALIGN=$(command -v USalign || echo "$HOME/Documents/bin/USalign/USalign")
  fi
  if ! { [ -x "$USALIGN" ] || command -v "$USALIGN" > /dev/null 2>&1; }; then
    echo "USalign not found: $USALIGN" >&2
    echo "Set USALIGN=/path/to/USalign, or USALIGN=none to run without the structural checks." >&2
    exit 1
  fi
  US_ARGS=(--usalign "$USALIGN")
  echo "== USalign: $USALIGN"
fi

if [ -n "$PAIRS_FILE" ]; then
  [ -f "$PAIRS_FILE" ] || { echo "Missing: $PAIRS_FILE" >&2; exit 1; }
  for f in corpus_mean_embedding.pt corpus_unit_mean_embedding.pt; do
    [ -f "$PAIRS_DIR/$f" ] || { echo "Missing $PAIRS_DIR/$f: run once without PAIRS_FILE" >&2; exit 1; }
  done
  echo "== Using $PAIRS_FILE ($(($(wc -l < "$PAIRS_FILE") - 1)) pairs)"
elif [ -n "$FORCE_SELECT" ] || [ ! -f "$PAIRS_DIR/candidates.tsv" ]; then
  # candidates.tsv is the newest output, so its presence means the selection is current.
  echo "== Selecting pairs -> $PAIRS_DIR"
  "$PYTHON" select_explain_pairs.py --model_file "$MODEL" --eval_dir "$EVAL_DIR" \
      --out_dir "$PAIRS_DIR" --n "$N" "${CFG_ARGS[@]}" "${DEV_ARGS[@]}" || exit 1
else
  echo "== Using existing $PAIRS_DIR/pairs.tsv ($(($(wc -l < "$PAIRS_DIR/pairs.tsv") - 1)) pairs)"
fi

ARGS=(--model_file "$MODEL" --pairs_file "${PAIRS_FILE:-$PAIRS_DIR/pairs.tsv}"
      --center_file "$PAIRS_DIR/corpus_mean_embedding.pt"
      --contrast_file "$PAIRS_DIR/corpus_unit_mean_embedding.pt" --display_map "$DISPLAY_MAP"
      "${US_ARGS[@]}" --max_figures "$MAX_FIGURES" --out_dir "$OUT" "${CFG_ARGS[@]}" "${DEV_ARGS[@]}")
[ "$FAITHFULNESS" = 1 ] && ARGS+=(--faithfulness)
[ "$CHANNELS" = 1 ] && ARGS+=(--channels)
[ -n "$MAX_PAIRS" ] && ARGS+=(--max_pairs "$MAX_PAIRS")
echo "== Explaining -> $OUT"
"$PYTHON" explain_similarity_maps.py "${ARGS[@]}"
