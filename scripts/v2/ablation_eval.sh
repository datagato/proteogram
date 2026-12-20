#!/bin/bash
# Channel ablation, evaluation: search and evaluate every ablation model
# (ablation_train.sh) with eval_batch.sh, then draw the ablation figures.
#
# The full model is the CONFIG run (evaluate it first with
# TAG=<CONFIG> bash eval_batch.sh). ablation_runs/index.tsv lists one row per
# eval, the full model's seeds as variant 'full' and each ablation as
# 'drop-<channels>', and plot_ablation.py compares every ablated seed with the
# full model of the same seed.
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   CONFIG=resize500-scratch   as in ablation_train.sh
#   CHANNELS="..."     entries to evaluate (default: every <CONFIG>_drop-* summary)
#   FORCE=1            redo search and evals
#   NO_PLOT=1          skip plot_ablation.py
#   PYTHON=python
#
# Outputs: model_runs/<CONFIG>_drop-<channels>_seed<s>/ (as eval_batch.sh), and
#   $DATA/evaluation/ablation_runs/index.tsv and figures/ (ablation_runs_<scheme>/
#   for a -<scheme> CONFIG such as resize500-scratch-asinh, see configs.sh).

cd "$(dirname "$0")" || exit 1
source batch_common.sh

CONFIG=${CONFIG:-resize500-scratch}
use_energy_images "$CONFIG" || exit 1
# A -<scheme> CONFIG gets its own folder, so the reported ablation is kept.
OUT=$DATA/evaluation/ablation_runs${ENERGY_SCHEME:+_$ENERGY_SCHEME}
INDEX=$OUT/index.tsv
if [ -z "$CHANNELS" ]; then
  CHANNELS=$(ls "$TRAIN_LOGS/${CONFIG}"_drop-*_summary.tsv 2>/dev/null |
             sed -E "s|.*/${CONFIG}_drop-(.*)_summary\.tsv|\1|" | tr '\n' ' ')
fi
[ -n "$CHANNELS" ] || { echo "No ablation runs for $CONFIG in $TRAIN_LOGS" >&2; exit 1; }

for ch in $CHANNELS; do
  TAG=${CONFIG}_drop-$ch FORCE=$FORCE bash eval_batch.sh || exit 1
done

# index.tsv: variant, drop_channels, seed, model, eval_dir
mkdir -p "$OUT"
printf 'variant\tdrop_channels\tseed\tmodel\teval_dir\n' > "$INDEX"
add_rows() {  # add_rows TAG VARIANT DROP
  local summary=$TRAIN_LOGS/$1_summary.tsv seed eval_dir
  [ -f "$summary" ] || { echo "Missing $summary" >&2; return; }
  for seed in $(awk -F'\t' 'NR > 1 && $3 == "done" {print $2}' "$summary"); do
    eval_dir=$(latest_run "$MODEL_RUNS/$1_seed$seed/eval")
    if [ -z "$eval_dir" ]; then
      echo "No eval for $1 seed $seed (run: TAG=$1 bash eval_batch.sh)" >&2
      continue
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$2" "$3" "$seed" "$(model_of "$1" "$seed")" "$eval_dir" >> "$INDEX"
  done
}
add_rows "$CONFIG" full ""
for ch in $CHANNELS; do
  add_rows "${CONFIG}_drop-$ch" "drop-$ch" "$ch"
done
echo "Index: $INDEX ($(($(wc -l < "$INDEX") - 1)) evals)"

if [ -z "$NO_PLOT" ]; then
  "$PYTHON" plot_ablation.py --index "$INDEX" --out_dir "$OUT/figures"
fi
