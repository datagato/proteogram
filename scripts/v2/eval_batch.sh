#!/bin/bash
# Search and evaluate full models trained by train_batch.sh, one per seed.
#
# For each requested seed with status "done" in train_logs/<TAG>_summary.tsv:
#   1. writes a per-model config (a copy of BASE_CONFIG, the config the seed 0
#      eval used, so the corpus and the GTalign / US-align / Foldseek results are
#      identical) pointing model_file, embed_file, proteogram_sim_results and
#      search_images_dir into the model's own folder, and all_proteograms_dir at
#      IMAGES, so no shared similarity file is overwritten;
#   2. runs measure_similarity_v2.py --config;
#   3. runs evaluate_methods_v2.py --config with the same --train_list and
#      --query_types as the paper's evals.
# Steps 2-3 are skipped for a seed whose eval already exists (FORCE=1 redoes them).
# At the end it prints each seed's eval folder in the seed:folder form that
# ablation_eval.sh's REFERENCE takes.
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   SEEDS="..."        seeds to evaluate (default: every finished seed in the summary)
#   TAG=...            as in train_batch.sh (default new_experiment_diff-mean)
#   IMAGES=...         images to search (default $DATA/new_experiment_diff-mean/proteograms_v2;
#                      must match the images the model was trained on)
#   BASE_CONFIG=...    config to copy (default: diff-mean seed 0's eval copy)
#   BOOTSTRAP=0        1 adds evaluate_methods_v2.py --bootstrap (Proteogram vs aligners; slow)
#   FORCE=1            redo search + eval for seeds that already have one
#   PYTHON=python
#
# Outputs: ../data/.../evaluation/model_runs/<TAG>_seed<s>/
#   config.yml, embeddings.pkl, similarity_results.tsv, search_images/,
#   similarity.log, eval.log, eval/eval_<time>_superfamily_k10/
#
# Example:
#   SEEDS="3 4" bash eval_batch.sh

cd "$(dirname "$0")" || exit 1

PYTHON=${PYTHON:-python}
TAG=${TAG:-new_experiment_diff-mean}
SUMMARY=train_logs/${TAG}_summary.tsv
DATA=../data/cdhits_protein_lists/scope2.08_all_40_pdb_filtered_cg
EVAL_RUNS=$DATA/evaluation/eval_runs
BASE_CONFIG=${BASE_CONFIG:-$EVAL_RUNS/eval_20261201-154123_superfamily_k10/config.yml}
IMAGES=${IMAGES:-$DATA/new_experiment_diff-mean/proteograms_v2}
SPLIT=level-superfamily_holdout-family_seed0_max_image_size500_clean_blast0.001_eval_min_train20_ood-superfamily0.3
TRAIN_LIST=$DATA/heldout_family_train_list_${SPLIT}_min_train20.lst
QUERY_TYPES=$DATA/heldout_family_query_types_${SPLIT}.tsv
OUT=$DATA/evaluation/model_runs

for f in "$SUMMARY" "$BASE_CONFIG" "$TRAIN_LIST" "$QUERY_TYPES"; do
  [ -f "$f" ] || { echo "Missing: $f (run train_batch.sh first?)" >&2; exit 1; }
done
[ -d "$IMAGES" ] || { echo "Missing image folder: $IMAGES" >&2; exit 1; }
mkdir -p "$OUT"
EVAL_ARGS=(--train_list "$TRAIN_LIST" --query_types "$QUERY_TYPES")
[ "${BOOTSTRAP:-0}" = 1 ] && EVAL_ARGS+=(--bootstrap)

latest_eval() { ls -d "$1"/eval_*_k* 2>/dev/null | sort | tail -1; }

refs=()
# rows: seed model (finished models only)
while IFS=$'\t' read -r seed model; do
  if [ -n "$SEEDS" ] && ! [[ " $SEEDS " == *" $seed "* ]]; then
    continue
  fi
  name=${TAG}_seed${seed}
  dir=$OUT/$name
  if [ ! -f "$model" ]; then
    echo "[$name] model not found: $model" >&2
    continue
  fi
  mkdir -p "$dir/eval"
  eval_dir=$(latest_eval "$dir/eval")
  if [ -n "$eval_dir" ] && [ -z "$FORCE" ]; then
    echo "[$name] eval exists, skipping ($eval_dir)"
  else
    "$PYTHON" - "$BASE_CONFIG" "$dir/config.yml" "$model" "$dir" "${IMAGES%/}/" <<'PY' || exit 1
import sys, yaml
base, out, model, d, images = sys.argv[1:6]
cfg = yaml.safe_load(open(base))
cfg.update(model_file=model, embed_file=f'{d}/embeddings.pkl',
           proteogram_sim_results=f'{d}/similarity_results.tsv',
           search_images_dir=f'{d}/search_images', all_proteograms_dir=images)
with open(out, 'w') as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
    echo "[$name] $(date '+%Y-%m-%d %H:%M:%S') search"
    "$PYTHON" measure_similarity_v2.py --config "$dir/config.yml" --overwrite < /dev/null \
        > "$dir/similarity.log" 2>&1 ||
      { echo "[$name] search failed, see $dir/similarity.log" >&2; continue; }
    echo "[$name] $(date '+%Y-%m-%d %H:%M:%S') evaluate"
    "$PYTHON" evaluate_methods_v2.py --config "$dir/config.yml" --out_dir "$dir/eval" \
        "${EVAL_ARGS[@]}" < /dev/null > "$dir/eval.log" 2>&1 ||
      { echo "[$name] eval failed, see $dir/eval.log" >&2; continue; }
    eval_dir=$(latest_eval "$dir/eval")
    echo "[$name] done: $eval_dir"
  fi
  refs+=("$seed:$eval_dir")
done < <(tail -n +2 "$SUMMARY" | awk -F'\t' '$3 == "done" {print $2 "\t" $11}')

[ ${#refs[@]} -eq 0 ] && { echo "No finished models to evaluate for SEEDS=\"$SEEDS\"." >&2; exit 1; }
echo
echo "Evals (seed:folder, the form ablation_eval.sh's REFERENCE takes):"
printf '  %s\n' "${refs[@]}"
