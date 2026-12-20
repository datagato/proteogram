#!/bin/bash
# Search and evaluate the models of one TAG (train_batch.sh), one per seed.
#
# For each finished seed in train_logs/<TAG>_summary.tsv, in
# $DATA/evaluation/model_runs/<TAG>_seed<s>/:
#   1. config.yml: eval_config.yml with this model, its own embeddings, results
#      and search images, and the eval corpus's images (EVAL_IMAGES);
#   2. measure_similarity_v2.py (search; the checkpoint says which channels,
#      if any, to blank);
#   3. evaluate_methods_v2.py -> eval/eval_<time>_superfamily_k10/;
#   4. with GO=1, evaluate_go_v2.py --bootstrap -> go/go_eval_<time>_uniprot_k10/.
# A step whose output already exists is skipped (FORCE=1 redoes 2-4).
# EVAL_IMAGES (the eval corpus's Proteograms) is copied from IMAGES when missing.
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   TAG=resize500-scratch   as in train_batch.sh (CONFIG, or CONFIG_drop-<channels>)
#   SEEDS="..."        seeds to evaluate (default: every finished seed)
#   BOOTSTRAP=0        1 adds --bootstrap to evaluate_methods_v2.py (per-query CIs vs
#                      the aligners; slower; use it for the reported model)
#   GO=0               1 also runs the GO evaluation
#   FORCE=1            redo search and evals
#   PYTHON=python
#
# Examples:
#   TAG=resize500-scratch BOOTSTRAP=1 GO=1 bash eval_batch.sh
#   TAG=resize500-scratch_drop-distance bash eval_batch.sh

cd "$(dirname "$0")" || exit 1
source batch_common.sh

TAG=${TAG:-resize500-scratch}
use_energy_images "$TAG" || exit 1   # a -<scheme> TAG searches that scheme's images
SUMMARY=$TRAIN_LOGS/${TAG}_summary.tsv
for f in "$SUMMARY" eval_config.yml "$EVAL_CORPUS" "$TRAIN_LIST" "$QUERY_TYPES" "$TSV"; do
  [ -f "$f" ] || { echo "Missing: $f" >&2; exit 1; }
done
EVAL_ARGS=(--train_list "$TRAIN_LIST" --query_types "$QUERY_TYPES")
[ "${BOOTSTRAP:-0}" = 1 ] && EVAL_ARGS+=(--bootstrap)

# The search embeds only the eval corpus, from its own image folder.
if [ ! -d "$EVAL_IMAGES" ]; then
  echo "== Copying the eval corpus's images to $EVAL_IMAGES"
  mkdir -p "$EVAL_IMAGES"
  missing=0
  while read -r id; do
    [ -z "$id" ] && continue
    if [ -f "$IMAGES/$id.png" ]; then cp "$IMAGES/$id.png" "$EVAL_IMAGES/"; else missing=$((missing + 1)); fi
  done < "$EVAL_CORPUS"
  echo "   $(ls "$EVAL_IMAGES" | wc -l | tr -d ' ') copied, $missing missing from $IMAGES"
fi

[ -z "$SEEDS" ] && SEEDS=$(awk -F'\t' 'NR > 1 && $3 == "done" {print $2}' "$SUMMARY")
for seed in $SEEDS; do
  name=${TAG}_seed${seed}
  dir=$MODEL_RUNS/$name
  model=$(model_of "$TAG" "$seed")
  if [ -z "$model" ] || [ ! -f "$model" ]; then
    echo "[$name] no finished model (${model:-not in $SUMMARY})" >&2
    continue
  fi
  mkdir -p "$dir/eval" "$dir/go"
  eval_dir=$(latest_run "$dir/eval")
  if [ -n "$eval_dir" ] && [ -z "$FORCE" ]; then
    echo "[$name] eval exists, skipping search and eval ($eval_dir)"
  else
    "$PYTHON" - eval_config.yml "$dir/config.yml" "$model" "$dir" "${EVAL_IMAGES%/}" <<'PY' || exit 1
import sys, yaml
base, out, model, d, images = sys.argv[1:6]
cfg = yaml.safe_load(open(base))
cfg.update(model_file=model, embed_file=f'{d}/embeddings.pkl',
           proteogram_sim_results=f'{d}/similarity_results.tsv',
           search_images_dir=f'{d}/search_images', proteograms_for_sim_dir=images)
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
    eval_dir=$(latest_run "$dir/eval")
    echo "[$name] eval: $eval_dir"
  fi
  if [ "${GO:-0}" = 1 ]; then
    go_dir=$(latest_run "$dir/go")
    if [ -n "$go_dir" ] && [ -z "$FORCE" ]; then
      echo "[$name] GO eval exists, skipping ($go_dir)"
    else
      echo "[$name] $(date '+%Y-%m-%d %H:%M:%S') GO eval"
      "$PYTHON" evaluate_go_v2.py --config "$dir/config.yml" --bootstrap --annot_file "$TSV" \
          --out_dir "$dir/go" < /dev/null > "$dir/go.log" 2>&1 ||
        { echo "[$name] GO eval failed, see $dir/go.log" >&2; continue; }
      echo "[$name] GO eval: $(latest_run "$dir/go")"
    fi
  fi
done
