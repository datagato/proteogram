#!/bin/bash
# Train one named configuration (configs.sh) for one or more seeds, optionally
# with channels blanked (ablation).
#
# One log per seed, train_logs/<TAG>_seed<s>.log, and a table of every seed of
# that TAG, train_logs/<TAG>_summary.tsv (read by eval_batch.sh and
# confirm_configs.sh). Seeds whose log already shows a saved model are skipped.
# Models are saved next to the image folder, i.e. in $DATA.
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   CONFIG=resize500-scratch   configuration name from configs.sh (default: the
#                      reported model, a randomly initialised ResNet18); drop -scratch
#                      for ImageNet weights (resize500), or use -cnn for the
#                      from-scratch ConvNet control (resize500-cnn); add
#                      -p99, -fixed or -asinh for rescaled energy channels
#                      (resize500-scratch-asinh; images in
#                      $DATA/proteograms_v2_<scheme>, see configs.sh)
#   SEEDS="0"          seeds, space-separated (e.g. "0 1 2 3 4")
#   DROP=...           channels to blank, comma-separated (--drop_channels), e.g.
#                      DROP=distance or DROP=distance,hydrophobicity
#   TAG=...            log name (default: CONFIG, plus _drop-<DROP> when DROP is set)
#   IMAGES=...         training images (default: $DATA/proteograms_v2, or
#                      $DATA/proteograms_v2_<scheme> for a -<scheme> CONFIG)
#   EXTRA_ARGS="..."   more trainer arguments, appended as is
#   DRY_RUN=1          print the commands without running them
#   FORCE=1            retrain seeds that are already done
#   SUMMARY_ONLY=1     only rebuild the summary table from the logs
#   PYTHON=python
#
# Examples:
#   CONFIG=resize500-scratch SEEDS="0 1 2 3 4" bash train_batch.sh
#   CONFIG=resize500-scratch SEEDS="0 1 2 3 4" DROP=vdw_attractive bash train_batch.sh
#   CONFIG=resize500-scratch-asinh SEEDS="0 1 2" DROP=distance,hydrophobicity bash train_batch.sh
#   CUDA_VISIBLE_DEVICES=1 CONFIG=resize352 SEEDS="3 4" bash train_batch.sh

cd "$(dirname "$0")" || exit 1
source batch_common.sh
source configs.sh

CONFIG=${CONFIG:-resize500-scratch}
SEEDS=${SEEDS:-0}
set_config "$CONFIG" || exit 1
TAG=${TAG:-$CONFIG${DROP:+_drop-$DROP}}
SUMMARY=$TRAIN_LOGS/${TAG}_summary.tsv

ARGS=(--model "$MODEL" --loss ce --level superfamily
      --max_image_size 500 --input_size "$INPUT_SIZE"
      --patience 10 --epochs 200 --data_dir "${IMAGES%/}/"
      --train_list "$TRAIN_LIST" --val_list "$VAL_LIST" --test_list "$TEST_LIST"
      --tsv_file "$TSV" --exclude_classes "h,i,j,k,l"
      --label_smoothing "$LABEL_SMOOTHING" --early_stop_metric remote_superfamily
      --batch_size "$BATCH_SIZE" --lr "$LR" --sampling "$SAMPLING"
      --overwrite --verbose --save_train_list)
[ -n "$AUX_HEADS" ] && ARGS+=(--aux_heads "$AUX_HEADS" --aux_weights "$AUX_WEIGHTS")
[ "$MODE" = resize ] && ARGS+=(--resize)
[ "$PRETRAINED" = no ] && ARGS+=(--no-pretrained)
[ -n "$DROP" ] && ARGS+=(--drop_channels "$DROP")
# shellcheck disable=SC2206
[ -n "$EXTRA_ARGS" ] && ARGS+=($EXTRA_ARGS)

if [ -z "$DRY_RUN" ] && [ -z "$SUMMARY_ONLY" ]; then
  for f in "$TRAIN_LIST" "$VAL_LIST" "$TEST_LIST" "$TSV"; do
    [ -f "$f" ] || { echo "Missing input: $f" >&2; exit 1; }
  done
  [ -d "$IMAGES" ] || { echo "Missing image folder: $IMAGES" >&2; exit 1; }
fi
mkdir -p "$TRAIN_LOGS"

if [ -z "$SUMMARY_ONLY" ]; then
  for seed in $SEEDS; do
    log=$TRAIN_LOGS/${TAG}_seed${seed}.log
    if [ -z "$FORCE" ] && [ -f "$log" ] && grep -q '^Saved model to' "$log"; then
      echo "[$TAG seed $seed] done already, skipping ($log)"
      continue
    fi
    cmd=("$PYTHON" -u train_multiple_models_randomized_eval.py "${ARGS[@]}" --seed "$seed")
    if [ -n "$DRY_RUN" ]; then
      echo "[$TAG seed $seed] ${cmd[*]} > $log 2>&1"
      continue
    fi
    echo "[$TAG seed $seed] $(date '+%Y-%m-%d %H:%M:%S') start"
    { echo "TRAIN_CONFIG tag=$TAG config=$CONFIG drop=${DROP:-none} seed=$seed"
      echo "COMMAND ${cmd[*]}"; } > "$log"
    "${cmd[@]}" >> "$log" 2>&1
    echo "[$TAG seed $seed] $(date '+%Y-%m-%d %H:%M:%S') exit $?: $log"
  done
fi
[ -n "$DRY_RUN" ] && exit 0

# ---- Summary table: every train_logs/<TAG>_seed*.log ----
"$PYTHON" - "$TRAIN_LOGS" "$TAG" "$SUMMARY" <<'PY'
import glob, os, re, sys

log_dir, tag, out = sys.argv[1:4]
NUM = r'[-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|nan|inf)'
rows = []
for path in glob.glob(os.path.join(log_dir, f'{glob.escape(tag)}_seed*.log')):
    m = re.search(r'_seed(\d+)\.log$', path)
    if not m:
        continue
    text = open(path, errors='replace').read()
    r = {'tag': tag, 'seed': m.group(1)}
    vs = re.search(r'^VAL_SUMMARY (.*)$', text, re.M)
    if vs:
        r.update(re.findall(rf'\b(epoch|val_loss|val_retrieval_pooled|val_retrieval|val_bacc|val_acc)=({NUM})',
                            vs.group(1)))
    m = re.search(r'^Saved model to (\S+?\.pt)', text, re.M)
    r['model'] = m.group(1) if m else ''
    acc = re.search(r'_acc([\d.]+)\.pt$', r['model'])
    r['test_acc'] = acc.group(1) if acc else ''
    r['status'] = 'done' if r['model'] else ('FAILED' if 'Traceback' in text else 'running/incomplete')
    r['log'] = os.path.basename(path)
    rows.append(r)
if not rows:
    sys.exit(f'No logs matching {tag}_seed*.log in {log_dir}.')
rows.sort(key=lambda r: int(r['seed']))
# model last: model_of() in batch_common.sh reads the last column
keys = ['tag', 'seed', 'status', 'epoch', 'val_retrieval', 'val_retrieval_pooled',
        'val_acc', 'val_bacc', 'val_loss', 'test_acc', 'log', 'model']
with open(out, 'w') as f:
    f.write('\t'.join(keys) + '\n')
    for r in rows:
        f.write('\t'.join(str(r.get(k, '')) for k in keys) + '\n')


def fmt(v):
    try:
        return f'{float(v):.4f}'
    except ValueError:
        return v or '-'


print(f'\n{tag}. val_rsf = validation remote superfamily capped P@10 at the kept epoch.')
print(f'{"seed":>4s} {"status":18s} {"epoch":>5s} {"val_rsf":>8s} {"val_acc":>8s} {"test%":>6s}')
for r in rows:
    print(f'{r["seed"]:>4s} {r["status"]:18s} {r.get("epoch", "-"):>5s} '
          f'{fmt(r.get("val_retrieval", "")):>8s} {fmt(r.get("val_acc", "")):>8s} {r["test_acc"] or "-":>6s}')
print(f'\nTable written to {out}.')
PY
