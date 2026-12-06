#!/bin/bash
# Train the full Proteogram model (all six channels) for one or more seeds.
#
# Defaults are the final configuration (run 3's settings on the diff-mean
# proteograms): ResNet18, input 500 resized, label smoothing 0.1, aux heads
# fold 1.0 / class 0.25, batch size 32, lr 1e-3, natural sampling, early
# stopping on validation remote superfamily capped P@10 (patience 10).
# Seeds 0-2 of this configuration are the models in the paper.
#
# One log per seed: train_logs/<TAG>_seed<s>.log. With the default TAG these are
# the same names the seed 0-2 runs used (new_experiment_diff-mean_seed<s>.log),
# so seeds that already finished are skipped. The script ends with a table of
# all runs for TAG, written to train_logs/<TAG>_summary.tsv, which
# eval_batch.sh reads.
#
# The trainer saves the model (and its test list / loss curves) next to the
# folder --data_dir names, i.e. in $DATA/new_experiment_diff-mean/ by default.
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   SEEDS="0"           seeds to train, space-separated (e.g. "3 4")
#   IMAGES=...          proteogram folder (default $DATA/new_experiment_diff-mean/proteograms_v2;
#                       the old layout is $DATA/proteograms_v2)
#   TAG=...             log name prefix (default new_experiment_diff-mean); use a new
#                       TAG for any run that changes a setting below
#   Hyperparameters (defaults = final config):
#     MODEL=resnet18  INPUT_SIZE=500  BATCH_SIZE=32  LR=1e-3  LABEL_SMOOTHING=0.1
#     AUX_HEADS=fold,class  AUX_WEIGHTS=1.0,0.25  SAMPLING=natural
#     EARLY_STOP=remote_superfamily  PATIENCE=10  EPOCHS=200
#   EXTRA_ARGS="..."    more trainer arguments, appended as is
#   DRY_RUN=1           print the commands without running them
#   FORCE=1             rerun seeds whose log already shows a saved model
#   SUMMARY_ONLY=1      skip training, just rebuild the summary table
#   PYTHON=python
#
# Examples:
#   SEEDS="3 4" bash train_batch.sh                       # two more full-model seeds
#   CUDA_VISIBLE_DEVICES=1 SEEDS="4" bash train_batch.sh  # one seed on GPU 1
#   SEEDS="0 1 2" TAG=old_layout IMAGES=../data/.../proteograms_v2 bash train_batch.sh

cd "$(dirname "$0")" || exit 1

PYTHON=${PYTHON:-python}
SEEDS=${SEEDS:-0}
TAG=${TAG:-new_experiment_diff-mean}
LOG_DIR=train_logs
SUMMARY=$LOG_DIR/${TAG}_summary.tsv

DATA=../data/cdhits_protein_lists/scope2.08_all_40_pdb_filtered_cg
SPLIT=level-superfamily_holdout-family_seed0_max_image_size500_clean_blast0.001_eval_min_train20_ood-superfamily0.3
TRAIN_LIST=$DATA/heldout_family_train_list_${SPLIT}_min_train20.lst
VAL_LIST=$DATA/heldout_family_val_list_${SPLIT}.lst
TEST_LIST=$DATA/heldout_family_test_list_${SPLIT}.lst
TSV=../data/annot_files/ProteogramData_RCSB_PDBe_AnnotationsLookup_scope2.08_all_40_pdb_filtered_cg_Chains-2.tsv
IMAGES=${IMAGES:-$DATA/new_experiment_diff-mean/proteograms_v2}

ARGS=(
  --model "${MODEL:-resnet18}" --loss ce --level superfamily
  --max_image_size 500 --input_size "${INPUT_SIZE:-500}" --resize
  --patience "${PATIENCE:-10}" --epochs "${EPOCHS:-200}"
  --data_dir "${IMAGES%/}/"
  --train_list "$TRAIN_LIST" --val_list "$VAL_LIST" --test_list "$TEST_LIST"
  --tsv_file "$TSV" --exclude_classes "h,i,j,k,l"
  --aux_heads "${AUX_HEADS:-fold,class}" --aux_weights "${AUX_WEIGHTS:-1.0,0.25}"
  --label_smoothing "${LABEL_SMOOTHING:-0.1}" --early_stop_metric "${EARLY_STOP:-remote_superfamily}"
  --batch_size "${BATCH_SIZE:-32}" --lr "${LR:-1e-3}" --sampling "${SAMPLING:-natural}"
  --overwrite --verbose
)
# shellcheck disable=SC2206
[ -n "$EXTRA_ARGS" ] && ARGS+=($EXTRA_ARGS)

if [ -z "$DRY_RUN" ] && [ -z "$SUMMARY_ONLY" ]; then
  for f in "$TRAIN_LIST" "$VAL_LIST" "$TEST_LIST" "$TSV"; do
    [ -f "$f" ] || { echo "Missing input: $f" >&2; exit 1; }
  done
  [ -d "$IMAGES" ] || { echo "Missing image folder: $IMAGES" >&2; exit 1; }
fi
mkdir -p "$LOG_DIR"

if [ -z "$SUMMARY_ONLY" ]; then
  for seed in $SEEDS; do
    log=$LOG_DIR/${TAG}_seed${seed}.log
    if [ -z "$FORCE" ] && [ -f "$log" ] && grep -q '^Saved model to' "$log"; then
      echo "[seed $seed] done already, skipping ($log)"
      continue
    fi
    cmd=("$PYTHON" -u train_multiple_models_randomized_eval.py "${ARGS[@]}" --seed "$seed")
    if [ -n "$DRY_RUN" ]; then
      echo "[seed $seed] ${cmd[*]} > $log 2>&1"
      continue
    fi
    echo "[seed $seed] $(date '+%Y-%m-%d %H:%M:%S') start"
    { echo "TRAIN_CONFIG tag=$TAG seed=$seed"
      echo "COMMAND ${cmd[*]}"; } > "$log"
    "${cmd[@]}" >> "$log" 2>&1
    echo "[seed $seed] $(date '+%Y-%m-%d %H:%M:%S') exit $?: $log"
  done
fi

[ -n "$DRY_RUN" ] && exit 0

# ---- Summary table (every train_logs/<TAG>_seed*.log, including older ones
#      written without the TRAIN_CONFIG line) ----
"$PYTHON" - "$LOG_DIR" "$TAG" "$SUMMARY" <<'PY'
import glob, os, re, sys

log_dir, tag, out = sys.argv[1:4]
NUM = r'[-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|nan|inf)'
rows = []
for path in glob.glob(os.path.join(log_dir, f'{tag}_seed*.log')):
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
keys = ['tag', 'seed', 'status', 'epoch', 'val_retrieval', 'val_retrieval_pooled',
        'val_acc', 'val_bacc', 'val_loss', 'test_acc', 'model', 'log']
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
          f'{fmt(r.get("val_retrieval", "")):>8s} {fmt(r.get("val_acc", "")):>8s} '
          f'{r["test_acc"] or "-":>6s}')
print(f'\nTable written to {out}. Next: SEEDS="..." bash eval_batch.sh')
PY
