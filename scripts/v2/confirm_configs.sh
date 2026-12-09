#!/bin/bash
# Confirmation round: train the candidate configurations (configs.sh) with
# several seeds each, then compare them on the validation set only.
#
# Each configuration is trained by train_batch.sh (TAG = configuration name), so
# finished seeds are skipped and the winner's models are already the reported
# models: evaluate them with TAG=<winner> bash eval_batch.sh. The test set is
# not used here.
#
# The comparison table (also written to train_logs/confirm_configs.tsv) gives,
# per configuration, the mean +- s.d. over seeds of validation remote
# superfamily capped P@10 at each run's kept epoch, pooled over all remote
# queries (the selection metric) and averaged per superfamily. Choose the
# highest pooled mean; when two are within about one s.d., prefer the one with
# the smaller s.d. (The kept epoch within each run is still chosen by the
# trainer's early stopping, --early_stop_metric remote_superfamily.)
# TODO: add a pooled early-stopping option to the trainer so the kept epoch is
# chosen by the same (pooled) metric as the configuration; needs retraining.
#
# Every candidate is trained with ImageNet weights (resize500) and without
# (resize500-scratch), so pretraining is compared like any other setting; the
# table's pretrained column marks which is which. The from-scratch ConvNet
# (<winner>-cnn) is a control, not a candidate: train it after this round with
# the winner's settings (CONFIG=<winner>-cnn bash train_batch.sh), and list it
# beside the candidates with
#   SUMMARY_ONLY=1 CONFIGS="<the candidates> <winner>-cnn" bash confirm_configs.sh
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   CONFIGS="resize500 resize500-scratch resize352 resize352-scratch pad500 pad500-scratch"
#                      candidates (names from configs.sh)
#   SEEDS="0 1 2 3 4"
#   SUMMARY_ONLY=1     skip training, just compare what has finished
#   DRY_RUN=1          print the training commands
#   PYTHON=python
#
# 6 configurations x 5 seeds = 30 runs, ~40 min each on one RTX 4090 (~20 h;
# the -scratch runs may need more epochs). To use two GPUs, run two copies with
# different CONFIGS, e.g.
#   CUDA_VISIBLE_DEVICES=0 CONFIGS="resize500 resize500-scratch pad500" bash confirm_configs.sh
#   CUDA_VISIBLE_DEVICES=1 CONFIGS="resize352 resize352-scratch pad500-scratch" bash confirm_configs.sh
# and then SUMMARY_ONLY=1 bash confirm_configs.sh.

cd "$(dirname "$0")" || exit 1
source batch_common.sh

CONFIGS=${CONFIGS:-"resize500 resize500-scratch resize352 resize352-scratch pad500 pad500-scratch"}
SEEDS=${SEEDS:-"0 1 2 3 4"}

for c in $CONFIGS; do
  if [ -n "$SUMMARY_ONLY" ]; then
    [ -n "$(ls "$TRAIN_LOGS/${c}"_seed*.log 2>/dev/null)" ] && CONFIG=$c SUMMARY_ONLY=1 TAG= DROP= bash train_batch.sh > /dev/null
  else
    CONFIG=$c SEEDS="$SEEDS" DRY_RUN=$DRY_RUN TAG= DROP= bash train_batch.sh || exit 1
  fi
done
[ -n "$DRY_RUN" ] && exit 0

"$PYTHON" - "$TRAIN_LOGS" $CONFIGS <<'PY'
import os, sys
import pandas as pd

log_dir, configs = sys.argv[1], sys.argv[2:]
pretrained = lambda c: 'no' if c.endswith(('-scratch', '-cnn')) else 'yes'
rows = []
for c in configs:
    f = os.path.join(log_dir, f'{c}_summary.tsv')
    if not os.path.exists(f):
        rows.append({'config': c, 'pretrained': pretrained(c), 'n_done': 0})
        continue
    t = pd.read_csv(f, sep='\t')
    d = t[t.status == 'done']
    r = {'config': c, 'pretrained': pretrained(c), 'n_done': len(d),
         'seeds': ','.join(map(str, d.seed))}
    for col, lab in (('val_retrieval', 'val_rsf'), ('val_retrieval_pooled', 'val_rsf_pooled')):
        r[f'{lab}_mean'], r[f'{lab}_sd'] = d[col].mean(), d[col].std(ddof=1)
    r['epoch_mean'] = d.epoch.mean()
    rows.append(r)
out = pd.DataFrame(rows).sort_values('val_rsf_pooled_mean', ascending=False, na_position='last')
out.to_csv(os.path.join(log_dir, 'confirm_configs.tsv'), sep='\t', index=False, float_format='%.4f')

print('\nValidation remote superfamily capped P@10, mean +- s.d. over seeds (selection metric: pooled)')
print(f'{"config":18s} {"pretr":>5s} {"seeds":>5s} {"pooled":>17s} {"per-SF":>17s} {"epochs":>6s}')
for _, r in out.iterrows():
    if not r.n_done:
        print(f'{r.config:18s} {r.pretrained:>5s} {0:>5d}   (no finished seeds)')
        continue
    sd = lambda v: f'{v:.4f}' if pd.notna(v) else '  -   '
    print(f'{r.config:18s} {r.pretrained:>5s} {int(r.n_done):>5d} {r.val_rsf_pooled_mean:.4f} +- {sd(r.val_rsf_pooled_sd)} '
          f'{r.val_rsf_mean:.4f} +- {sd(r.val_rsf_sd)} {r.epoch_mean:6.1f}')
best = (out.dropna(subset=['val_rsf_pooled_mean']).iloc[0]
        if 'val_rsf_pooled_mean' in out and out.val_rsf_pooled_mean.notna().any() else None)
if best is not None:
    print(f'\nHighest pooled mean: {best.config}. Table: {os.path.join(log_dir, "confirm_configs.tsv")}')
    print(f'Next: TAG={best.config} BOOTSTRAP=1 GO=1 bash eval_batch.sh')
PY
