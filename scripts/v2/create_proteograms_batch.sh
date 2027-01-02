#!/bin/bash
# Create Proteograms with N create_v2_proteograms.py processes in parallel on
# one GPU (each runs its own MD simulations; the script itself handles one
# structure at a time).
#
# 1. The ids: IDS, or by default the split's eligible pool (13,149 domains: the
#    union of the min_train5 train list, validation, test, novel-superfamily
#    list and the domains the split excluded), written once to
#    $DATA/eligible_pool_<SPLIT>.lst.
# 2. Ids whose image already exists in OUT are dropped, so rerunning the script
#    resumes after a crash or a stop.
# 3. The rest are shuffled (fixed seed, so large proteins spread evenly) and
#    dealt into N parts; one process per part, each with its own log.
# 4. When all have finished: counts of images and raw-energy files, and the
#    ids still missing ($LOGS/missing.lst).
#
# Each image's .npz is written before its PNG, so an id whose PNG exists also
# has its raw energies.
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   OUT=...            output folder (default: $DATA/proteograms_v2_md, kept
#                      separate from the images of the reported models)
#   N=16               parallel processes
#   IDS=...            id list (default: the eligible pool, see above)
#   LIMIT=...          only the first LIMIT ids still to do (for a timing test)
#   RAW=1              --save_raw_energies (0 = images only)
#   PROD_NS=2          Martini production length in ns (--production_ns)
#   EN=1               Martini backbone elastic network (0 = --no_elastic_network;
#                      use a separate OUT, since ids with a PNG in OUT are skipped)
#   POSRES=1           Martini backbone position restraints during minimization
#                      and equilibration (0 = --no_position_restraints; use a
#                      separate OUT, as for EN)
#   STRUCTURES=../data/pdbstyle-2.08/
#   CG_METHOD=martini  or atomistic
#   LOGS=...           default: proteogram_logs/<basename of OUT>
#   DRY_RUN=1          print the commands without running them
#   PYTHON=python
#
# Examples:
#   N=4 LIMIT=200 bash create_proteograms_batch.sh        # timing test
#   EN=0 OUT=../data/cdhits_protein_lists/scope2.08_all_40_pdb_filtered_cg/proteograms_v2_md_noen \
#     bash create_proteograms_batch.sh                    # no elastic network
#   POSRES=0 IDS=failed.lst OUT=../data/failed_no_posres \
#     bash create_proteograms_batch.sh                    # no position restraints
#   N=16 nohup bash create_proteograms_batch.sh > proteogram_logs/batch.log 2>&1 &

cd "$(dirname "$0")" || exit 1
source batch_common.sh

OUT=${OUT:-$DATA/proteograms_v2_md}
N=${N:-16}
RAW=${RAW:-1}
EN=${EN:-1}
POSRES=${POSRES:-1}
PROD_NS=${PROD_NS:-2}
STRUCTURES=${STRUCTURES:-../data/pdbstyle-2.08/}
CG_METHOD=${CG_METHOD:-martini}
LOGS=${LOGS:-proteogram_logs/$(basename "${OUT%/}")}

[ -d "$STRUCTURES" ] || { echo "Missing structures folder: $STRUCTURES" >&2; exit 1; }
mkdir -p "$OUT" "$LOGS"

# ---- 1. Ids ----
if [ -z "$IDS" ]; then
  IDS=$DATA/eligible_pool_${SPLIT}.lst
  if [ ! -f "$IDS" ]; then
    EXCLUDED=$DATA/heldout_family_excluded_${SPLIT}.tsv
    for f in "$DATA/heldout_family_train_list_${SPLIT}_min_train5.lst" "$VAL_LIST" "$TEST_LIST" \
             "$DATA/heldout_family_ood_list_${SPLIT}.lst" "$EXCLUDED"; do
      [ -f "$f" ] || { echo "Missing split file: $f" >&2; exit 1; }
    done
    { cat "$DATA/heldout_family_train_list_${SPLIT}_min_train5.lst" "$VAL_LIST" "$TEST_LIST" \
          "$DATA/heldout_family_ood_list_${SPLIT}.lst"
      awk -F'\t' 'NR > 1 {print $1}' "$EXCLUDED"; } | sed 's/\.png$//' | awk 'NF' | sort -u > "$IDS"
    echo "Eligible pool: $(wc -l < "$IDS" | tr -d ' ') ids -> $IDS"
  fi
fi
[ -f "$IDS" ] || { echo "Missing id list: $IDS" >&2; exit 1; }

# ---- 2-3. To do, shuffled and split into N parts ----
rm -f "$LOGS"/part_*.lst
"$PYTHON" - "$IDS" "$OUT" "$N" "${LIMIT:-0}" "$LOGS" <<'PY' || exit 1
import os, random, sys
ids_file, out, n, limit, logs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
ids = [l.strip() for l in open(ids_file) if l.strip()]
done = {f[:-4] for f in os.listdir(out) if f.endswith('.png')}
todo = [i for i in ids if i not in done]
random.Random(0).shuffle(todo)
if limit:
    todo = todo[:limit]
print(f'{len(ids)} ids, {len(done & set(ids))} done already, '
      f'{len(todo)} to do{" (LIMIT)" if limit else ""} in {min(n, len(todo))} part(s)')
for k in range(min(n, len(todo))):
    with open(os.path.join(logs, f'part_{k:02d}.lst'), 'w') as fh:
        fh.write('\n'.join(todo[k::n]) + '\n')
PY
PARTS=$(ls "$LOGS"/part_*.lst 2>/dev/null)
[ -n "$PARTS" ] || { echo "Nothing to do."; exit 0; }

# ---- Run ----
ARGS=(--structures_dir "$STRUCTURES" --output_dir "$OUT" --cg_method "$CG_METHOD"
      --sequence_len_upper_cutoff 10000 --verbose --debug --save_simulated_pdb
      --production_ns "$PROD_NS")
[ "$RAW" = 1 ] && ARGS+=(--save_raw_energies)
[ "$EN" = 0 ] && ARGS+=(--no_elastic_network)
[ "$POSRES" = 0 ] && ARGS+=(--no_position_restraints)
start=$(date +%s)
pids=()
for part in $PARTS; do
  k=$(basename "$part" .lst)
  cmd=("$PYTHON" -u create_v2_proteograms.py "${ARGS[@]}" --limit_file "$part")
  if [ -n "$DRY_RUN" ]; then
    echo "${cmd[*]} > $LOGS/$k.log 2>&1"
    continue
  fi
  "${cmd[@]}" > "$LOGS/$k.log" 2>&1 &
  pids+=($!)
  echo "[$k] pid $! ($(wc -l < "$part" | tr -d ' ') ids) -> $LOGS/$k.log"
done
[ -n "$DRY_RUN" ] && exit 0
echo "$(date '+%Y-%m-%d %H:%M:%S') ${#pids[@]} processes started; waiting"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done

# ---- 4. Report ----
secs=$(( $(date +%s) - start ))
"$PYTHON" - "$IDS" "$OUT" "$LOGS" "$secs" "$fail" <<'PY'
import os, sys
ids_file, out, logs, secs, fail = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
ids = [l.strip() for l in open(ids_file) if l.strip()]
files = set(os.listdir(out))
png = [i for i in ids if f'{i}.png' in files]
npz = [i for i in ids if f'{i}.npz' in files]
missing = [i for i in ids if f'{i}.png' not in files]
with open(os.path.join(logs, 'missing.lst'), 'w') as fh:
    fh.write(''.join(f'{i}\n' for i in missing))
print(f'\nFinished in {secs / 3600:.5f} h; {fail} process(es) exited with an error.')
print(f'{len(png)}/{len(ids)} images, {len(npz)} raw-energy files in {out}')
print(f'{len(missing)} ids without an image -> {logs}/missing.lst '
      f'(skipped chains and failures; see problem_structures_part_*.txt in {out} and the logs)')
PY
