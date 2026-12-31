#!/usr/bin/env bash
# End-to-end explainability on lj_fix test-set proteograms (run from this folder)
set -uo pipefail
# Repo root by logical path, so this works when scripts/data is a symlink
# (a literal ../../v2 would resolve on the symlink's target side).
REPO=${REPO:-$(cd ../../.. && pwd)}
V=$REPO/scripts/v2; PY="uv run --project $REPO python"
[ -f "$V/explain_similarity.py" ] || { echo "scripts not found in $V; set REPO=/path/to/proteogram" >&2; exit 1; }
M=$(grep '^model_file' config.yml | cut -d"'" -f2); P=corpus
CATS="same_sf_high_sim diff_fold_high_sim same_sf_low_sim diff_fold_low_sim"
echo "== Grad-CAM (selected pairs)"
for c in $CATS; do while IFS=$'\t' read q t; do
  $PY $V/explain_similarity.py -q $P/$q.jpg -t $P/$t.jpg -o results/gradcam/$c 2>&1 | grep -E "Saved:.*png|SKIP|Error|Traceback|preprocessing"
done < pairs_$c.tsv; done
echo "== Grad-CAM (25 worst queries, top-1 hit)"
$PY $V/explain_similarity.py --batch --n_worst 25 --top_k 1 -o results/gradcam/worst_queries 2>&1 | grep -E "Explaining|Done|Error|Traceback"
for c in $CATS; do
  echo "== energy channels: $c"
  $PY $V/explain_energy_channels.py -m "$M" -p $P --pairs_file pairs_$c.tsv --save_npy -o results/energy/$c 2>&1 | grep -viE "warning|warn\("
  echo "== faithfulness: $c"
  $PY $V/validate_attribution_faithfulness.py -m "$M" -p $P --pairs_file pairs_$c.tsv -o results/faithfulness/$c 2>&1 | grep -viE "warning|warn\(|it/s\]|s/it\]"
done
for c in $CATS; do
  for f in energy/$c/channel_attribution_stats.csv faithfulness/$c/faithfulness_curves.csv; do
    [ -f "results/$f" ] || { echo "FAILED: results/$f missing" >&2; exit 1; }
  done
done
echo ALL_DONE
