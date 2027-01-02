# Shared settings for the batch scripts (train_batch.sh, eval_batch.sh,
# confirm_configs.sh, ablation_*.sh, explain_batch.sh). Sourced, not run.
# Paths are relative to scripts/v2; every script cd's there first.

PYTHON=${PYTHON:-python}
# Import the package from this checkout, not an older non-editable install in
# site-packages (pip install . copies it there, and new code would be missed).
export PYTHONPATH=$(cd ../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}
DATA=../data/cdhits_protein_lists/scope2.08_all_40_pdb_filtered_cg
SPLIT=level-superfamily_holdout-family_seed0_max_image_size500_clean_blast0.001_eval_min_train20_ood-superfamily0.3
TRAIN_LIST=$DATA/heldout_family_train_list_${SPLIT}_min_train20.lst
VAL_LIST=$DATA/heldout_family_val_list_${SPLIT}.lst
TEST_LIST=$DATA/heldout_family_test_list_${SPLIT}.lst
EVAL_CORPUS=$DATA/heldout_family_eval_corpus_list_${SPLIT}.lst
QUERY_TYPES=$DATA/heldout_family_query_types_${SPLIT}.tsv
TSV=../data/annot_files/ProteogramData_RCSB_PDBe_AnnotationsLookup_scope2.08_all_40_pdb_filtered_cg_Chains-2.tsv

# All Proteograms (training reads these; the trainer saves models next to this
# folder, i.e. in $DATA) and the copy of the eval corpus's images that the
# search embeds (built by eval_batch.sh when missing).
_USER_IMAGES=${IMAGES:+1}            # set by the caller (wins over a scheme suffix)
_USER_EVAL_IMAGES=${EVAL_IMAGES:+1}
IMAGES=${IMAGES:-$DATA/proteograms_v2}
# The corpus copy follows IMAGES, so a run on other images (e.g. rescaled
# energies, IMAGES=$DATA/proteograms_v2_asinh) never searches the default copy.
default_eval_images() {
  [ -n "$_USER_EVAL_IMAGES" ] && return 0
  if [ "${IMAGES%/}" = "$DATA/proteograms_v2" ]; then
    EVAL_IMAGES=$DATA/heldout_family_eval_corpus_list_${SPLIT}_proteograms
  else
    EVAL_IMAGES=${IMAGES%/}_eval_corpus
  fi
}
default_eval_images

# Energy scaling schemes (rescale_energy_channels.py). A configuration or TAG
# ending in -<scheme> (e.g. resize500-scratch-asinh, or
# resize500-scratch-asinh_drop-distance) uses the images rescaled with that
# scheme, $DATA/proteograms_v2_<scheme>, and their own corpus copy.
ENERGY_SUFFIXES="p99 fixed asinh"

# energy_scheme_of NAME: the scheme suffix of a configuration or TAG (empty if none)
energy_scheme_of() {
  local n=${1%%_drop-*} s
  for s in $ENERGY_SUFFIXES; do
    if [ "${n%-$s}" != "$n" ]; then echo "$s"; return 0; fi
  done
}

# use_energy_images NAME: for a NAME with a scheme suffix, point IMAGES and
# EVAL_IMAGES at that scheme's images (unless the caller set them) and set
# ENERGY_SCHEME. Fails if the folder's energy_scaling.json names another scheme.
use_energy_images() {
  local s
  s=$(energy_scheme_of "$1")
  ENERGY_SCHEME=$s
  [ -z "$s" ] && return 0
  [ -z "$_USER_IMAGES" ] && IMAGES=$DATA/proteograms_v2_$s
  default_eval_images
  local f=${IMAGES%/}/energy_scaling.json
  if [ -d "$IMAGES" ] && ! grep -q "\"scheme\": \"$s\"" "$f" 2>/dev/null; then
    echo "$1 needs images rescaled with --scheme $s, but $f is missing or names another" \
      "scheme (make them with rescale_energy_channels.py --out_dir $IMAGES --scheme $s)" >&2
    return 1
  fi
}

TRAIN_LOGS=train_logs                     # <TAG>_seed<s>.log, <TAG>_summary.tsv
MODEL_RUNS=$DATA/evaluation/model_runs    # <TAG>_seed<s>/ search, eval/ and go/ per model

# Model file of a finished run: model_of TAG SEED (empty if not done)
model_of() {
  [ -f "$TRAIN_LOGS/$1_summary.tsv" ] || return 0
  awk -F'\t' -v s="$2" 'NR > 1 && $2 == s && $3 == "done" {print $NF}' "$TRAIN_LOGS/$1_summary.tsv"
}

# Newest eval_*/go_eval_* folder in a directory (empty if none)
latest_run() { ls -d "$1"/*eval_*_k* 2>/dev/null | sort | tail -1; }
