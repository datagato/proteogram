# Shared settings for the batch scripts (train_batch.sh, eval_batch.sh,
# confirm_configs.sh, ablation_*.sh, explain_batch.sh). Sourced, not run.
# Paths are relative to scripts/v2; every script cd's there first.

PYTHON=${PYTHON:-python}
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
IMAGES=${IMAGES:-$DATA/proteograms_v2}
EVAL_IMAGES=${EVAL_IMAGES:-$DATA/heldout_family_eval_corpus_list_${SPLIT}_proteograms}

TRAIN_LOGS=train_logs                     # <TAG>_seed<s>.log, <TAG>_summary.tsv
MODEL_RUNS=$DATA/evaluation/model_runs    # <TAG>_seed<s>/ search, eval/ and go/ per model

# Model file of a finished run: model_of TAG SEED (empty if not done)
model_of() {
  [ -f "$TRAIN_LOGS/$1_summary.tsv" ] || return 0
  awk -F'\t' -v s="$2" 'NR > 1 && $2 == s && $3 == "done" {print $NF}' "$TRAIN_LOGS/$1_summary.tsv"
}

# Newest eval_*/go_eval_* folder in a directory (empty if none)
latest_run() { ls -d "$1"/*eval_*_k* 2>/dev/null | sort | tail -1; }
