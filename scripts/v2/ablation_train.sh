#!/bin/bash
# Channel ablation, training: retrain the chosen configuration with channels
# blanked (set to 0, "no interaction", in their half of every image), once per
# entry of CHANNELS and seed. Each entry is one model; a comma-separated entry
# blanks those channels together (group ablation).
#
#   vdw_attractive   upper R    elec_attractive  lower R
#   vdw_repulsive    upper G    elec_repulsive   lower G
#   distance         upper B    hydrophobicity   lower B
# ('distance' is the hydrophobicity difference and 'hydrophobicity' the mean;
# the internal names are kept for existing checkpoints.) List grouped channels
# in this order so plot_ablation.py recognises the group.
#
# Each model is a train_batch.sh run with TAG=<CONFIG>_drop-<entry>; the full
# model is the CONFIG run itself (not retrained here). The checkpoint records
# the blanked channels, so the search blanks them too.
#
# Run from anywhere; paths are relative to scripts/v2. Options (environment):
#   CONFIG=resize500-scratch   configuration (the one chosen in the confirmation round)
#   SEEDS="0 1 2 3 4"
#   CHANNELS="..."     entries (default: the six channels, then the two groups:
#                      all four energies, and both hydrophobicity channels)
#   DRY_RUN=1, FORCE=1, PYTHON as in train_batch.sh
#
# 8 entries x 5 seeds = 40 runs (~27 h on one GPU). Split over GPUs with CHANNELS:
#   CUDA_VISIBLE_DEVICES=0 CHANNELS="vdw_attractive vdw_repulsive distance elec_attractive" bash ablation_train.sh
#   CUDA_VISIBLE_DEVICES=1 CHANNELS="elec_repulsive hydrophobicity vdw_attractive,vdw_repulsive,elec_attractive,elec_repulsive distance,hydrophobicity" bash ablation_train.sh

cd "$(dirname "$0")" || exit 1

CONFIG=${CONFIG:-resize500-scratch}
SEEDS=${SEEDS:-"0 1 2 3 4"}
CHANNELS=${CHANNELS:-"vdw_attractive vdw_repulsive distance elec_attractive elec_repulsive hydrophobicity vdw_attractive,vdw_repulsive,elec_attractive,elec_repulsive distance,hydrophobicity"}

for ch in $CHANNELS; do
  CONFIG=$CONFIG SEEDS="$SEEDS" DROP=$ch TAG= bash train_batch.sh || exit 1
done
