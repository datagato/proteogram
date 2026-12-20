# Named training configurations, sourced by train_batch.sh. Each sets the
# trainer settings that differ between candidates; everything else is shared
# (ResNet18 with fold and class auxiliary heads, CE loss with label smoothing
# 0.1, superfamily level, early stopping on validation remote superfamily
# capped P@10). A plain name starts from ImageNet weights; add -scratch for a
# random initialisation (below).
#
# Reported model: resize500-scratch, chosen in the confirmation round
# (confirm_configs.sh, 5 seeds each, pooled validation remote superfamily
# capped P@10): 0.824 +- 0.010, ahead of resize500 (ImageNet) at 0.821 +- 0.014.
#
# The candidates are the best settings of the earlier hyperparameter search
# (tune_min_train20.sh, on the earlier channel layout; validation remote
# superfamily capped P@10 there):
#   resize500     run 3 (seeds 0-2: 0.752 +- 0.005)
#   resize352     run 35 (0.769 seed 0; 0.746 +- 0.023 over seeds 0-2)
#   pad500        run 33 (0.768, seed 0 only)
#   aux2-balanced run 16 (0.759, seed 0 only): fold aux weight 2, no class head,
#                 class-balanced sampling
# Add a case here to try another configuration.
#
# Any name with the suffix -scratch (e.g. resize500-scratch) is that
# configuration with a randomly initialised ResNet18 (--no-pretrained: no
# ImageNet weights, no frozen layers, one learning rate for all layers). Each
# configuration is a separate name, so its logs, summary table and model file
# (which gets _scratch in its name) never clash with the pretrained run. The
# confirmation round (confirm_configs.sh) trains every candidate with and
# without ImageNet weights, so pretraining is chosen like any other setting.
# Set PRETRAINED to one value only (yes or no): train_batch.sh tests "= no".
#
# The suffix -cnn (e.g. resize500-cnn) is the second control: the from-scratch
# ConvNet (--model cnn: 4 conv blocks 3-64-128-256-256, global average pooling,
# two FC layers) with the configuration's input grid, optimiser settings,
# sampling and retrieval-based early stopping. It has no auxiliary heads
# (supported for ResNet18 only), so it differs from the reported model in the
# architecture and in the auxiliary losses.
#
# Energy scaling: a final suffix -p99, -fixed or -asinh (e.g.
# resize500-scratch-asinh) trains on the Proteograms whose four energy channels
# were rebuilt with that scheme by rescale_energy_channels.py, in
# $DATA/proteograms_v2_<scheme> (an IMAGES set by the caller wins). The settings
# are otherwise those of the name without the suffix. -p99 is the control:
# today's per-image scaling, rebuilt from the same MD run's raw energies, so it
# differs from the plain name only by the run. eval_batch.sh, explain_batch.sh
# and the ablation scripts pick the same images from the TAG or CONFIG
# (use_energy_images in batch_common.sh). To compare the schemes:
#   CONFIGS="resize500-scratch-p99 resize500-scratch-fixed resize500-scratch-asinh" \
#     bash confirm_configs.sh
# The trainer also tags model files _energy-<scheme> and stores the constants in
# the checkpoint, which query_similar_proteins.py applies to new queries.

set_config() {
  INPUT_SIZE=500; MODE=resize; BATCH_SIZE=32; LR=1e-3; LABEL_SMOOTHING=0.1
  AUX_HEADS=fold,class; AUX_WEIGHTS=1.0,0.25; SAMPLING=natural; PRETRAINED=yes
  MODEL=resnet18
  local name=$1 scheme
  scheme=$(energy_scheme_of "$name")
  if [ -n "$scheme" ]; then
    use_energy_images "$name" || return 1
    name=${name%-$scheme}
  fi
  if [ "${name%-scratch}" != "$name" ]; then
    PRETRAINED=no
    name=${name%-scratch}
  elif [ "${name%-cnn}" != "$name" ]; then
    MODEL=cnn
    name=${name%-cnn}
  fi
  case "$name" in
    resize500) ;;
    resize352) INPUT_SIZE=352 ;;
    pad500) MODE=pad ;;
    aux2-balanced) AUX_WEIGHTS=2.0,0; SAMPLING=balanced ;;
    *) echo "Unknown CONFIG '$1' (see configs.sh)" >&2; return 1 ;;
  esac
  if [ "$MODEL" = cnn ]; then AUX_HEADS=; AUX_WEIGHTS=; fi
}
