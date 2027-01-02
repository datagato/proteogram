"""
Train a model on SCOPe proteograms whose features are used for structure search.

The network is a pretrained ResNet18 (recommended), a from-scratch ConvNet, or a
pretrained ViT-B/16. It is trained either to classify one SCOPe --level with
cross-entropy (optionally with auxiliary heads for coarser levels), or directly as a
retrieval embedding with a hierarchy-aware triplet loss. For CE models, search uses
the 512-d pooled feature before the classification head (see
proteogram/v2/image_similarity.py), compared by cosine similarity.

Requires a GPU for reasonable training time. --seed controls the split (when not
given by lists) and all stochastic operations. Command-line arguments take
precedence over config.yml (training_data_dir, num_epochs, learning_rate,
batch_size, model_file_prefix). Proteograms come from create_v2_proteograms.py, in
a flat directory (--data_dir); labels come from the annotation TSV (--tsv_file).
SCOPe: https://scop.berkeley.edu

Recommended workflow (leakage-screened, held-out families)
----------------------------------------------------------
1. Build the split with scripts/utilities/create_heldout_family_list.py
   --clean_split [--ood_level superfamily]. It writes whole-family val and test
   lists, train lists per minimum training count (..._min_train<N>.lst), and, with
   --ood_level, a novel-superfamily list and a combined evaluation corpus. No
   protein pair with BLAST E <= 1e-3 crosses the split.
2. Train with all three lists: --train_list, --val_list and --test_list (the
   novel-family test list, not the evaluation corpus: every val/test label must
   have training proteins). Only listed proteins are loaded, the lists define the
   label set, --min_class_size is ignored, and file names carry min_train<N>.
3. Choose settings on validation only (scripts/v2/tune_min_train20.sh runs a grid
   and ranks it), then evaluate the chosen model once on the test corpus with
   evaluate_methods_v2.py.

Without --train_list the script splits the eligible proteograms itself: a
stratified random split by --test_size/--val_size, or the remainder after a fixed
--test_list and/or --val_list. Listed proteins removed by the current filters
(--max_image_size, --min_class_size, ...) are reported and dropped, so keep the
filters of the run that wrote a list to reproduce it exactly.

Losses (--loss)
---------------
ce (default)       cross-entropy at --level, with --label_smoothing (default 0.1;
                   smoothing can raise accuracy but make features worse for
                   retrieval, so 0 is worth trying).
focal              focal loss (--focal_gamma; 0 reduces to CE), same smoothing.
triplet_hierarchy  ResNet18 embedding trained with HierarchicalTripletLoss, whose
                   margins (--triplet_margins) grow with SCOPe hierarchy distance;
                   batches come from HierarchicalPKSampler (--triplet_p families x
                   --triplet_k proteins). Early stopping uses val P@K at
                   --triplet_early_stop_level. See proteogram/v2/losses.py.

Auxiliary heads (--aux_heads, ResNet18 with ce/focal)
-----------------------------------------------------
'--aux_heads fold,class' adds fold and class heads on the same pooled feature as
the main head; the loss is main CE + --aux_weights x each auxiliary CE (default
0.5, 0.25; a weight of 0 is allowed). Superfamily-only CE gives no reward for
keeping superfamilies of one fold together, which hurts remote fold retrieval; the
fold head adds that pull. Test accuracy is printed per head. Only the backbone and
main head are saved, so search loads the checkpoint like any other.

Early stopping and validation retrieval (ce/focal)
--------------------------------------------------
With --patience, training stops after that many epochs without improvement and
restores the best epoch; the LR halves after 5 flat epochs (ReduceLROnPlateau) on
the same metric. --early_stop_metric chooses it:
  val_loss            the training loss on the val set (default).
  remote_superfamily  retrieval: remote capped Precision@K at superfamily level
                      (K = --early_stop_k, default 10) on the val set searched
                      against itself, with each query's own family removed, averaged
                      per superfamily. It matches evaluate_methods_v2.py's
                      rcpatk_superfamily on the same corpus (see
                      val_remote_superfamily). Needs ResNet18 and val superfamilies
                      with more than one family, as held-out-family val lists have.
For ResNet18 CE/focal runs, validation retrieval is logged every epoch whichever
metric stops training. Val accuracy of the main head (val_acc), its balanced
accuracy (val_bacc, mean per-label recall, so large superfamilies do not dominate)
and each aux head's accuracy (val_acc_<level>) are logged every epoch too. A final
'VAL_SUMMARY epoch=... val_loss=... val_acc=... val_bacc=... val_retrieval=...
val_retrieval_pooled=...' line reports the kept epoch for batch summaries. Selecting the epoch on validation retrieval makes that score optimistic:
use it to compare settings, not as a result.

Other training choices
----------------------
- ResNet18 is fully trainable (earlier models froze layer1); the backbone learns at
  0.1x the head LR when pretrained. ViT trains only its last --vit_unfrozen_blocks.
- Training augmentation is off (color and sharpness changes have no clear physical
  meaning for proteograms); the transforms are commented out in __main__.
- --sampling natural (default) shuffles the training set; 'balanced' oversamples so
  every --level label is drawn equally often.
- --model vit forces --resize and a 224x224 grid (fixed positional embeddings);
  --max_image_size still sets which proteins are included.
- --input_size sets the grid the network sees (default --max_image_size). Pad mode
  (default) keeps one pixel per residue pair and needs --input_size >=
  --max_image_size; --resize scales every proteogram to the grid.

Outputs (written next to --data_dir, i.e. in its parent directory)
-----------------------------------------------------------------
- <model_file_prefix>_<settings>.pt: {'state_dict', 'meta'}. The meta records the
  grid (input_size, max_image_size, resize) so search preprocesses queries the same
  way, plus training settings for provenance: label_smoothing, sampling,
  augmentation, frozen_layers, early_stop_metric, early_stop_k, val_summary and,
  with --aux_heads, the aux weights and per-head test accuracy. The file name lists
  the model, lr, batch size, kept epoch, seed, sizes, min_train<N> or
  min_class_size<N>, level and loss, then _aux-..., and only for non-default
  values _ls<x>, _es-rsf<K> and _balanced, then _acc<test accuracy>.
- loss_curves<settings>.png and, for classifiers, sample_preds<settings>.png.
- test_list_for_model_<settings>.lst (default; --no-save_test_list to skip) and,
  with --save_train_list, the train list.
Test accuracy and the per-class report are printed at the end. When the test list
is a final held-out set, do not choose settings by it.

Usage examples (run from scripts/v2):
    # Recommended: explicit leakage-screened split, multi-head CE, retrieval early stopping
    python train_multiple_models_randomized_eval.py --model resnet18 --loss ce --level superfamily \\
        --train_list <split>_min_train20.lst --val_list <val list> --test_list <test list> \\
        --aux_heads fold,class --aux_weights 1.0,0.25 --label_smoothing 0 \\
        --early_stop_metric remote_superfamily --patience 10 --epochs 200 \\
        --batch_size 8 --lr 3e-4 --max_image_size 500 --input_size 500 --resize \\
        --data_dir <proteograms_v2 dir> --tsv_file <annotation TSV>
    # Random stratified split
    python train_multiple_models_randomized_eval.py --model resnet18 --epochs 50 --batch_size 32 --lr 1e-4 --seed 42
    # Hierarchy-aware triplet embedding
    python train_multiple_models_randomized_eval.py --model resnet18 --loss triplet_hierarchy --level family \\
        --triplet_stratify --epochs 100 --patience 15 --lr 1e-3
"""
import copy
from sched import scheduler
import pandas as pd
import numpy as np
from collections import Counter
import os
import random
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import argparse

from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import random_split, Dataset, DataLoader, Subset
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as tv_models
import torchvision.transforms as transforms

from proteogram.common import read_yaml, find_proteogram_images
from proteogram.v2 import HierarchicalTripletLoss, HierarchicalPKSampler, MultiLevelCELoss, SCOPE_LEVELS
from proteogram.v2.similarity_maps import CHANNEL_NAMES, channels_present, mask_channels
from proteogram.v2.proteogram import ENERGY_SCALING_FILE, read_energy_scaling


matplotlib.use('agg')

class ProteogramDataset(Dataset):
    """SCOPe-based Proteograms dataset."""

    def __init__(self, tsv_file, root_dir, pad=True, level='class', new_size=128, transform=None,
                 names_to_labels=None, min_class_size=0, min_image_size=0, max_image_size=0,
                 exclude_classes=None, emit_hierarchy=False, min_family_size=0,
                 include_ids=None, drop_channels=None):
        """
        Arguments
        ---------
        tsv_file : string
            Path to the tsv file with annotations.
        root_dir : string
            Directory with all the images.
        level : string
            The scope category level [class, fold, superfamily, family]
        transform : callable, optional
            Optional transform to be applied on a sample.
        names_to_labels : dict, optional
            Pre-built name→integer mapping from the train dataset. When supplied
            (eval mode), samples whose class is absent from this mapping are
            dropped rather than creating a new mapping.
        min_class_size : int
            Classes with fewer than this many samples are excluded (train mode
            only, ignored when names_to_labels is supplied). Default: 0 (keep all).
        min_image_size : int
            Images whose width or height is below this threshold (in pixels) are
            excluded. Since proteograms are NxN where N = residue count, this is
            equivalent to filtering by sequence length. Default: 0 (keep all).
        max_image_size : int
            Images whose width or height exceeds this threshold (in pixels) are
            excluded. Prevents silent cropping of large proteins when padding mode
            is used. Default: 0 (keep all).
        exclude_classes : list of str, optional
            Class names to exclude entirely (train mode only; eval samples for
            excluded classes are automatically dropped via the names_to_labels
            mechanism). Default: None (keep all).
        emit_hierarchy : bool
            If True, also build per-sample hierarchy labels covering all four
            SCOPe levels (see SCOPE_LEVELS) and have __getitem__ return
            (image, hierarchy_label_tensor) instead of (image, label). Used by
            the --loss triplet_hierarchy path in train_multiple_models_
            randomized_eval.py; the `level`/`labels`/`names_to_labels`
            attributes are still built as normal so stratified splitting is
            unaffected. Default: False.
        min_family_size : int
            Only used when emit_hierarchy=True. Families (SCOPeFamily) with
            fewer than this many samples are excluded. Without this, sparse
            families force HierarchicalPKSampler's with-replacement fallback
            to fill --triplet_k with duplicate copies of the same image
            rather than distinct examples, giving the loss a trivial
            "identical to itself" positive instead of a real one. Default: 0
            (keep all).
        include_ids : set of str, optional
            If given, only images whose basename without extension is in this
            set are loaded (used by --train_list). Default: None (all images).
        """
        self.annot_frame = pd.read_csv(tsv_file, sep='\t')
        self.root_dir = root_dir
        self.files = find_proteogram_images(self.root_dir)
        if include_ids is not None:
            self.files = [f for f in self.files
                          if os.path.splitext(os.path.basename(f))[0] in include_ids]

        if min_image_size > 0:
            small = []
            valid_files = []
            for f in self.files:
                w, h = Image.open(f).size
                if w < min_image_size or h < min_image_size:
                    small.append(os.path.basename(f))
                else:
                    valid_files.append(f)
            self.files = valid_files
            if small:
                print(f'WARNING: {len(small)} image(s) smaller than '
                      f'{min_image_size}x{min_image_size} px excluded. '
                      f'First few: {small[:5]}')

        if max_image_size > 0:
            large = []
            valid_files = []
            for f in self.files:
                w, h = Image.open(f).size
                if w > max_image_size or h > max_image_size:
                    large.append(os.path.basename(f))
                else:
                    valid_files.append(f)
            self.files = valid_files
            if large:
                print(f'WARNING: {len(large)} image(s) larger than '
                      f'{max_image_size}x{max_image_size} pixels excluded. '
                      f'First few: {large[:5]}')
        self.transform = transform
        self.pad = pad
        # --drop_channels: these channels are blanked (set to 0, "no
        # interaction") in their half of every image before pad/resize, exactly
        # as search does it for a checkpoint whose meta lists them.
        self.channels_present = channels_present(drop_channels)
        self.level = level # class, fold, superfamily or family
        self.new_size = new_size

        level_col = {'class': 'SCOPeClass', 'fold': 'SCOPeFold',
                     'superfamily': 'SCOPeSuperfamily', 'family': 'SCOPeFamily'}
        col = level_col.get(self.level, 'SCOPeFamily')

        # Look up annotation label for each image file
        self.label_names = []
        missing = []
        for file in self.files:
            bname = os.path.splitext(os.path.basename(file))[0]
            row = self.annot_frame[self.annot_frame['SCOPeID'] == bname]
            if len(row) == 0:
                missing.append(bname)
                self.label_names.append(None)
            else:
                self.label_names.append(row.iloc[0][col])

        if missing:
            print(f'WARNING: {len(missing)} image(s) not found in TSV annotations '
                  f'and will be excluded. First few: {missing[:5]}')

        # Drop files with no annotation
        paired = [(f, l) for f, l in zip(self.files, self.label_names) if l is not None]
        if not paired:
            raise RuntimeError(
                f'No images matched any entry in the TSV SCOPeID column. '
                f'Check that image basenames (without extension) match the SCOPeID values.')
        self.files, self.label_names = zip(*paired)
        self.files, self.label_names = list(self.files), list(self.label_names)

        if names_to_labels is None:
            # Train mode: optionally exclude named classes
            if exclude_classes:
                excluded_set = set(exclude_classes)
                unknown = excluded_set - set(self.label_names)
                if unknown:
                    print(f'WARNING: --exclude_classes named class(es) not found in data: '
                          + ', '.join(sorted(unknown)))
                paired = [(f, l) for f, l in zip(self.files, self.label_names)
                          if l not in excluded_set]
                if not paired:
                    raise RuntimeError('All classes were excluded — check --exclude_classes.')
                print(f'Excluding {len(excluded_set - unknown)} named class(es): '
                      + ', '.join(sorted(excluded_set - unknown)))
                self.files, self.label_names = zip(*paired)
                self.files, self.label_names = list(self.files), list(self.label_names)

            # Train mode: optionally exclude classes below the minimum size threshold
            if min_class_size > 0:
                label_counts = {name: self.label_names.count(name)
                                for name in set(self.label_names)}
                excluded = {n for n, c in label_counts.items() if c < min_class_size}
                if excluded:
                    print(f'Excluding {len(excluded)} class(es) with < {min_class_size} samples.')
                    paired = [(f, l) for f, l in zip(self.files, self.label_names)
                              if l not in excluded]
                    if not paired:
                        raise RuntimeError('All classes were excluded — lower min_class_size.')
                    self.files, self.label_names = zip(*paired)
                    self.files, self.label_names = list(self.files), list(self.label_names)

            self.label_names_unique = set(self.label_names)
            self.names_to_labels = {name: i for i, name in enumerate(sorted(self.label_names_unique))}
            self.labels_to_names = {i: name for name, i in self.names_to_labels.items()}
        else:
            # Eval mode: reuse the train mapping; drop samples for unseen classes
            unknown = set(self.label_names) - set(names_to_labels.keys())
            if unknown:
                print(f'Dropping {len(unknown)} eval class(es) not in training set '
                      f'(excluded during training): {sorted(unknown)}')
                paired = [(f, l) for f, l in zip(self.files, self.label_names)
                          if l in names_to_labels]
                self.files, self.label_names = zip(*paired)
                self.files, self.label_names = list(self.files), list(self.label_names)
            self.label_names_unique = set(self.label_names)
            self.names_to_labels = names_to_labels
            self.labels_to_names = {v: k for k, v in names_to_labels.items()}

        self.labels = [self.names_to_labels[n] for n in self.label_names]

        self.emit_hierarchy = emit_hierarchy
        if emit_hierarchy:
            hierarchy_cols = {'class': 'SCOPeClass', 'fold': 'SCOPeFold',
                               'superfamily': 'SCOPeSuperfamily', 'family': 'SCOPeFamily'}
            # One row lookup per file, all four columns pulled from it -- SCOPE_LEVELS
            # order (coarse->fine) is what HierarchicalTripletLoss's nesting assumption
            # relies on: same family implies same superfamily/fold/class since all
            # four values come from the same annotation row.
            per_level_names = {lvl: [] for lvl in SCOPE_LEVELS}
            for file in self.files:
                bname = os.path.splitext(os.path.basename(file))[0]
                row = self.annot_frame[self.annot_frame['SCOPeID'] == bname].iloc[0]
                for lvl in SCOPE_LEVELS:
                    per_level_names[lvl].append(row[hierarchy_cols[lvl]])

            if min_family_size > 0:
                family_names = per_level_names['family']
                family_counts = {name: family_names.count(name) for name in set(family_names)}
                keep_mask = [family_counts[name] >= min_family_size for name in family_names]
                n_excluded = len(keep_mask) - sum(keep_mask)
                if n_excluded:
                    n_families_excluded = sum(1 for c in family_counts.values() if c < min_family_size)
                    print(f'Excluding {n_excluded} image(s) from {n_families_excluded} '
                          f'family(ies) with < {min_family_size} members (--min_family_size).')
                self.files = [f for f, keep in zip(self.files, keep_mask) if keep]
                self.label_names = [l for l, keep in zip(self.label_names, keep_mask) if keep]
                self.labels = [l for l, keep in zip(self.labels, keep_mask) if keep]
                for lvl in SCOPE_LEVELS:
                    per_level_names[lvl] = [n for n, keep in zip(per_level_names[lvl], keep_mask) if keep]
                if not self.files:
                    raise RuntimeError('All samples were excluded by --min_family_size -- lower the threshold.')

            self.hierarchy_names_to_labels = {
                lvl: {name: i for i, name in enumerate(sorted(set(per_level_names[lvl])))}
                for lvl in SCOPE_LEVELS
            }
            self.hierarchy_labels = [
                tuple(self.hierarchy_names_to_labels[lvl][per_level_names[lvl][i]]
                      for lvl in SCOPE_LEVELS)
                for i in range(len(self.files))
            ]

    def get_pad(self, curr_size: int, target_size: int):
        d = target_size - curr_size
        if d <= 0: return (0, 0) # no need to pad
        p1 = d // 2
        p2 = d - p1
        return (p1, p2)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        img_name = self.files[idx]
        if self.emit_hierarchy:
            label = torch.tensor(self.hierarchy_labels[idx], dtype=torch.int64)
        else:
            label = torch.tensor(self.labels[idx])
        if self.pad:
            # PIL, not plt.imread: matplotlib returns uint8 [0,255] for JPEG but
            # float32 [0,1] for PNG, so the gray pad below would land 128x out of
            # range on PNG input and ToTensor (which rescales uint8 but not float)
            # would pass it straight through. convert('RGB') also drops any alpha
            # channel and matches pad_to_size() in measure_similarity_v2.py.
            image = np.array(Image.open(img_name).convert('RGB'))
            if not all(self.channels_present):
                image = mask_channels(image, self.channels_present)
            H, W = image.shape[0], image.shape[1]
            DH, DW = self.new_size, self.new_size # desired height / width
            padding = (self.get_pad(H, DH), self.get_pad(W, DW), (0, 0))
            image = np.pad(image, padding, constant_values=128) # pad with gray
        else:
            image = Image.open(img_name).convert('RGB')
            if not all(self.channels_present):
                image = Image.fromarray(mask_channels(np.array(image), self.channels_present))
            image = image.resize((self.new_size, self.new_size))
            image = np.array(image)
        if self.transform:
            image = self.transform(image)
        return image, label


class ConvNet(nn.Module):
    """From-scratch CNN: 4 conv blocks (3→64→128→256→256) + GAP + FC.

    Uses BatchNorm after every conv layer for stable small-dataset training.
    Global Average Pooling makes the architecture input-size agnostic.
    Dropout (p=0.5) is applied in the FC layers only.
    """
    def __init__(self, num_classes):
        super().__init__()

        def _block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
            )

        self.block1 = _block(3,   64)
        self.block2 = _block(64,  128)
        self.block3 = _block(128, 256)
        self.block4 = _block(256, 256)
        self.gap = nn.AdaptiveAvgPool2d(1)  # (batch, 256, 1, 1)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def features(self, x):
        """The 256-d pooled feature, which search uses as the embedding (Img2Vec
        strips fc1 and fc2)."""
        x = self.block4(self.block3(self.block2(self.block1(x))))
        return self.gap(x).view(x.size(0), -1)  # flatten: (batch, 256)

    def forward(self, x):
        x = self.features(x)
        x = F.dropout(F.relu(self.fc1(x)), p=0.5, training=self.training)
        x = self.fc2(x)
        return x


def build_vit(num_classes, num_unfrozen_blocks=2):
    """Pretrained ViT-B/16 with the classification head replaced.

    ViT-B/16 uses fixed, learned positional embeddings sized for a 224x224
    input split into 16x16 patches, so it cannot accept the variable-size
    padded inputs the CNN/ResNet18 paths use -- the caller must resize
    proteograms to exactly 224x224 (see the --model == 'vit' handling in
    __main__, which forces --resize and a 224x224 input grid; --max_image_size
    still only sets the size cutoff for which proteins are included).

    Only the last `num_unfrozen_blocks` of the 12 transformer encoder blocks
    are trainable (along with the final encoder LayerNorm and the new head);
    the patch embedding, class token, positional embedding, and earlier
    blocks are frozen. ViT-B/16 has ~86M parameters and, unlike a CNN, no
    convolutional inductive bias (locality/translation invariance) to help
    it generalise from a small dataset -- fully unfreezing the backbone
    overfits quickly on datasets of only a few thousand proteograms. Keeping
    most of the backbone frozen preserves the general ImageNet-pretrained
    features while limiting how much the model can memorise the (small)
    training set.
    """
    model = tv_models.vit_b_16(weights=tv_models.ViT_B_16_Weights.IMAGENET1K_V1)
    total_blocks = len(model.encoder.layers)
    num_unfrozen_blocks = max(0, min(num_unfrozen_blocks, total_blocks))
    trainable_block_prefixes = tuple(
        f'encoder.layers.encoder_layer_{i}'
        for i in range(total_blocks - num_unfrozen_blocks, total_blocks)
    )
    for name, param in model.named_parameters():
        if name.startswith('encoder.ln') or name.startswith(trainable_block_prefixes):
            continue
        param.requires_grad = False
    in_features = model.heads.head.in_features
    model.heads = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_resnet18(num_classes, pretrained=True, freeze_layers=()):
    """ResNet18 with the classification head replaced.

    pretrained=True (default): ImageNet-initialised with every layer trainable
    (freeze_layers=() by default; earlier models froze layer1). Proteograms encode
    distance-matrix geometry that looks nothing like ImageNet, so even the first
    filters may need to adapt. The backbone still trains at 0.1x the head LR, and
    regularisation comes from AdamW weight decay rather than freezing.
    pretrained=False: random init (weights=None) with NO freezing — freezing
    random weights makes no sense; the whole network must train. Used as the
    from-scratch control that isolates the proteogram signal from ImageNet
    transfer. A Dropout is inserted before the final linear layer in both cases.
    """
    weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.resnet18(weights=weights)
    if pretrained:
        for name, param in model.named_parameters():
            if any(name.startswith(layer) for layer in freeze_layers):
                param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes),
    )
    return model


class MultiHeadResNet18(nn.Module):
    """ResNet18 with the main classification head plus auxiliary heads for
    coarser SCOPe levels, all reading the same 512-d pooled feature (--aux_heads).

    The main head is the wrapped ResNet's own fc, so `self.base` is exactly the
    model build_resnet18() returns: saving `self.base.state_dict()` gives a
    checkpoint with the usual keys that search (Img2Vec) loads unchanged. The
    auxiliary heads only shape the shared feature during training and are not
    saved.

    forward(x) returns {level: logits} for the main level and each aux level.
    """

    def __init__(self, base, main_level, aux_sizes):
        super().__init__()
        self.base = base
        self.main_level = main_level
        in_features = base.fc[1].in_features
        self.aux = nn.ModuleDict({
            lvl: nn.Sequential(nn.Dropout(0.5), nn.Linear(in_features, n))
            for lvl, n in aux_sizes.items()
        })

    def features(self, x):
        b = self.base
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        return torch.flatten(b.avgpool(x), 1)

    def forward(self, x):
        f = self.features(x)
        out = {self.main_level: self.base.fc(f)}
        for lvl, head in self.aux.items():
            out[lvl] = head(f)
        return out


def build_resnet18_embedding(embed_dim, pretrained=True, freeze_layers=()):
    """ResNet18 with the classification head replaced by an embedding projection,
    for hierarchy-aware triplet training (see
    proteogram.v2.losses.HierarchicalTripletLoss). Same pretrained/freezing
    policy as build_resnet18 (see there for the from-scratch control). Cosine
    similarity is scale-invariant, so no explicit L2-normalize layer is baked
    into the model; normalization happens inside the loss and compute_val_patk.
    """
    weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.resnet18(weights=weights)
    if pretrained:
        for name, param in model.named_parameters():
            if any(name.startswith(layer) for layer in freeze_layers):
                param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, embed_dim),
    )
    return model


def compute_val_patk(model, val_loader, device, k=5):
    """Retrieval Precision@K on a validation split, per SCOPe level, using the
    split itself as the search corpus (each query's own embedding excluded
    from its own top-K).

    Used both as the --loss triplet_hierarchy early-stopping metric (family
    level) and for per-level logging every epoch.

    Returns dict {level: mean P@K} keyed by SCOPE_LEVELS.
    """
    model.eval()
    embeddings, hierarchy = [], []
    with torch.no_grad():
        for data, hlabels in val_loader:
            data = data.to(device)
            emb = F.normalize(model(data), dim=1)
            embeddings.append(emb.cpu())
            hierarchy.append(hlabels)
    embeddings = torch.cat(embeddings, dim=0)
    hierarchy = torch.cat(hierarchy, dim=0)

    k = min(k, embeddings.size(0) - 1)
    sim = embeddings @ embeddings.T
    sim.fill_diagonal_(float('-inf'))  # exclude self-hit
    topk_idx = sim.topk(k, dim=1).indices  # (N, k)

    results = {}
    for level_idx, level in enumerate(SCOPE_LEVELS):
        query_vals = hierarchy[:, level_idx].unsqueeze(1)       # (N, 1)
        neighbor_vals = hierarchy[topk_idx, level_idx]          # (N, k)
        matches = (neighbor_vals == query_vals).float().mean(dim=1)
        results[level] = matches.mean().item()
    return results


def resnet18_features(model, x):
    """The pooled feature search uses as the embedding (Img2Vec strips the
    classification head): 512-d for a plain ResNet18 or a MultiHeadResNet18,
    256-d for the from-scratch ConvNet."""
    if isinstance(model, (MultiHeadResNet18, ConvNet)):
        return model.features(x)
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    return torch.flatten(model.avgpool(x), 1)


def val_remote_superfamily(model, val_loader, superfamilies, families, device, k=10):
    """Remote capped Precision@K at superfamily level on the validation set,
    searched against itself, as in evaluate_methods_v2.py: each query's own
    family (itself included) is removed from the ranking, and its score is
    tp / min(R_remote, K), where R_remote = val proteins in the query's
    superfamily but another family. Queries with R_remote = 0 are skipped.
    Similarity is cosine on the pooled feature, as in search.

    `superfamilies` and `families` are label lists in val_loader order (it
    must not shuffle). Returns (macro, pooled, n_queries): macro averages
    within each superfamily first, so every superfamily counts equally.
    """
    model.eval()
    embeddings = []
    with torch.no_grad():
        for data, _ in val_loader:
            embeddings.append(F.normalize(resnet18_features(model, data.to(device)), dim=1).cpu())
    emb = torch.cat(embeddings)
    sf_codes = {s: i for i, s in enumerate(sorted(set(superfamilies)))}
    fam_codes = {f: i for i, f in enumerate(sorted(set(families)))}
    sf = torch.tensor([sf_codes[s] for s in superfamilies])
    fam = torch.tensor([fam_codes[f] for f in families])
    if emb.size(0) != len(sf):
        raise RuntimeError(f'Validation retrieval got {emb.size(0)} embeddings for '
                           f'{len(sf)} labels.')

    same_sf = sf[:, None] == sf[None, :]
    same_fam = fam[:, None] == fam[None, :]
    r_remote = (same_sf & ~same_fam).sum(dim=1)
    sim = (emb @ emb.T).masked_fill(same_fam, float('-inf'))
    kk = min(k, sim.size(1))
    top_sim, top_idx = sim.topk(kk, dim=1)
    # Masked (own-family) entries can fill the top K when few candidates
    # remain; they are not remote hits, so drop them.
    tp = ((sf[top_idx] == sf[:, None]) & torch.isfinite(top_sim)).sum(dim=1)
    keep = r_remote > 0
    if not keep.any():
        raise RuntimeError('No validation protein has a same-superfamily protein from another '
                           'family, so remote superfamily retrieval cannot be scored.')
    scores = tp[keep].double() / torch.clamp(r_remote[keep], max=k).double()
    per_sf = pd.Series(scores.numpy()).groupby(sf[keep].numpy()).mean()
    return float(per_sf.mean()), float(scores.mean()), int(keep.sum())


def plot_triplet_curves(training_loss, val_patk_history, fig_path, level='family'):
    """Plot train triplet loss and validation Precision@K on twin y-axes
    (different scales/units, so a shared axis would be misleading)."""
    epochs = range(1, len(training_loss) + 1)
    val_metric = [d[level] for d in val_patk_history]
    fig, ax1 = plt.subplots()
    ax1.plot(epochs, training_loss, color='tab:blue', label='Train triplet loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Train loss', color='tab:blue')
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_metric, color='tab:orange', label=f'Val P@K ({level})')
    ax2.set_ylabel(f'Val Precision@K ({level})', color='tab:orange')
    fig.suptitle('Hierarchical Triplet Training')
    fig.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f'Loss/P@K curve saved to {fig_path}')


def train_model_triplet(model, train_loader, val_loader, optimizer, criterion, epochs,
                        patience=None, device=torch.device('cpu'), eval_k=5,
                        early_stop_level='family'):
    """Train an embedding model with HierarchicalTripletLoss.

    Early stopping and best-weight selection use validation Precision@K at
    `early_stop_level` (default 'family', the level cross-entropy struggles
    with most -- see assets/tmp/future_opportunities.md) rather than a loss
    value: triplet loss magnitude isn't comparable across epochs/margin
    settings the way classification loss is, but P@K is the metric we
    actually care about downstream.

    `early_stop_level` may be one of SCOPE_LEVELS to optimize a single level,
    or 'mean' to optimize the average P@K across all four -- useful when
    family alone plateaus/declines early while fold and superfamily are still
    improving, which would otherwise restore a checkpoint that isn't actually
    best for the levels you care about.
    """
    model.to(device)
    criterion.to(device)
    training_loss = []
    val_patk_history = []

    best_val_patk = -1.0
    best_weights = None
    best_epoch = -1
    epochs_no_improve = 0

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, mode='max')

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_pos_dist = 0.0
        running_neg_dist = 0.0
        running_valid_frac = 0.0
        n_batches = 0
        for data, hierarchy_labels in train_loader:
            data = data.to(device)
            hierarchy_labels = hierarchy_labels.to(device)
            optimizer.zero_grad()
            embeddings = model(data)
            loss, stats = criterion(embeddings, hierarchy_labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            running_pos_dist += stats.get('mean_hardest_pos_dist', float('nan'))
            running_neg_dist += stats.get('mean_hardest_neg_dist', float('nan'))
            running_valid_frac += stats.get('valid_anchor_frac', float('nan'))
            n_batches += 1
        train_loss = running_loss / max(n_batches, 1)
        training_loss.append(train_loss)
        # Diagnostic for embedding collapse: if pos/neg dist both -> 0, the
        # model is mapping everything to (nearly) the same point rather than
        # learning real structure -- the batch-hard loss can plateau at a
        # constant value (~base_margin + the largest active margin) even
        # though the embedding itself has stopped being useful.
        mean_pos_dist = running_pos_dist / max(n_batches, 1)
        mean_neg_dist = running_neg_dist / max(n_batches, 1)
        mean_valid_frac = running_valid_frac / max(n_batches, 1)

        val_patk = compute_val_patk(model, val_loader, device, k=eval_k)
        val_patk_history.append(val_patk)
        primary = (np.mean(list(val_patk.values())) if early_stop_level == 'mean'
                  else val_patk[early_stop_level])

        lr_before = optimizer.param_groups[0]['lr']
        scheduler.step(primary)
        lr_after = optimizer.param_groups[0]['lr']

        improved = primary > best_val_patk
        if improved:
            best_val_patk = primary
            if patience is not None:
                best_weights = copy.deepcopy(model.state_dict())
                best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        suffix = ''
        if patience is not None:
            suffix = ' | *' if improved else f' | (no improvement {epochs_no_improve}/{patience})'
        if lr_after < lr_before:
            suffix += f' | LR reduced: {lr_before:.2e} → {lr_after:.2e}'
        patk_str = ' '.join(f'{lvl}={val_patk[lvl]:.3f}' for lvl in SCOPE_LEVELS)
        stats_str = (f'| pos_dist={mean_pos_dist:.3f} neg_dist={mean_neg_dist:.3f} '
                    f'valid_anchor_frac={mean_valid_frac:.2f}')
        # If train_loader's batch_sampler is a HierarchicalPKSampler with
        # stratification on, report how effective it's actually being:
        # - paired_frac: fraction of drawn families that share their stratum
        #   with another drawn family in the same batch, i.e. actually have a
        #   same-stratum-different-family negative to mine. This is the one
        #   that matters -- low means the chosen --triplet_stratify_level
        #   branches too shallowly (e.g. most superfamilies contain only one
        #   family) to produce useful pairs most of the time, even though...
        # - topup_frac stays low/zero -- it only measures running out of
        #   distinct strata entirely, a rarer, coarser failure mode.
        sampler = getattr(train_loader, 'batch_sampler', None)
        if sampler is not None and not np.isnan(getattr(sampler, 'paired_frac', float('nan'))):
            stats_str += f' paired_frac={sampler.paired_frac:.2f} topup_frac={sampler.topup_frac:.2f}'
        print(f'Epoch {epoch:>4d}: train loss: {train_loss:.6f}  val P@{eval_k}: {patk_str}  '
              + stats_str + suffix)

        if patience is not None and epochs_no_improve >= patience:
            print(f'Early stopping at epoch {epoch} — no val P@{eval_k} ({early_stop_level}) '
                  f'improvement for {patience} epochs.')
            break

    if patience is not None and best_weights is not None:
        print(f'Restoring best weights (val P@{eval_k} {early_stop_level}: {best_val_patk:.4f})')
        model.load_state_dict(best_weights)
    return model, training_loss, val_patk_history, best_epoch + 1


def train_model(model, train_loader, val_loader, optimizer, epochs,
                patience=None, device=torch.device('cpu'), retrieval_fn=None,
                retrieval_name='val retrieval', stop_on_retrieval=False,
                acc_heads=None):
    """Train a classifier, tracking train and val loss each epoch.

    Val accuracy is also logged every epoch from the val-phase forward pass
    (no extra pass). `acc_heads` lists (name, output_key, target_col) for each
    head to score, as in select_head; the first entry is the main head, which
    also gets a balanced accuracy (mean per-label recall over the labels present
    in val, so large superfamilies do not dominate). Default: one single-head
    entry. Val labels the model never trained on count as misses.

    When `retrieval_fn` is given, its val retrieval score (higher is better;
    see val_remote_superfamily) is also computed and logged every epoch. The
    early-stopping metric is val loss, or that score when `stop_on_retrieval`
    is set; the LR schedule follows the same metric. If `patience` is set,
    training halts when the metric has not improved for that many consecutive
    epochs, and the best weights are restored. If `patience` is None, all
    epochs run and no weight restoration is performed.

    Returns (model, training_loss, val_loss_history, epochs_trained, summary),
    where summary holds the kept epoch's val loss and retrieval scores.
    """
    model.to(device)
    training_loss = []
    val_loss_history = []
    summary = {}

    if stop_on_retrieval and retrieval_fn is None:
        raise ValueError('stop_on_retrieval needs a retrieval_fn.')
    use_retrieval = stop_on_retrieval
    metric_name = retrieval_name if use_retrieval else 'val loss'
    best_score =-float('inf') if use_retrieval else float('inf')
    best_weights = None
    best_epoch = -1
    epochs_no_improve = 0

    # LR scheduler uses its own patience (independent of early stopping patience)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, mode='max' if use_retrieval else 'min')

    loaders = {'train': train_loader, 'val': val_loader}
    if acc_heads is None:
        acc_heads = [('val_acc', None, None)]

    for epoch in range(epochs):
        epoch_losses = {}
        correct = {name: 0 for name, _, _ in acc_heads}
        n_val = 0
        main_pred, main_true = [], []
        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()
            running_loss = 0.0
            n_batches = 0
            with torch.set_grad_enabled(phase == 'train'):
                for data, target in loaders[phase]:
                    data, target = data.to(device), target.to(device)
                    optimizer.zero_grad()
                    output = model(data)
                    loss = loss_criteria(output, target)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                    else:
                        for i, (name, key, col) in enumerate(acc_heads):
                            logits, labels = select_head(output, target, key, col)
                            pred = logits.argmax(dim=1)
                            correct[name] += int((pred == labels).sum())
                            if i == 0:
                                n_val += int(labels.numel())
                                main_pred.append(pred.cpu())
                                main_true.append(labels.cpu())
                    running_loss += loss.item()
                    n_batches += 1
            epoch_losses[phase] = running_loss / n_batches

        acc_stats = {name: correct[name] / n_val for name, _, _ in acc_heads} if n_val else {}
        if main_true:
            yp, yt = torch.cat(main_pred), torch.cat(main_true)
            recalls = [float((yp[yt == c] == c).float().mean()) for c in torch.unique(yt)]
            acc_stats['val_bacc'] = sum(recalls) / len(recalls)
        acc_str = ''
        if acc_stats:
            main_name = acc_heads[0][0]
            acc_str = f'  val acc: {acc_stats[main_name]:.4f} (balanced {acc_stats["val_bacc"]:.4f}'
            acc_str += ''.join(f', {name[len("val_acc_"):]} {acc_stats[name]:.4f}'
                               for name, _, _ in acc_heads[1:])
            acc_str += ')'

        retrieval_str = ''
        epoch_stats = {'epoch': epoch + 1, 'val_loss': epoch_losses['val'], **acc_stats}
        if retrieval_fn is not None:
            r_macro, r_pooled, n_scored = retrieval_fn(model)
            retrieval_str = f'  {retrieval_name}: {r_macro:.4f} (pooled {r_pooled:.4f}, n={n_scored})'
            epoch_stats.update(val_retrieval=r_macro, val_retrieval_pooled=r_pooled)
        if use_retrieval:
            score = r_macro
            improved = score > best_score
        else:
            score = epoch_losses['val']
            improved = score < best_score

        lr_before = optimizer.param_groups[0]['lr']
        scheduler.step(score)
        lr_after = optimizer.param_groups[0]['lr']

        training_loss.append(epoch_losses['train'])
        val_loss_history.append(epoch_losses['val'])

        if improved:
            best_score = score
            if patience is not None:
                best_weights = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                summary = epoch_stats
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if patience is None:
            summary = epoch_stats  # no restoration: the last epoch is kept

        suffix = ''
        if patience is not None:
            suffix = ' | *' if improved else f' | (no improvement {epochs_no_improve}/{patience})'
        if lr_after < lr_before:
            suffix += f' | LR reduced: {lr_before:.2e} → {lr_after:.2e}'
        print(f'Epoch {epoch:>4d}: train loss: {epoch_losses["train"]:.6f}  '
              f'val loss: {epoch_losses["val"]:.6f}' + acc_str + retrieval_str + suffix)

        if patience is not None and epochs_no_improve >= patience:
            print(f'Early stopping at epoch {epoch} — no {metric_name} improvement for {patience} epochs.')
            break

    if patience is not None and best_weights is not None:
        print(f'Restoring best weights ({metric_name}: {best_score:.6f})')
        model.load_state_dict(best_weights)
    return model, training_loss, val_loss_history, best_epoch + 1, summary

def write_prefix_list(indices, full_dataset, path, label):
    """Write the file-name prefixes (SCOPeIDs) for the given dataset indices,
    one per line, to path -- the same format --test_list reads back."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        for i in indices:
            f.write(os.path.splitext(os.path.basename(full_dataset.files[i]))[0] + '\n')
    print(f'{label} set file prefixes written to {path}')


def split_train_test(full_dataset, generator):
    """Split a PyTorch Dataset object into train and test sets"""
    total_size = len(full_dataset)
    train_size = int(total_size * 0.7)
    test_size = total_size - train_size
    train_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, test_size],
        generator=generator
    )
    return train_dataset, test_dataset

def select_head(outputs, targets, output_key=None, target_col=None):
    """For multi-head models (--aux_heads): pick one head's logits from the
    {level: logits} output and the matching column of the (B, 4) hierarchy
    labels. Single-head models pass through unchanged."""
    if output_key is not None:
        outputs = outputs[output_key]
    if target_col is not None:
        targets = targets[:, target_col]
    return outputs, targets


def head_accuracy(model, loader, output_key, target_col, device=torch.device('cpu')):
    """Top-1 accuracy (%) and sample count of one head of a multi-head model."""
    correct, total = 0, 0
    model.eval()
    model.to(device)
    with torch.no_grad():
        for data, targets in loader:
            data, targets = data.to(device), targets.to(device)
            outputs, targets = select_head(model(data), targets, output_key, target_col)
            correct += int((outputs.argmax(dim=1) == targets).sum())
            total += int(targets.numel())
    return (100.0 * correct / total if total else float('nan')), total


def get_accuracies(model, test_loader, class_names, labels_to_names, device=torch.device('cpu'),
                   output_key=None, target_col=None):
    """Accuracies per class, classification report, and AUC-ROC.

    output_key/target_col: for multi-head models (--aux_heads), which head to
    score and which hierarchy-label column holds its targets (see select_head)."""
    correct_pred = {classname: 0 for classname in class_names}
    total_pred = {classname: 0 for classname in class_names}
    total_correct = 0
    len_data = len(test_loader)
    y_pred = []
    y_test = []
    y_scores = []
    model.eval()
    model.to(device)
    with torch.no_grad():
        for (data, targets) in test_loader:
            data, targets = data.to(device), targets.to(device)
            outputs, targets = select_head(model(data), targets, output_key, target_col)
            probs = torch.softmax(outputs, dim=1)
            _, predictions = torch.max(outputs, 1)
            y_scores.append(probs.cpu().numpy())
            # collect the correct predictions for each class
            for label, prediction in zip(targets, predictions):
                if label == prediction:
                    total_correct += 1
                    correct_pred[labels_to_names[int(label)]] += 1
                total_pred[labels_to_names[int(label)]] += 1
                y_pred.append(labels_to_names[int(prediction)])
                y_test.append(labels_to_names[int(label)])

    # Print accuracy for each class -- but skip the per-class dump when there
    # are many classes (e.g. fold/family level), where it's just noise.
    if len(class_names) > 50:
        print(f'Per-class accuracies suppressed ({len(class_names)} classes > 50).')
    else:
        for classname, correct_count in correct_pred.items():
            try:
                accuracy = 100 * float(correct_count) / total_pred[classname]
                print(f'Accuracy for class: {classname:5s} is {accuracy:.1f} %')
            except ZeroDivisionError:
                print(f'No samples in test set for class: {classname}')
    overall_accuracy_str = f"{100 * float(total_correct) / len_data:.1f}"
    print(f'Overall accuracy: {overall_accuracy_str} %')

    print('\nAdditional Classification Report:')
    print(classification_report(y_test, y_pred))

    name_to_int = {v: k for k, v in labels_to_names.items()}
    y_test_int = np.array([name_to_int[n] for n in y_test])
    y_scores_arr = np.vstack(y_scores)
    num_score_cols = y_scores_arr.shape[1]

    # One-vs-rest ROC AUC, computed per class over its own softmax column and
    # averaged, rather than via roc_auc_score(..., multi_class='ovr') on the
    # full score matrix. With a fixed --test_list (e.g. reused across fold-level
    # runs) the held-out set usually won't contain every class the model was
    # trained on, so y_true has fewer classes than y_score has columns -- and
    # sklearn's multi_class path rejects that mismatch outright. Scoring each
    # present class one-vs-rest sidesteps it and lets us skip classes whose ROC
    # curve is undefined here (no positive samples, or -- degenerately -- no
    # negatives). For a binary model this reduces to the usual single ROC curve
    # (macro == weighted), so no separate 2-class branch is needed.
    n_present = int((np.bincount(y_test_int, minlength=num_score_cols) > 0).sum())
    per_class_auc = []
    per_class_support = []
    for c in range(num_score_cols):
        y_true_bin = (y_test_int == c).astype(int)
        support = int(y_true_bin.sum())
        if support == 0 or support == len(y_test_int):
            # Class absent from the test set, or the only class present: a
            # one-vs-rest ROC AUC can't be defined either way -- skip it.
            continue
        per_class_auc.append(roc_auc_score(y_true_bin, y_scores_arr[:, c]))
        per_class_support.append(support)

    if per_class_auc:
        per_class_auc = np.array(per_class_auc)
        per_class_support = np.array(per_class_support)
        auc_macro = float(per_class_auc.mean())
        auc_weighted = float(np.average(per_class_auc, weights=per_class_support))
        print(f'\nAUC-ROC (one-vs-rest over {len(per_class_auc)} scored class(es); '
              f'{n_present} present in test set, {num_score_cols} in the model)')
        print(f'AUC-ROC (macro):    {auc_macro:.4f}')
        print(f'AUC-ROC (weighted): {auc_weighted:.4f}')
    else:
        print('\nAUC-ROC: not defined (no class had both positive and negative '
              'samples in the test set).')

    return overall_accuracy_str


def view_pred_set(model, test_loader, num_preds, labels_to_names, fig_path,
                  output_key=None, target_col=None):
    """Graph a set of predictions with labels and save plot. output_key/
    target_col select one head of a multi-head model (see select_head)."""
    predictions = []
    images = []
    labels = []
    with torch.no_grad():
        cnt = 1
        for (data, target) in test_loader:
            images.append(data)
            outputs, target = select_head(model(data), target, output_key, target_col)
            labels.append(target[0])
            _, predicted = torch.max(outputs, 1)
            predictions.append(predicted[0])

            if cnt == num_preds:
                break
            cnt += 1

    for i in range(num_preds):
        plot_row = max(1, int(num_preds/2))
        plt.subplot(2, plot_row, i + 1)
        img = images[i]
        npimg = img.numpy()
        npimg = np.squeeze(npimg, axis=0)
        npimg = npimg / 2 + 0.5
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.axis('off')
        
        color = "green"
        pred = int(predictions[i].numpy())
        label = int(labels[i].numpy())
        name = labels_to_names[label]
        if label != pred:
            color = "red"
        plt.title(name, color=color)

    plt.suptitle('Objects Found by Model', size=20)
    plt.savefig(fig_path)

def load_model(model_path, classes, image_size):
    """Load the ConvNet model from disk."""
    model = ConvNet(classes, image_size)
    ConvNet.load_state_dict(torch.load(model_path))
    return model

def plot_losses(training_loss, val_loss, fig_path):
    """Plot training and validation loss curves on the same axes and save to file."""
    epochs = range(1, len(training_loss) + 1)
    plt.figure()
    plt.plot(epochs, training_loss, label='Train loss')
    plt.plot(epochs, val_loss, label='Val loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f'Loss curve saved to {fig_path}')

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class FocalLoss(nn.Module):
    """Multi-class focal loss: FL = -(1 - p_t)^gamma * log(p_t).

    gamma=0 reduces to standard cross-entropy. gamma=2 is the value used in
    the original RetinaNet paper and is a reasonable starting point.
    label_smoothing is applied to the underlying cross-entropy term.
    """
    def __init__(self, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, label_smoothing=self.label_smoothing, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class TransformedSubset(Dataset):
    """Wraps a Subset and applies a transform, allowing train/eval subsets to use different augmentations."""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description="Train CNN on Proteograms.")
    parser.add_argument('--data_dir', '-d',
                        type=str,
                        default=None,
                        help="Root directory containing all proteogram images (flat layout, "
                             "no train/eval subdirectories). Overrides training_data_dir in config.yml.")
    parser.add_argument("--epochs", "-e",
                        type=int,
                        help="Number of training epochs.")
    parser.add_argument("--batch_size", "-b",
                        type=int,
                        default=16,
                        help="Training batch size.")
    parser.add_argument("--lr", "-l",
                        type=float,
                        help="Training learning rate.")
    parser.add_argument('--model', '-m',
                        choices=['cnn', 'resnet18', 'vit'],
                        default='cnn',
                        help="Model architecture: 'cnn' (from-scratch 4-block ConvNet), "
                             "'resnet18' (pretrained ResNet18 fine-tuning), or 'vit' "
                             "(pretrained ViT-B/16 fine-tuning). Note: 'vit' forces --resize "
                             "and a fixed 224x224 input grid (overriding --input_size; "
                             "--max_image_size still sets which proteins are included), "
                             "since ViT-B/16's positional embeddings require a fixed input "
                             "shape and cannot use the padded/variable-size inputs the other "
                             "two architectures accept. Default: cnn.")
    parser.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True,
                        help="Initialise the ResNet18 backbone from ImageNet weights (default) "
                             "or, with --no-pretrained, from scratch (random init). From-scratch "
                             "trains the whole network (no layer freezing) at a uniform learning "
                             "rate instead of the pretrained differential LR -- it is the control "
                             "that isolates the proteogram signal from ImageNet transfer. Only "
                             "affects --model resnet18 (the from-scratch ConvNet is already random "
                             "init; ViT ignores this). Default: pretrained.")
    parser.add_argument('--vit_unfrozen_blocks',
                        type=int,
                        default=2,
                        help="Number of trailing ViT-B/16 transformer encoder blocks (out of "
                             "12) to leave trainable during fine-tuning; the patch embedding, "
                             "class token, positional embedding, and earlier blocks are frozen. "
                             "Only used when --model vit. Lower values reduce overfitting risk "
                             "on small datasets at the cost of less backbone adaptation. "
                             "Default: 2.")
    parser.add_argument('--overwrite', '-o',
                        action='store_true',
                        help="Recreate / overwrite model")    
    parser.add_argument('--resize',
                        action='store_true',
                        help="Resize images to new_size instead of padding. "
                             "Default is to pad with gray, which preserves the "
                             "1-pixel-per-residue-pair semantic of proteograms.")
    parser.add_argument('--verbose', '-v',
                        action='store_true',
                        help="Verbose output and logging.")
    parser.add_argument('--tsv_file', '-t',
                        type=str,
                        default=None,
                        help="Path to the TSV annotations file. Defaults to "
                             "ProteogramData_SCOP_RCSB_PDBe_AnnotationsLookup.tsv "
                             "in the proteograms directory.")
    parser.add_argument('--patience',
                        type=int,
                        default=None,
                        help="Early stopping patience: stop after this many epochs "
                             "with no improvement in the --early_stop_metric (val loss by "
                             "default) and restore the best weights. Omit to disable early "
                             "stopping.")
    parser.add_argument('--early_stop_metric',
                        choices=['val_loss', 'remote_superfamily'],
                        default='val_loss',
                        help="For --loss ce/focal: what selects the best epoch and drives the "
                             "LR schedule. 'val_loss' (default) is the classification loss. "
                             "'remote_superfamily' is retrieval: remote capped Precision@K at "
                             "superfamily level on the validation set searched against itself "
                             "(own family removed; K = --early_stop_k), averaged per superfamily "
                             "as in evaluate_methods_v2.py, using the pooled feature and cosine "
                             "similarity that search uses. Needs --model resnet18 and val "
                             "superfamilies with more than one family, e.g. the held-out-family "
                             "val list.")
    parser.add_argument('--early_stop_k',
                        type=int,
                        default=10,
                        help="K for --early_stop_metric remote_superfamily. Default: 10.")
    parser.add_argument('--label_smoothing',
                        type=float,
                        default=0.1,
                        help="Label smoothing for --loss ce/focal (main and auxiliary heads). "
                             "Smoothing tends to raise accuracy but can make the features worse "
                             "for retrieval; 0 turns it off. Default: 0.1.")
    parser.add_argument('--sampling',
                        choices=['natural', 'balanced'],
                        default='natural',
                        help="How training batches are drawn for --loss ce/focal. 'natural' "
                             "(default) shuffles the training set, so large labels are seen "
                             "more often. 'balanced' oversamples with replacement so every "
                             "--level label is drawn equally often.")
    parser.add_argument('--seed',
                        type=int,
                        default=0,
                        help="Random seed used for the train/val/test split and all stochastic "
                             "operations. Change to produce a different reproducible split (default: 0).")
    parser.add_argument('--val_size',
                        type=float,
                        default=0.15,
                        help="Fraction of images to hold out as validation "
                             "set for early stopping (default: 0.15).")
    parser.add_argument('--test_size',
                        type=float,
                        default=0.15,
                        help="Fraction of images to hold out as the final held-out test set (default: 0.15).")
    parser.add_argument('--save_test_list',
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Save the list of held-out test set image file prefixes "
                             "(one SCOPeID per line) to a .lst file for later reference "
                             "(e.g. to reuse the same test set via --test_list). Default: "
                             "on; pass --no-save_test_list to skip.")
    parser.add_argument('--save_train_list',
                        action='store_true',
                        help="Also save the list of train set image file prefixes "
                             "(one SCOPeID per line) to a .lst file (default: off).")
    parser.add_argument('--test_list',
                        type=str,
                        default=None,
                        help="Path to a file of test/eval protein prefixes (one SCOPeID per "
                             "line, e.g. as written by --save_test_list). When given, the "
                             "held-out test set is exactly the eligible proteograms whose prefix "
                             "is in this list (instead of a random --test_size split), and "
                             "train/val are a random split of the remaining eligible proteograms "
                             "(--val_size is then the validation fraction of that remainder). "
                             "--test_size is ignored. Lets you repeat training against the same "
                             "fixed test set across runs. Combine with --val_list to fix both.")
    parser.add_argument('--val_list',
                        type=str,
                        default=None,
                        help="Path to a file of validation protein prefixes (one SCOPeID per "
                             "line), e.g. the held-out-family val list written by "
                             "scripts/utilities/create_heldout_family_list.py. When given, the "
                             "validation set (used for early stopping and best-checkpoint "
                             "selection) is exactly the eligible proteograms in this list "
                             "instead of a random --val_size split. With --test_list as well, "
                             "train is everything eligible in neither list; without it, the "
                             "test set is a random split of the remainder (--test_size is then "
                             "the test fraction of that remainder). Must not overlap --test_list.")
    parser.add_argument('--train_list',
                        type=str,
                        default=None,
                        help="Path to a file of training protein prefixes (one SCOPeID per "
                             "line), e.g. from create_heldout_family_list.py --clean_split. "
                             "Requires --test_list and --val_list. Only the listed proteins "
                             "are loaded, the lists define the label set, and --min_class_size "
                             "is ignored. Every val/test label must have training proteins.")
    parser.add_argument('--max_image_size',
                        type=int,
                        default=200,
                        help="Residue/pixel cutoff: exclude any proteogram larger than this "
                             "(equivalent to filtering by max sequence length). Also the default "
                             "target grid size when --input_size is not given. In pad mode this "
                             "is both the cutoff and the pad target (so nothing exceeds the grid); "
                             "in --resize mode it is purely the inclusion cutoff, and you can set a "
                             "smaller --input_size to resize large proteins down. Default: 200.")
    parser.add_argument('--input_size',
                        type=int,
                        default=None,
                        help="Square target grid (pixels) each proteogram is padded/resized to "
                             "before the network. Decouples the model input size from the "
                             "--max_image_size residue cutoff. Defaults to --max_image_size "
                             "(backward compatible). Most useful with --resize: e.g. "
                             "'--max_image_size 750 --resize --input_size 256' includes proteins "
                             "up to 750 residues but resizes them down to an efficient 256x256. "
                             "In pad mode --input_size must be >= --max_image_size (padding cannot "
                             "shrink an image larger than the grid).")
    parser.add_argument('--drop_channels',
                        type=str,
                        default=None,
                        help="Comma-separated proteogram channels to blank (set to 0) in every "
                             "train/val/test image, for channel ablation: "
                             f"{', '.join(CHANNEL_NAMES)}. Upper half: VdW attractive (R), VdW "
                             "repulsive (G), hydrophobicity difference (B, 'distance'); lower half: "
                             "electrostatic attractive (R), electrostatic repulsive (G), hydrophobicity "
                             "mean (B, 'hydrophobicity'). "
                             "Recorded in the checkpoint meta so search blanks the same channels.")
    parser.add_argument('--exclude_classes', '-x',
                        type=str,
                        default=None,
                        help="Comma-separated list of SCOPe class names to exclude "
                             "from training and evaluation (e.g. 'j,h'). "
                             "Useful for removing very small or low-quality classes.")
    parser.add_argument('--level',
                        choices=['class', 'fold', 'superfamily', 'family'],
                        default='class',
                        help="SCOPe hierarchy level to use as the classification target. "
                             "'class' is the highest (broadest) level; 'family' is the lowest "
                             "(finest). Default: class.")
    parser.add_argument('--min_class_size',
                        type=int,
                        default=20,
                        help="Exclude classes with fewer than this many samples to avoid extreme "
                             "class imbalance. Default: 20.")
    parser.add_argument('--loss',
                        choices=['ce', 'focal', 'triplet_hierarchy'],
                        default='ce',
                        help="Loss function: 'ce' (cross-entropy with label smoothing), "
                             "'focal' (focal loss, good for hard/imbalanced examples), or "
                             "'triplet_hierarchy' (hierarchy-aware batch-hard triplet loss "
                             "with margins scaled by SCOPe hierarchy distance -- trains an "
                             "embedding model directly for retrieval instead of a classifier "
                             "for one --level; only supported with --model resnet18). Default: ce.")
    parser.add_argument('--focal_gamma',
                        type=float,
                        default=2.0,
                        help="Focusing parameter gamma for focal loss (ignored when --loss=ce). "
                             "gamma=0 reduces to cross-entropy; gamma=2 is the RetinaNet default. "
                             "Default: 2.0.")
    parser.add_argument('--aux_heads',
                        type=str,
                        default=None,
                        help="Comma-separated coarser SCOPe levels to add auxiliary classification "
                             "heads for, e.g. 'fold,class' when training at --level superfamily. "
                             "Each head reads the same pooled feature as the main head (the "
                             "retrieval embedding), and its loss is added with --aux_weights, so "
                             "same-fold superfamilies stay closer together in the embedding. "
                             "Test accuracy is reported per head. The heads are training-only: the "
                             "saved checkpoint holds the backbone and main head in the usual "
                             "format. Only with --model resnet18 and --loss ce/focal. Default: off.")
    parser.add_argument('--aux_weights',
                        type=str,
                        default=None,
                        help="Comma-separated loss weights for --aux_heads, in the same order "
                             "(the main level's weight is 1.0). Default: 0.5 for the first aux "
                             "head, halving for each further one (e.g. 'fold,class' -> 0.5,0.25).")
    parser.add_argument('--embed_dim',
                        type=int,
                        default=128,
                        help="Embedding dimension for --loss triplet_hierarchy. Ignored otherwise. "
                             "Default: 128.")
    parser.add_argument('--triplet_p',
                        type=int,
                        default=16,
                        help="Number of distinct SCOPe families sampled per batch for --loss "
                             "triplet_hierarchy (P in P-K sampling). Ignored otherwise. Default: 16.")
    parser.add_argument('--triplet_k',
                        type=int,
                        default=4,
                        help="Samples per family per batch for --loss triplet_hierarchy (K in "
                             "P-K sampling; must be >= 2 so every anchor has an in-batch "
                             "same-family positive). Effective batch size is triplet_p * "
                             "triplet_k, overriding --batch_size. Ignored otherwise. Default: 4.")
    parser.add_argument('--triplet_base_margin',
                        type=float,
                        default=0.2,
                        help="Base triplet margin for --loss triplet_hierarchy. Ignored otherwise. "
                             "Default: 0.2.")
    parser.add_argument('--triplet_margins',
                        type=str,
                        default='0.0,0.2,0.4,0.6,0.8',
                        help="Comma-separated margins for SCOPe hierarchy distance 0..4 (same "
                             "family, same superfamily, same fold, same class, different class) "
                             "for --loss triplet_hierarchy. Ignored otherwise. "
                             "Default: 0.0,0.2,0.4,0.6,0.8.")
    parser.add_argument('--triplet_eval_k',
                        type=int,
                        default=5,
                        help="K for the validation Precision@K used as the early-stopping metric "
                             "with --loss triplet_hierarchy. Ignored otherwise. Default: 5.")
    parser.add_argument('--min_family_size',
                        type=int,
                        default=None,
                        help="For --loss triplet_hierarchy: exclude SCOPe families with fewer "
                             "than this many samples, so HierarchicalPKSampler's --triplet_k "
                             "positives are always distinct images rather than with-replacement "
                             "duplicates of the same image (a degenerate, near-zero-gradient "
                             "'positive'). Defaults to --triplet_k, the minimum needed to avoid "
                             "duplicates; pass a larger value for more headroom. Ignored otherwise.")
    parser.add_argument('--triplet_families_per_stratum',
                        type=int,
                        default=4,
                        help="For --loss triplet_hierarchy: target number of distinct families "
                             "to draw from each selected --triplet_stratify_level group (fold or "
                             "superfamily) when composing a batch, instead of drawing all "
                             "--triplet_p families uniformly at random. This guarantees batches "
                             "contain same-group-different-family negatives for "
                             "HierarchicalTripletLoss's mid-tier margins to mine, which random "
                             "family sampling rarely produces once there are thousands of families. "
                             "Ignored otherwise. Default: 4.")
    parser.add_argument('--triplet_stratify',
                        action='store_true',
                        help="For --loss triplet_hierarchy: compose batches by drawing "
                             "--triplet_families_per_stratum families from each of a handful of "
                             "--triplet_stratify_level groups first (see HierarchicalPKSampler), "
                             "instead of drawing all --triplet_p families uniformly at random. "
                             "Guarantees batches contain same-group-different-family negatives for "
                             "HierarchicalTripletLoss's mid-tier margins to mine. Off by default "
                             "(uniform random family sampling). Ignored otherwise.")
    parser.add_argument('--triplet_stratify_level',
                        choices=['fold', 'superfamily'],
                        default='fold',
                        help="For --loss triplet_hierarchy with --triplet_stratify: which SCOPe "
                             "level to stratify batch composition by. 'fold' guarantees "
                             "same-fold-different-family negatives (may or may not also share "
                             "superfamily). 'superfamily' guarantees same-superfamily-different-"
                             "family negatives directly -- a narrower, more targeted signal for "
                             "the superfamily/family margins specifically, at the cost of less "
                             "fold-level negative coverage. Ignored otherwise. Default: fold.")
    parser.add_argument('--triplet_early_stop_level',
                        choices=list(SCOPE_LEVELS) + ['mean'],
                        default='family',
                        help="For --loss triplet_hierarchy: which validation Precision@K to use "
                             "for early stopping and best-checkpoint selection. 'mean' averages "
                             "P@K across all four SCOPe levels -- useful when family alone "
                             "plateaus/declines early while fold/superfamily are still improving, "
                             "which would otherwise select a checkpoint that isn't actually best "
                             "for the levels you care about. Ignored otherwise. Default: family.")
    args = parser.parse_args()

    # Validated channel names, in CHANNELS order (raises on a typo).
    _present = channels_present(args.drop_channels)
    drop_list = [n for n, keep in zip(CHANNEL_NAMES, _present) if not keep]
    if drop_list:
        if len(drop_list) == len(CHANNEL_NAMES):
            raise ValueError('--drop_channels would blank every channel.')
        print(f'Channel ablation: blanking {", ".join(drop_list)} in every image.')

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.loss == 'triplet_hierarchy' and args.model != 'resnet18':
        raise ValueError("--loss triplet_hierarchy currently only supports --model resnet18.")
    if args.loss == 'triplet_hierarchy' and args.min_family_size is None:
        # Default to triplet_k: below this, HierarchicalPKSampler must sample a
        # family with replacement to fill a batch, producing duplicate-image
        # "positives" instead of genuinely different structures.
        args.min_family_size = args.triplet_k
        print(f'--min_family_size not set, defaulting to --triplet_k ({args.triplet_k})')

    config = read_yaml('config.yml')
    root_dir = args.data_dir or config['training_data_dir']
    # Energy scaling of these images (rescale_energy_channels.py writes
    # energy_scaling.json into the folder). None = the per-image default. It is
    # saved in the checkpoint meta so query-time Proteograms are scaled the same
    # way, and tags the model file so schemes don't overwrite each other.
    energy_scaling = read_energy_scaling(root_dir)
    if energy_scaling:
        print(f"Energy scaling: {energy_scaling['scheme']} ({ENERGY_SCALING_FILE} in {root_dir})")
    # Tagged whenever the folder has a scaling file, p99 included: a p99 control
    # rebuilt from a new MD run must not share a file name with (and so be
    # skipped for, or overwrite) a model trained on the original images.
    _energy_tag = f"_energy-{energy_scaling['scheme']}" if energy_scaling else ''
    # Get level from command line or config, with command line taking precedence. Default to 'class' if neither is provided.
    level = args.level or config.get('scope_level', 'class')

    # Auxiliary heads (--aux_heads): {level: loss weight}, main level excluded.
    aux_weights = {}
    if args.aux_heads:
        aux_levels = [l.strip() for l in args.aux_heads.split(',') if l.strip()]
        if args.model != 'resnet18':
            raise ValueError('--aux_heads currently only supports --model resnet18.')
        if args.loss == 'triplet_hierarchy':
            raise ValueError('--aux_heads is for --loss ce/focal; triplet_hierarchy already '
                             'uses every SCOPe level.')
        bad = [l for l in aux_levels if l not in SCOPE_LEVELS or l == 'family']
        if bad:
            raise ValueError(f'--aux_heads levels must be class, fold or superfamily; got {bad}.')
        if level in aux_levels:
            raise ValueError(f'--aux_heads includes the main --level ({level}); list only the '
                             f'extra levels.')
        if len(set(aux_levels)) != len(aux_levels):
            raise ValueError(f'--aux_heads lists a level twice: {aux_levels}.')
        if args.aux_weights:
            weights = [float(w) for w in args.aux_weights.split(',')]
            if len(weights) != len(aux_levels):
                raise ValueError(f'--aux_weights has {len(weights)} value(s) for '
                                 f'{len(aux_levels)} --aux_heads level(s).')
        else:
            weights = [0.5 / 2 ** i for i in range(len(aux_levels))]
        aux_weights = dict(zip(aux_levels, weights))
    elif args.aux_weights:
        raise ValueError('--aux_weights needs --aux_heads.')

    if args.early_stop_metric != 'val_loss':
        if args.loss == 'triplet_hierarchy':
            raise ValueError('--early_stop_metric is for --loss ce/focal; triplet_hierarchy '
                             'already stops on retrieval (--triplet_early_stop_level).')
        if args.model not in ('resnet18', 'cnn'):
            raise ValueError('--early_stop_metric remote_superfamily needs --model resnet18 or cnn.')
        if args.early_stop_k < 1:
            raise ValueError('--early_stop_k must be at least 1.')
        if args.patience is None:
            print('NOTE: without --patience, all epochs run and the last epoch is kept; '
                  '--early_stop_metric then only drives the LR schedule.')
    if not 0.0 <= args.label_smoothing < 1.0:
        raise ValueError('--label_smoothing must be in [0, 1).')

    if args.epochs:
        epochs = args.epochs
    elif 'num_epochs' in config:
        epochs = config['num_epochs']
    else:
        raise ValueError("Number of epochs must be specified via command line or config.yml")
    if args.lr:
        lr = args.lr
    elif 'learning_rate' in config:
        lr = config['learning_rate']
    else:
        raise ValueError("Learning rate must be specified via command line or config.yml")
    if args.batch_size:
        batch_size = args.batch_size
    elif 'batch_size' in config:
        batch_size = config['batch_size']
    else:
        raise ValueError("Batch size must be specified via command line or config.yml")
    # Write the resolved value back so every later use of args.batch_size (the
    # val/test DataLoaders) sees it too -- otherwise, when --batch_size is
    # omitted and only config.yml's batch_size is set, args.batch_size stays
    # None and DataLoader(..., batch_size=None) silently disables automatic
    # batching, yielding unbatched (C,H,W) samples instead of (N,C,H,W).
    args.batch_size = batch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Target grid the network sees. Decoupled from the --max_image_size residue
    # cutoff: --input_size sets the grid, defaulting to --max_image_size so
    # existing commands are unchanged.
    image_resize = args.input_size if args.input_size else args.max_image_size

    # In pad mode the grid must be at least as large as the cutoff, or an
    # included image bigger than the grid can't be padded down to it (padding
    # never shrinks), producing mismatched shapes the DataLoader can't batch.
    # Resize mode has no such constraint -- any size is squashed to the grid.
    if not args.resize and image_resize < args.max_image_size:
        raise ValueError(
            f'--input_size ({image_resize}) is smaller than --max_image_size '
            f'({args.max_image_size}) in pad mode. Padding cannot shrink images larger '
            f'than the grid. Use --resize to downscale large proteins, or set '
            f'--input_size >= --max_image_size.')

    # ViT-B/16 has fixed, learned positional embeddings sized for a 224x224 input
    # (16x16 patches), so it cannot accept the padded/variable-size images the
    # CNN and ResNet18 paths use. Always resize (never pad) to exactly 224x224
    # for the ViT path, regardless of what was passed via --resize/--input_size.
    if args.model == 'vit':
        if not args.resize:
            print('ViT-B/16 requires resizing (not padding) to a fixed input size; '
                  'forcing --resize.')
            args.resize = True
        if image_resize != 224:
            print(f'ViT-B/16 requires 224x224 input; overriding input grid from '
                  f'{image_resize} to 224.')
            image_resize = 224
    if image_resize != args.max_image_size:
        print(f'Input grid {image_resize}x{image_resize} '
              f'({"resize" if args.resize else "pad"} mode); residue cutoff '
              f'--max_image_size={args.max_image_size}.')

    # ResNet18 was trained with ImageNet normalisation (standardize input images to the same distribution as the data the model was pre-trained on)
    # so the pretrained feature detectors remain valid. The ConvNet was not pretrained, so it doesn't strictly require ImageNet normalisation, but applying the same normalisation to both models allows for a more controlled comparison.
    _imagenet_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                          std=[0.229, 0.224, 0.225])
    # Augmentation is off: color and sharpness changes have no clear physical
    # meaning for proteograms. Uncomment to restore it for older-run comparisons.
    _augment = [
        # transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)], p=0.1),
        # transforms.RandomApply([transforms.RandomAdjustSharpness(sharpness_factor=2)], p=0.1),
    ]

    if args.model == 'resnet18':
        transform_train = transforms.Compose([transforms.ToTensor()] + _augment + [_imagenet_norm])
        transform_eval  = transforms.Compose([transforms.ToTensor(), _imagenet_norm])
    else:
        transform_train = transforms.Compose([transforms.ToTensor()] + _augment + [_imagenet_norm])
        transform_eval  = transforms.Compose([transforms.ToTensor(), _imagenet_norm])
    
    tsv_file = args.tsv_file or os.path.join(
        root_dir, '..', 'ProteogramData_SCOP_RCSB_PDBe_AnnotationsLookup_AllSCOPe208.tsv')

    exclude_classes = [c.strip() for c in args.exclude_classes.split(',')] \
        if args.exclude_classes else None

    # Load the full dataset without transforms so each split can use its own augmentation policy.
    # https://docs.pytorch.org/docs/stable/notes/randomness.html
    g = torch.Generator()
    g.manual_seed(args.seed)

    include_ids = None
    if args.train_list:
        if not (args.test_list and args.val_list):
            raise ValueError('--train_list requires both --test_list and --val_list.')
        include_ids = set()
        for path in (args.train_list, args.test_list, args.val_list):
            with open(path) as f:
                include_ids |= {line.strip() for line in f if line.strip()}
        print(f'--train_list: loading only the {len(include_ids)} listed proteins; '
              f'--min_class_size is ignored.')

    full_dataset = ProteogramDataset(
        tsv_file=tsv_file,
        root_dir=root_dir,
        level=args.level,
        new_size=image_resize,
        pad=not args.resize,
        transform=None,
        # exclude classes with fewer than this many samples to avoid extreme class imbalance
        min_class_size=0 if args.train_list else args.min_class_size,
        include_ids=include_ids,
        min_image_size=20,
        max_image_size=args.max_image_size,
        exclude_classes=exclude_classes,
        drop_channels=args.drop_channels,
        # Hierarchy labels (B, 4) also feed the --aux_heads losses.
        emit_hierarchy=(args.loss == 'triplet_hierarchy' or bool(aux_weights)),
        min_family_size=(args.min_family_size if args.loss == 'triplet_hierarchy' else 0))

    if aux_weights:
        # The main head's targets come from the hierarchy column for `level`,
        # while accuracy reporting names them via labels_to_names -- the two
        # numberings must agree (both are sorted label names over the same files).
        if full_dataset.hierarchy_names_to_labels[level] != full_dataset.names_to_labels:
            raise RuntimeError(f'Hierarchy label numbering for {level} does not match the '
                               f'main label numbering; cannot train --aux_heads.')

    all_indices = list(range(len(full_dataset)))
    labels = full_dataset.labels

    def _split_off(indices, fraction, what):
        """Stratified split of `indices`, returning (rest, split_off). Falls back to
        an unstratified split if some label has < 2 members in `indices` (which
        sklearn's stratify can't handle) -- e.g. after a held-out-family list has
        taken most of a small label."""
        pool_labels = [labels[i] for i in indices]
        stratify = pool_labels
        if min(np.bincount(pool_labels)[np.unique(pool_labels)]) < 2:
            print(f'WARNING: some label has < 2 proteograms left for the {what} split; '
                  f'splitting without stratification.')
            stratify = None
        return train_test_split(indices, test_size=fraction,
                                random_state=args.seed, stratify=stratify)

    if args.test_list or args.val_list:
        # Static test and/or val sets: each is the eligible proteograms whose
        # prefix is in its list, and whichever is not given is a random split of
        # the remainder. Prefixes are matched against each file's
        # basename-without-extension, the same form --save_test_list writes. Lets
        # a run reproduce an exact test set (and, with --val_list, an exact
        # validation set -- e.g. held-out families, so early stopping selects
        # for generalization to unseen families rather than in-distribution fit).
        def _prefix(i):
            return os.path.splitext(os.path.basename(full_dataset.files[i]))[0]

        def _indices_from_list(path, flag):
            with open(path) as f:
                wanted = {line.strip() for line in f if line.strip()}
            found = [i for i in all_indices if _prefix(i) in wanted]
            missing = wanted - {_prefix(i) for i in found}
            if missing:
                print(f'WARNING: {len(missing)} prefix(es) from {flag} not found among '
                      f'eligible proteograms (excluded by the current filters, or absent from '
                      f'--data_dir). Those proteins will NOT be used. '
                      f'First few: {sorted(missing)[:5]}')
            if not found:
                raise RuntimeError(f'{flag} matched no eligible proteograms — check that its '
                                   'prefixes correspond to files in --data_dir and survive the '
                                   'active filters (min_class_size/min_family_size/max_image_size).')
            return found

        test_indices = _indices_from_list(args.test_list, '--test_list') if args.test_list else None
        val_indices = _indices_from_list(args.val_list, '--val_list') if args.val_list else None
        if test_indices is not None and val_indices is not None:
            overlap = set(test_indices) & set(val_indices)
            if overlap:
                raise RuntimeError(f'--test_list and --val_list share {len(overlap)} eligible '
                                   f'proteogram(s), e.g. {sorted(_prefix(i) for i in overlap)[:5]}.')
        fixed = set(test_indices or []) | set(val_indices or [])
        if args.train_list:
            pool_indices = _indices_from_list(args.train_list, '--train_list')
            overlap = set(pool_indices) & fixed
            if overlap:
                raise RuntimeError(f'--train_list shares {len(overlap)} proteogram(s) with '
                                   f'--test_list/--val_list, e.g. '
                                   f'{sorted(_prefix(i) for i in overlap)[:5]}.')
        else:
            pool_indices = [i for i in all_indices if i not in fixed]
        if not pool_indices:
            raise RuntimeError('--test_list/--val_list cover every eligible proteogram — no '
                               'data left for training.')

        if val_indices is None:
            if not (0.0 < args.val_size < 1.0):
                raise ValueError('--val_size must be in (0, 1) when using --test_list.')
            train_indices, val_indices = _split_off(pool_indices, args.val_size, 'val')
            note = f'val = {args.val_size:.0%} of remainder; --test_size ignored'
        elif test_indices is None:
            if not (0.0 < args.test_size < 1.0):
                raise ValueError('--test_size must be in (0, 1) when using --val_list.')
            train_indices, test_indices = _split_off(pool_indices, args.test_size, 'test')
            note = f'test = {args.test_size:.0%} of remainder; --val_size ignored'
        else:
            train_indices = pool_indices
            note = '--test_size/--val_size ignored'
        sources = ', '.join(f'{name} from {os.path.basename(path)}'
                            for name, path in (('train', args.train_list),
                                               ('test', args.test_list), ('val', args.val_list))
                            if path)
        print(f'Static split ({sources}; seed={args.seed}): {len(train_indices)} train / '
              f'{len(val_indices)} val / {len(test_indices)} test (held-out) ({note}).')

        # Labels missing from train can't be learned; with held-out lists built
        # by create_heldout_family_list.py this shouldn't happen, so flag it.
        train_label_set = {labels[i] for i in train_indices}
        unseen = {labels[i] for i in val_indices + test_indices} - train_label_set
        if unseen:
            names = sorted(full_dataset.labels_to_names[l] for l in unseen)[:5]
            if args.train_list:
                raise RuntimeError(f'{len(unseen)} label(s) in val/test have no proteins in '
                                   f'--train_list, e.g. {names}.')
            print(f'WARNING: {len(unseen)} label(s) in val/test have no training examples: {names}')
    else:
        train_val_indices, test_indices = train_test_split(
            all_indices,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=[labels[i] for i in all_indices])

        # val fraction relative to the train+val pool
        val_fraction = args.val_size / (1.0 - args.test_size)
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=val_fraction,
            random_state=args.seed,
            stratify=[labels[i] for i in train_val_indices])
        print(f'Stratified split (seed={args.seed}): '
              f'{len(train_indices)} train / {len(val_indices)} val / {len(test_indices)} test (held-out)')

    # File-name tag for the class-size rule actually applied.
    size_tag = f'min_class_size{args.min_class_size}'
    if args.train_list:
        size_tag = f'min_train{min(Counter(labels[i] for i in train_indices).values())}'

    train_split = TransformedSubset(Subset(full_dataset, train_indices), transform_train)
    val_split   = TransformedSubset(Subset(full_dataset, val_indices),   transform_eval)
    test_split  = TransformedSubset(Subset(full_dataset, test_indices),  transform_eval)

    # --sampling balanced: WeightedRandomSampler oversamples small labels so each
    # epoch sees a balanced label distribution. 'natural' just shuffles.
    sampler = None
    if args.sampling == 'balanced' and args.loss != 'triplet_hierarchy':
        train_labels = [full_dataset.labels[i] for i in train_indices]
        label_counts = torch.bincount(torch.tensor(train_labels))
        class_weights = torch.where(
            label_counts > 0, 1.0 / label_counts.float(), torch.zeros_like(label_counts.float()))
        sample_weights = [class_weights[lbl].item() for lbl in train_labels]
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_weights, num_samples=len(sample_weights), replacement=True,
            generator=g)
    print(f'Training sampling: {args.sampling}' if args.loss != 'triplet_hierarchy'
          else 'Training sampling: HierarchicalPKSampler (--sampling ignored)')

    # Val retrieval (remote superfamily capped P@K) is logged every epoch for
    # ResNet18 CE/focal runs whenever the val set can score it, and is the
    # early-stopping metric with --early_stop_metric remote_superfamily. It
    # needs each val protein's superfamily and family in val_loader order.
    track_retrieval = False
    if args.model in ('resnet18', 'cnn') and args.loss != 'triplet_hierarchy':
        annot = full_dataset.annot_frame.drop_duplicates('SCOPeID').set_index('SCOPeID')
        val_ids = [os.path.splitext(os.path.basename(full_dataset.files[i]))[0]
                   for i in val_indices]
        val_sf = annot.loc[val_ids, 'SCOPeSuperfamily'].astype(str).tolist()
        val_fam = annot.loc[val_ids, 'SCOPeFamily'].astype(str).tolist()
        fams_per_sf = {}
        for s, f in zip(val_sf, val_fam):
            fams_per_sf.setdefault(s, set()).add(f)
        n_sf_scorable = sum(len(fs) > 1 for fs in fams_per_sf.values())
        track_retrieval = n_sf_scorable > 0
        if args.early_stop_metric == 'remote_superfamily':
            if not track_retrieval:
                raise RuntimeError('--early_stop_metric remote_superfamily: no val superfamily '
                                   'has more than one family, so there is nothing to score.')
            print(f'Early stopping on remote superfamily capped P@{args.early_stop_k} over '
                  f'{len(val_ids)} val proteins ({n_sf_scorable} superfamilies with more than '
                  f'one family in val).')
        elif track_retrieval:
            print(f'Logging val remote superfamily capped P@{args.early_stop_k} each epoch '
                  f'({n_sf_scorable} scorable superfamilies); early stopping uses val loss.')

    class_names = full_dataset.label_names_unique

    if args.loss == 'triplet_hierarchy':
        if args.triplet_k < 2:
            raise ValueError(f'--triplet_k must be >= 2 so every anchor has an in-batch '
                              f'same-family positive (got {args.triplet_k}).')
        family_level_idx = SCOPE_LEVELS.index('family')
        stratify_level_idx = SCOPE_LEVELS.index(args.triplet_stratify_level)
        train_family_labels = [full_dataset.hierarchy_labels[i][family_level_idx]
                                for i in train_indices]
        train_stratum_labels = [full_dataset.hierarchy_labels[i][stratify_level_idx]
                                for i in train_indices]
        pk_sampler = HierarchicalPKSampler(train_family_labels, p=args.triplet_p,
                                           k=args.triplet_k,
                                           stratum_labels=train_stratum_labels if args.triplet_stratify else None,
                                           families_per_stratum=args.triplet_families_per_stratum,
                                           seed=args.seed)
        strat_note = (f'by {args.triplet_stratify_level}, '
                      f'{args.triplet_families_per_stratum} families/{args.triplet_stratify_level} target'
                      if args.triplet_stratify else 'disabled (pass --triplet_stratify to enable)')
        print(f'HierarchicalPKSampler: P={args.triplet_p} families x K={args.triplet_k} '
              f'samples/family = batch size {args.triplet_p * args.triplet_k}, '
              f'{len(pk_sampler)} batches/epoch (overrides --batch_size), stratification: {strat_note}')
        train_loader = DataLoader(train_split,
                                  batch_sampler=pk_sampler,
                                  worker_init_fn=seed_worker)
    else:
        train_loader = DataLoader(train_split,
                                  batch_size=args.batch_size,
                                  # shuffle and sampler are mutually exclusive
                                  shuffle=sampler is None,
                                  sampler=sampler,
                                  worker_init_fn=seed_worker)
    # Must not shuffle: val_remote_superfamily pairs embeddings with labels by order.
    val_loader = DataLoader(val_split,
                            batch_size=args.batch_size,
                            shuffle=False,
                            worker_init_fn=seed_worker,
                            generator=g)
    retrieval_fn = None
    if track_retrieval:
        def retrieval_fn(m):
            return val_remote_superfamily(m, val_loader, val_sf, val_fam, device,
                                          k=args.early_stop_k)
    test_loader = DataLoader(test_split,
                             batch_size=1 if args.loss != 'triplet_hierarchy' else args.batch_size,
                             shuffle=False,
                             worker_init_fn=seed_worker,
                             generator=g)

    num_classes = len(class_names)
    print(f'Number of classes: {num_classes}')

    output_dir = os.path.dirname(os.path.abspath(root_dir))

    if args.loss == 'triplet_hierarchy':
        # Embedding model: no classification head, trained directly for cosine
        # retrieval -- see proteogram/v2/losses.py for why (P@K is the actual
        # target, not per-level classification accuracy).
        model = build_resnet18_embedding(args.embed_dim, pretrained=args.pretrained)
        # Uniform LR from scratch; differential (gentle backbone) when pretrained.
        backbone_lr = args.lr * 0.1 if args.pretrained else args.lr
        backbone_params = [p for n, p in model.named_parameters() if 'fc' not in n and p.requires_grad]
        head_params = list(model.fc.parameters())
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': backbone_lr},
            {'params': head_params,     'lr': args.lr},
        ], weight_decay=1e-3)
        print(f'ResNet18 (embedding, dim={args.embed_dim}, '
              f'{"pretrained" if args.pretrained else "from scratch"}): '
              f'backbone LR={backbone_lr:.2e}, head LR={args.lr:.2e}')

        margins = tuple(float(x) for x in args.triplet_margins.split(','))
        loss_criteria = HierarchicalTripletLoss(margins=margins, base_margin=args.triplet_base_margin)
        print(f'Loss: HierarchicalTripletLoss(margins={margins}, base_margin={args.triplet_base_margin})')

        model, training_loss, val_patk_history, epochs_trained = train_model_triplet(
                            model,
                            train_loader=train_loader,
                            val_loader=val_loader,
                            optimizer=optimizer,
                            criterion=loss_criteria,
                            epochs=args.epochs,
                            patience=args.patience,
                            device=device,
                            eval_k=args.triplet_eval_k,
                            early_stop_level=args.triplet_early_stop_level)

        test_patk = compute_val_patk(model, test_loader, device, k=args.triplet_eval_k)
        print(f'\nHeld-out test set Precision@{args.triplet_eval_k}:')
        for lvl in SCOPE_LEVELS:
            print(f'  {lvl:12s}: {test_patk[lvl]:.4f}')

        _grid_tag = f'input{image_resize}_{"resize" if args.resize else "pad"}'
        _scratch_tag = '' if args.pretrained else '_scratch'
        suffix = (f'_{args.model}{_scratch_tag}_lr{lr}_bs{args.triplet_p * args.triplet_k}_e{epochs_trained}_'
                  f'seed{args.seed}_max_image_size{args.max_image_size}_{_grid_tag}_'
                  f'{size_tag}_loss-triplet_hierarchy{_energy_tag}_'
                  f'embeddim{args.embed_dim}_famPatK{test_patk["family"]:.3f}')

        # 'mean' isn't a per-epoch dict key (val_patk_history entries are keyed
        # by SCOPE_LEVELS only) -- fall back to plotting family in that case.
        plot_level = args.triplet_early_stop_level if args.triplet_early_stop_level != 'mean' else 'family'
        plot_triplet_curves(training_loss, val_patk_history, level=plot_level,
                            fig_path=os.path.join(output_dir, f'loss_curves{suffix}.png'))

        model_file = config.get('model_file_prefix', 'scope_proteogram_model') + suffix + '.pt'
        model_path = os.path.join(output_dir, model_file)

        if os.path.exists(model_path) and not args.overwrite:
            print(f'Model file {model_path} exists and overwrite not set, not saving model.')
        else:
            # Self-describing format -- state_dict alone is indistinguishable
            # from a classifier checkpoint (both are a bare fc.1.weight/fc.1.bias
            # Sequential(Dropout, Linear) head), so Img2Vec (proteogram/v2/
            # image_similarity.py) needs the meta to know fc is the trained
            # embedding projection, not a head to strip.
            torch.save({
                'state_dict': model.state_dict(),
                # Recorded so search-time preprocessing (measure_similarity_v2.py /
                # query_similar_proteins.py) matches training automatically -- a
                # mismatch silently crops or reframes proteins at the wrong scale:
                #   input_size     = the GRID the network sees = pad/resize target.
                #   max_image_size = the residue/pixel cutoff (largest protein the
                #                    model saw); used only for the query-length
                #                    cutoff, which differs from the grid in
                #                    --resize + --input_size runs.
                #   resize         = whether proteograms were resized (vs padded).
                # For older/coupled runs (no --input_size) these two sizes are
                # equal. Consumers prefer input_size for the grid, falling back to
                # max_image_size only for legacy checkpoints that predate it.
                'meta': {'kind': 'embedding', 'architecture': 'resnet18',
                         'embed_dim': args.embed_dim,
                         'energy_scaling': energy_scaling,
                         'input_size': image_resize,
                         'max_image_size': args.max_image_size,
                         'resize': args.resize,
                         'pretrained': args.pretrained},
            }, model_path)
            print(f'Saved model to {model_path}')

        if args.save_test_list:
            write_prefix_list(test_indices, full_dataset,
                              os.path.join(output_dir, f"test_list_for_model_{suffix}.lst"), 'Test')
        if args.save_train_list:
            write_prefix_list(train_indices, full_dataset,
                              os.path.join(output_dir, f"train_list_for_model_{suffix}.lst"), 'Train')

        # No get_accuracies/view_pred_set: there's no classifier head or
        # class_names to report against in embedding mode.

    else:
        if args.model == 'resnet18':
            model = build_resnet18(num_classes, pretrained=args.pretrained)
            # Differential LR only makes sense for a pretrained backbone (adapt it
            # gently, train the new head fast). From scratch, train everything at
            # a uniform rate.
            backbone_lr = args.lr * 0.1 if args.pretrained else args.lr
            if aux_weights:
                aux_sizes = {lvl: len(full_dataset.hierarchy_names_to_labels[lvl])
                             for lvl in aux_weights}
                model = MultiHeadResNet18(model, level, aux_sizes)
                print('Auxiliary heads: ' + ', '.join(
                    f'{lvl} ({n} classes, loss weight {aux_weights[lvl]})'
                    for lvl, n in aux_sizes.items())
                      + f'; main head: {level} ({num_classes} classes, weight 1.0)')
                for lvl, n in aux_sizes.items():
                    if n < 2:
                        print(f'WARNING: the {lvl} head has only {n} class in this data, so '
                              f'it is always right and adds no training signal.')
            # Heads (main fc + any aux heads) train at the full LR, the backbone gently.
            backbone_params = [p for n, p in model.named_parameters()
                               if 'fc' not in n and not n.startswith('aux.') and p.requires_grad]
            head_params = [p for n, p in model.named_parameters()
                           if 'fc' in n or n.startswith('aux.')]
            optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': backbone_lr},
                {'params': head_params,     'lr': args.lr},
            ], weight_decay=1e-3)
            print(f'ResNet18 ({"pretrained" if args.pretrained else "from scratch"}): '
                  f'backbone LR={backbone_lr:.2e}, head LR={args.lr:.2e}')
        elif args.model == 'vit':
            model = build_vit(num_classes, num_unfrozen_blocks=args.vit_unfrozen_blocks)
            # Differential LR: lower rate for pretrained backbone, full rate for new head.
            # Only trainable backbone params (the unfrozen tail blocks + final LayerNorm)
            # are included -- frozen params have requires_grad=False and must be excluded
            # so AdamW doesn't try to step them.
            backbone_params = [p for n, p in model.named_parameters() if 'heads' not in n and p.requires_grad]
            head_params = list(model.heads.parameters())
            optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': args.lr * 0.1},
                {'params': head_params,     'lr': args.lr},
            ], weight_decay=1e-3)
            print(f'ViT-B/16: backbone LR={args.lr * 0.1:.2e}, head LR={args.lr:.2e}, '
                  f'last {args.vit_unfrozen_blocks} of 12 encoder blocks trainable')
        else:
            model = ConvNet(num_classes)
            optimizer = optim.Adam(model.parameters(), lr=args.lr)
            print(f'ConvNet (from scratch): LR={args.lr:.2e}')

        if args.loss == 'focal':
            loss_criteria = FocalLoss(gamma=args.focal_gamma, label_smoothing=args.label_smoothing)
            print(f'Loss: FocalLoss(gamma={args.focal_gamma}, label_smoothing={args.label_smoothing})')
        else:
            loss_criteria = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
            print(f'Loss: CrossEntropyLoss(label_smoothing={args.label_smoothing})')
        if aux_weights:
            # train_model() reads the module-level loss_criteria, so wrapping it
            # here is all the training loop needs.
            loss_criteria = MultiLevelCELoss({level: 1.0, **aux_weights}, loss_criteria)
            print('Total loss = ' + ' + '.join(
                f'{w}*{lvl}' for lvl, w in {level: 1.0, **aux_weights}.items())
                  + ' (val loss for LR schedule/early stopping is this total)')
        # Multi-head models return {level: logits}; score the main head against
        # its column of the (B, 4) hierarchy labels.
        main_key = level if aux_weights else None
        main_col = SCOPE_LEVELS.index(level) if aux_weights else None
        stop_on_retrieval = args.early_stop_metric == 'remote_superfamily'
        acc_heads = [('val_acc', main_key, main_col)] + [
            (f'val_acc_{lvl}', lvl, SCOPE_LEVELS.index(lvl)) for lvl in aux_weights]
        model, training_loss, val_loss, epochs_trained, val_summary = train_model(model,
                            train_loader=train_loader,
                            val_loader=val_loader,
                            optimizer=optimizer,
                            epochs=args.epochs,
                            patience=args.patience,
                            device=device,
                            retrieval_fn=retrieval_fn,
                            retrieval_name=f'val remote sf cP@{args.early_stop_k}',
                            stop_on_retrieval=stop_on_retrieval,
                            acc_heads=acc_heads)
        # One parseable line for batch summaries (e.g. scripts/v2/tune_min_train20.sh).
        print('VAL_SUMMARY ' + ' '.join(
            f'{k}={v:.6f}' if isinstance(v, float) else f'{k}={v}'
            for k, v in val_summary.items()))

        overall_accuracy = get_accuracies(model,
                       test_loader,
                       class_names,
                       full_dataset.labels_to_names,
                       output_key=main_key, target_col=main_col)

        aux_test_accuracy = {}
        if aux_weights:
            print('\nTest accuracy per head:')
            for lvl in [level] + list(aux_weights):
                acc, n = head_accuracy(model, test_loader, lvl, SCOPE_LEVELS.index(lvl))
                n_cls = len(full_dataset.hierarchy_names_to_labels[lvl])
                role = 'main' if lvl == level else f'aux, weight {aux_weights[lvl]}'
                print(f'  {lvl:<12} ({role}; {n_cls} classes): {acc:.1f} % of {n} test proteins')
                if lvl != level:
                    aux_test_accuracy[lvl] = round(acc, 2)

        loss_tag = f'focal_g{args.focal_gamma}' if args.loss == 'focal' else 'ce'
        if aux_weights:
            loss_tag += '_aux-' + '-'.join(f'{lvl}{w:g}' for lvl, w in aux_weights.items())
        # Non-default settings only, so earlier file names keep their form.
        if args.label_smoothing != 0.1:
            loss_tag += f'_ls{args.label_smoothing:g}'
        if stop_on_retrieval:
            loss_tag += f'_es-rsf{args.early_stop_k}'
        if args.sampling != 'natural':
            loss_tag += f'_{args.sampling}'
        if drop_list:
            loss_tag += '_drop-' + '-'.join(drop_list)
        loss_tag += _energy_tag
        model_tag = f'{args.model}_unfrozen{args.vit_unfrozen_blocks}' if args.model == 'vit' else args.model
        if args.model == 'resnet18' and not args.pretrained:
            model_tag += '_scratch'
        _grid_tag = f'input{image_resize}_{"resize" if args.resize else "pad"}'
        suffix = f'_{model_tag}_lr{lr}_bs{batch_size}_e{epochs_trained}_seed{args.seed}_max_image_size{args.max_image_size}_{_grid_tag}_{size_tag}_level-{level}_loss{loss_tag}_acc{overall_accuracy}'

        plot_losses(training_loss, val_loss,
                    fig_path=os.path.join(output_dir, f'loss_curves{suffix}.png'))

        model_file = config.get('model_file_prefix', 'scope_proteogram_model') + suffix + '.pt'
        model_path = os.path.join(output_dir, model_file)

        # Save model
        if os.path.exists(model_path) and not args.overwrite:
            print(f'Model file {model_path} exists and overwrite not set, not saving model.')
        else:
            # Self-describing {'state_dict', 'meta'} format so search-time
            # preprocessing (measure_similarity_v2.py / query_similar_proteins.py)
            # matches training automatically -- same grid/resize fields as the
            # embedding path. kind='classifier' tells Img2Vec to recover the
            # architecture by key-sniffing and strip the classification head
            # (penultimate features are the retrieval embedding), rather than
            # keeping fc as an embedding projection. Older bare-state_dict CE
            # checkpoints still load via Img2Vec's key-signature fallback.
            # With --aux_heads only the wrapped ResNet (backbone + main head) is
            # saved: the aux heads are training-only, and this keeps the usual
            # keys so Img2Vec loads it like any other classifier checkpoint.
            meta = {'kind': 'classifier', 'architecture': args.model,
                    'input_size': image_resize,
                    # Fixed energy scale of the training images (None = the
                    # per-image default); query_similar_proteins.py applies it.
                    'energy_scaling': energy_scaling,
                    'max_image_size': args.max_image_size,
                    'resize': args.resize,
                    'pretrained': args.pretrained,
                    # Training settings, for provenance (search ignores them).
                    'label_smoothing': args.label_smoothing,
                    'sampling': args.sampling,
                    'augmentation': bool(_augment),
                    'frozen_layers': [] if args.model == 'resnet18' else None,
                    'early_stop_metric': args.early_stop_metric,
                    'early_stop_k': args.early_stop_k,
                    'val_summary': val_summary,
                    'drop_channels': drop_list}
            if aux_weights:
                meta.update(aux_heads=aux_weights, aux_test_accuracy=aux_test_accuracy)
            torch.save({
                'state_dict': (model.base if aux_weights else model).state_dict(),
                'meta': meta,
            }, model_path)
            print(f'Saved model to {model_path}'
                  + (' (backbone + main head; aux heads not saved)' if aux_weights else ''))

        if args.save_test_list:
            write_prefix_list(test_indices, full_dataset,
                              os.path.join(output_dir, f"test_list_for_model_{suffix}.lst"), 'Test')
        if args.save_train_list:
            write_prefix_list(train_indices, full_dataset,
                              os.path.join(output_dir, f"train_list_for_model_{suffix}.lst"), 'Train')

        view_pred_set(model,
                      test_loader,
                      num_preds=10,
                      labels_to_names=full_dataset.labels_to_names,
                      fig_path=os.path.join(output_dir, f'sample_preds{suffix}.png'),
                      output_key=main_key, target_col=main_col)

