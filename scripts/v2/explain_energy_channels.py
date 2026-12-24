"""Energy-decomposed Grad-CAM attribution for proteogram similarity.

This script generates per-channel attribution maps that answer: "at each
residue pair (i, j), which input channel most influenced the similarity
score?"

Proteogram v2 channel semantics (upper triangle / rotated lower triangle)
--------------------------------------------------------------------------
    Channel 0 (R): VdW attractive  / electrostatic attractive
    Channel 1 (G): VdW repulsive   / electrostatic repulsive
    Channel 2 (B): Cα distance     / hydrophobicity Δ

A channel is therefore *attractive*, *repulsive* or *distance/hydrophobicity*
— not "VdW" or "electrostatic", which each live in only one triangle.

Each output figure has 5 panels:
    1. Original query proteogram
    2. Combined Grad-CAM (WHERE similarity comes from)
    3. Attractive attribution  (R channel)
    4. Repulsive attribution   (G channel)
    5. Distance/hydrophob.     (B channel)

Modes
-----
    --pairs_file: TSV with columns query_id, target_id (one pair per row).
                  IDs match proteogram filename stems (no .png/.jpg
                  extension).  Any proteogram directory works, not only the
                  eval set.

    --auto:       Automatically select pairs from the similarity search
                  results TSV (high-similarity same-fold vs. cross-fold pairs).
                  Useful for generating paper figures without manual selection.

    --top_k_auto: Number of auto-selected pairs per category (default: 5).

    --model_file, --proteograms_dir and --usalign_results default to
    ``model_file``, ``proteograms_for_sim_dir`` and ``usalign_results`` in
    config.yml (``--config``), like explain_similarity.py; flags override.

Usage
-----
    # Explain specific pairs with the model / proteograms from config.yml:
    python explain_energy_channels.py \\
        --pairs_file pairs_to_explain.tsv \\
        --output_dir /data/energy_explanations

    # ... or override them:
    python explain_energy_channels.py \\
        --model_file /data/ranking_resnet18.pt \\
        --proteograms_dir /data/proteograms_v2/eval \\
        --pairs_file pairs_to_explain.tsv \\
        --output_dir /data/energy_explanations

    # Auto-select high/low similarity pairs and explain:
    python explain_energy_channels.py \\
        --model_file /data/ranking_resnet18.pt \\
        --proteograms_dir /data/proteograms_v2/eval \\
        --usalign_results /data/usalign_out_544.tsv \\
        --annotations_tsv /data/ProteogramData_SCOP_RCSB.tsv \\
        --auto \\
        --top_k_auto 5 \\
        --output_dir /data/energy_explanations
"""

import argparse
import os
import sys
from collections import defaultdict
from typing import Optional

import matplotlib
matplotlib.use('agg')
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from proteogram.common import index_proteogram_images, read_yaml
from proteogram.v2.image_similarity import Img2Vec
from proteogram.v2.gradcam import CHANNEL_NAMES, configure_preprocessing_from_meta
from proteogram.v2.masking import embed_array, load_padded_array
from proteogram.v2.shapley import channel_shapley


#: CLI arg → config.yml key used when the arg is not given.
CONFIG_DEFAULTS = {
    'model_file': 'model_file',
    'proteograms_dir': 'proteograms_for_sim_dir',
    'usalign_results': 'usalign_results',
}


# ---------------------------------------------------------------------------
# Pair selection helpers
# ---------------------------------------------------------------------------

def load_pairs_from_file(pairs_file: str) -> list:
    """Load (query_id, target_id) from a two-column TSV."""
    df = pd.read_csv(pairs_file, sep='\t', header=None,
                     names=['query', 'target'])
    return list(zip(df['query'], df['target']))


def auto_select_pairs(
    usalign_tsv: str,
    annot_tsv: str,
    top_k: int = 5,
    proteograms: Optional[dict] = None,
) -> dict:
    """Auto-select interesting protein pairs from USalign results.

    Returns a dict with three categories:
        'same_fold_high_sim':  same SCOP fold, high TM-score (true positives)
        'diff_fold_low_sim':   different fold, low TM-score (true negatives)
        'same_fold_low_sim':   same fold but low TM-score (hard negatives — interesting!)

    If ``proteograms`` (from ``proteogram.common.index_proteogram_images``)
    is given,
    pairs whose query or target has no proteogram there are dropped *before*
    the top-k cut.  Without this a single
    missing structure that sorts to the extreme of a category (e.g. a tiny
    fragment with very low TM-score against everything) can fill all k slots
    and every selected pair is then skipped.
    """

    # Load USalign TM-scores
    us = pd.read_csv(usalign_tsv, sep='\t')
    annot = pd.read_csv(annot_tsv, sep='\t')

    # Build ID → fold lookup
    fold_lookup = dict(zip(annot['SCOPeID'], annot.get('SCOPeFold', annot.get('fold', ''))))

    def extract_id(raw: str) -> str:
        return os.path.splitext(os.path.basename(str(raw)).split(':')[0])[0]

    categories = defaultdict(list)
    for _, row in us.iterrows():
        id1 = extract_id(row['#PDBchain1'])
        id2 = extract_id(row['PDBchain2'])
        tm  = (float(row['TM1']) + float(row['TM2'])) / 2.0
        fold1 = fold_lookup.get(id1, '')
        fold2 = fold_lookup.get(id2, '')
        if not fold1 or not fold2:
            continue
        if proteograms is not None and (id1.lower() not in proteograms
                                        or id2.lower() not in proteograms):
            continue
        same = fold1 == fold2
        if same and tm >= 0.7:
            categories['same_fold_high_sim'].append((id1, id2, tm))
        elif not same and tm <= 0.3:
            categories['diff_fold_low_sim'].append((id1, id2, tm))
        elif same and tm <= 0.4:
            categories['same_fold_low_sim'].append((id1, id2, tm))

    selected = {}
    for cat, pairs in categories.items():
        if cat == 'same_fold_high_sim':
            pairs.sort(key=lambda x: x[2], reverse=True)
        else:
            pairs.sort(key=lambda x: x[2])
        selected[cat] = [(q, t) for q, t, _ in pairs[:top_k]]
        print(f"Auto-selected {len(selected[cat])} pairs in category '{cat}'")

    return selected


def find_proteogram(pid: str, proteograms: dict) -> str:
    """Path of the proteogram for a protein ID (case-insensitive stem match).

    Args:
        pid:         Protein ID, i.e. the filename stem.
        proteograms: Index from ``proteogram.common.index_proteogram_images``.
    """
    try:
        return proteograms[str(pid).lower()]
    except KeyError:
        raise FileNotFoundError(f"Proteogram for '{pid}' not found") from None


def fill_from_config(args, parser, keys: dict) -> None:
    """Default unset CLI args from config.yml, as explain_similarity.py does.

    Args:
        args:   Parsed arguments; must have ``config``.
        parser: The parser (for error reporting).
        keys:   ``{arg_name: config_key}``.  An arg already given on the
                command line is left alone.
    """
    missing = [a for a in keys if getattr(args, a) is None]
    if not missing:
        return
    if not os.path.exists(args.config):
        parser.error(f"--{missing[0]} not given and config file "
                     f"'{args.config}' not found")
    config = read_yaml(args.config) or {}
    for arg in missing:
        value = config.get(keys[arg])
        if value:
            setattr(args, arg, value)


# ---------------------------------------------------------------------------
# Attribution statistics (for paper figures)
# ---------------------------------------------------------------------------

def channel_dominance_stats(attributions: np.ndarray) -> dict:
    """Compute per-channel mean attribution and dominance fraction.

    Also computes the energy/distance ratio:
    (attractive + repulsive) / distance-hydrophobicity, i.e. channels
    (R + G) / B.  R and G hold VdW energies in the upper triangle and
    electrostatic energies in the lower; B holds Cα distance (upper) and
    hydrophobicity Δ (lower).
    This ratio rises with structural similarity and is the key paper metric:
    a model driven by physics should show higher energy-channel attribution for
    truly similar proteins and lower for dissimilar ones.

    IMPORTANT: ``attributions`` must be the **unnormalised** array returned by
    ``Img2Vec.gradcam_decomposed_similarity`` / ``GradCAM.compute_decomposed``
    (``attr_raw``).  Every statistic here compares magnitudes *across*
    channels, which is only meaningful when the channels share a scale.  If a
    per-channel min-max rescaled array is passed instead, all three channels
    span [0, 1] by construction and the ratio degenerates into a comparison of
    distribution shape rather than of how much the model relies on each force.

    Args:
        attributions: Float32 array ``(3, H, W)`` of raw attributions.

    Returns:
        Dict with keys: ch0_mean, ch1_mean, ch2_mean, dominant_channel,
        dominance_fraction, energy_distance_ratio.
    """
    # Guard against the per-channel-rescaled array being passed by mistake:
    # its signature is every channel spanning exactly [0, 1].
    if all(np.isclose(attributions[k].min(), 0.0) and
           np.isclose(attributions[k].max(), 1.0) for k in range(3)):
        print('  WARNING: attributions look per-channel min-max normalised '
              '(every channel spans exactly [0, 1]).  Cross-channel statistics '
              'including the Energy/Distance ratio are not meaningful on such '
              'an array — pass the raw attributions instead.')

    means = [attributions[k].mean() for k in range(3)]
    dominant = int(np.argmax(means))
    energy_ratio = (means[0] + means[1]) / (means[2] + 1e-9)
    return {
        'ch0_mean': float(means[0]),
        'ch1_mean': float(means[1]),
        'ch2_mean': float(means[2]),
        'dominant_channel': CHANNEL_NAMES[dominant],
        'dominance_fraction': float(means[dominant] / (sum(means) + 1e-9)),
        'energy_distance_ratio': float(energy_ratio),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--config', default='config.yml',
                        help="Config file supplying defaults for --model_file, "
                             "--proteograms_dir and --usalign_results.")
    parser.add_argument('--model_file', '-m', default=None,
                        help="Path to trained proteogram model (.pt). "
                             "Default: model_file in --config.")
    parser.add_argument('--proteograms_dir', '-p', default=None,
                        help="Directory of proteogram images (.png or .jpg). "
                             "Default: proteograms_for_sim_dir in --config.")
    parser.add_argument('--output_dir', '-o', default='energy_explanations',
                        help="Output directory for figures and stats.")
    parser.add_argument('--pairs_file', default=None,
                        help="TSV (no header) with columns: query_id, target_id.")
    parser.add_argument('--auto', action='store_true',
                        help="Auto-select pairs from USalign results (requires "
                             "--usalign_results and --annotations_tsv).")
    parser.add_argument('--usalign_results', default=None,
                        help="USalign TSV for auto-pair selection. "
                             "Default: usalign_results in --config.")
    parser.add_argument('--annotations_tsv', default=None,
                        help="Proteogram annotations TSV for fold lookup.")
    parser.add_argument('--top_k_auto', type=int, default=5,
                        help="Pairs per category in auto mode (default: 5).")
    parser.add_argument('--device', default=None,
                        help="Torch device (default: auto-detect).")
    parser.add_argument('--save_npy', action='store_true',
                        help="Also save raw attribution arrays as .npy files.")
    parser.add_argument('--no_shapley', action='store_true',
                        help="Skip the exact channel-level Shapley values "
                             "(8 extra forward passes per pair). They are the "
                             "axiomatically grounded counterpart to the "
                             "gradient-based E/D ratio, so this is normally "
                             "worth the cost.")
    args = parser.parse_args()
    fill_from_config(args, parser, CONFIG_DEFAULTS)
    for required in ('model_file', 'proteograms_dir'):
        if not getattr(args, required):
            parser.error(f"--{required} is required (or set it in {args.config})")

    os.makedirs(args.output_dir, exist_ok=True)
    import torch
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    proteograms = index_proteogram_images(args.proteograms_dir)
    if not proteograms:
        parser.error(f"no .png/.jpg proteograms found in {args.proteograms_dir}")
    print(f"Found {len(proteograms):,} proteograms in {args.proteograms_dir}")

    # Collect pairs
    pairs_by_category = {}
    if args.pairs_file:
        pairs_by_category['specified'] = load_pairs_from_file(args.pairs_file)
    elif args.auto:
        if not args.usalign_results or not args.annotations_tsv:
            parser.error("--auto requires --usalign_results and --annotations_tsv")
        pairs_by_category = auto_select_pairs(
            args.usalign_results,
            args.annotations_tsv,
            top_k=args.top_k_auto,
            proteograms=proteograms,
        )
    else:
        parser.error("Specify either --pairs_file or --auto")

    if not any(pairs_by_category.values()):
        print("No pairs found — check inputs.")
        return

    # Load model
    print(f"\nLoading model: {args.model_file}")
    img2vec = Img2Vec(args.model_file, args.proteograms_dir, device=device)
    # Attribute on the same grid / pad-vs-resize mode the model was trained on.
    print(f"Attribution preprocessing: "
          f"{configure_preprocessing_from_meta(img2vec.embedding_meta)}")

    # Run per-category
    stats_rows = []
    for category, pairs in pairs_by_category.items():
        cat_dir = os.path.join(args.output_dir, category)
        os.makedirs(cat_dir, exist_ok=True)
        print(f"\n--- Category: {category} ({len(pairs)} pairs) ---")

        for query_id, target_id in pairs:
            try:
                query_path  = find_proteogram(query_id,  proteograms)
                target_path = find_proteogram(target_id, proteograms)
            except FileNotFoundError as e:
                print(f"  SKIP: {e}")
                continue

            print(f"  {query_id} → {target_id} …", end=' ', flush=True)
            try:
                attributions = img2vec.gradcam_decomposed_similarity(
                    query_image_path=query_path,
                    target_image_path=target_path,
                    output_dir=cat_dir,
                    save_npy=args.save_npy,
                )
                stats = channel_dominance_stats(attributions)
                stats['category'] = category
                stats['query_id'] = query_id
                stats['target_id'] = target_id

                # Exact channel-level Shapley values (8 forward passes).
                # Unlike the gradient-based E/D ratio these satisfy the
                # efficiency axiom, so they are a share of a real quantity:
                # sum(phi) == cos(query, target) - cos(neutral, target).
                if not args.no_shapley:
                    q_arr = load_padded_array(query_path)
                    t_arr = load_padded_array(target_path)
                    t_emb = embed_array(img2vec.embed, t_arr, img2vec.device)
                    stats.update(channel_shapley(
                        img2vec.embed, img2vec.device, q_arr, t_emb))

                stats_rows.append(stats)
                msg = (f"dominant={stats['dominant_channel']} "
                       f"({stats['dominance_fraction']:.0%})")
                if 'energy_share' in stats:
                    msg += f"  shapley energy share={stats['energy_share']:.1%}"
                print(msg)
            except Exception as exc:
                print(f"ERROR: {exc}")

    # Save attribution statistics CSV
    if stats_rows:
        stats_df = pd.DataFrame(stats_rows)
        stats_path = os.path.join(args.output_dir, 'channel_attribution_stats.csv')
        stats_df.to_csv(stats_path, index=False)
        print(f"\nChannel attribution statistics saved → {stats_path}")

        # Summary: mean attribution per channel per category
        print("\nChannel attribution summary by category:")
        print("-" * 70)
        # Auto categories in a fixed, readable order; any other category
        # (e.g. 'specified' from --pairs_file) after them.
        auto_order = ['diff_fold_low_sim', 'same_fold_low_sim', 'same_fold_high_sim']
        present = list(dict.fromkeys(stats_df['category']))
        cat_order = ([c for c in auto_order if c in present]
                     + [c for c in present if c not in auto_order])
        for cat in cat_order:
            grp = stats_df[stats_df['category'] == cat]
            ratio = grp['energy_distance_ratio'].mean()
            print(f"  {cat}:")
            for k, name in enumerate(CHANNEL_NAMES):
                print(f"    {name + ':':<30}{grp[f'ch{k}_mean'].mean():.3e}")
            print(f"    Energy/Distance ratio:      {ratio:.3f}  (gradient-based heuristic)")
            print(f"    Dominant channel:           {grp['dominant_channel'].mode().iloc[0]}")
            if 'energy_share' in grp.columns:
                print(f"    -- exact channel Shapley --")
                print(f"    phi ch0 / ch1 / ch2:        "
                      f"{grp['shap_ch0'].mean():+.4f} / "
                      f"{grp['shap_ch1'].mean():+.4f} / "
                      f"{grp['shap_ch2'].mean():+.4f}")
                print(f"    explained similarity:       {grp['explained_delta'].mean():+.4f}"
                      f"  (cos_full - cos_neutral)")
                print(f"    energy share of that:       {grp['energy_share'].mean():.1%}"
                      f"   (no-preference baseline = 66.7%)")
                print(f"    energy share vs baseline:   "
                      f"{grp['energy_share_vs_null'].mean():+.1%}"
                      f"  ← axiomatic replacement for E/D; >0 means the energy "
                      f"channels carry more than their share")
                print(f"    Shapley E/D ratio:          "
                      f"{grp['shap_energy_distance_ratio'].mean():.3f}"
                      f"   (no-preference baseline = 2.0)")
        print("-" * 70)
        print("  Compare 'energy share vs baseline' across categories; check")
        print("  faithfulness (validate_attribution_faithfulness.py) before")
        print("  reading the gradient-based E/D ratio as reliance on a channel.")
        if 'efficiency_residual' in stats_df.columns:
            worst = stats_df['efficiency_residual'].abs().max()
            print(f"  Shapley efficiency check: max |sum(phi) - explained| = {worst:.2e}"
                  f"  (must be ~0)")

    print("\nDone.")


if __name__ == '__main__':
    main()
