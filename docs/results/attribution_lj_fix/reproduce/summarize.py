"""Aggregate a run_explain.sh results folder into the report's tables and figures.

Writes energy_all_categories.csv, faithfulness_all_categories.csv,
channel_shapley.png and mean_map.png next to the per-category results, and
prints the statistics quoted in the report.

usage: python summarize.py results/ [out_dir]
"""
import glob
import os
import sys

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUPS = {'same_sf_high_sim': 'Correct matches',
          'diff_fold_high_sim': 'Confident errors',
          'same_sf_low_sim': 'Missed relatives',
          'diff_fold_low_sim': 'Control'}
METHODS = ['gradcam', 'gradxinput', 'shapley', 'random']

res = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else res
os.makedirs(out, exist_ok=True)


def load(kind, name):
    frames = []
    for cat in GROUPS:
        df = pd.read_csv(os.path.join(res, kind, cat, name))
        df['category'] = cat
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# Channels -------------------------------------------------------------------
energy = load('energy', 'channel_attribution_stats.csv')
energy.to_csv(os.path.join(out, 'energy_all_categories.csv'), index=False)
phi = ['shap_ch0', 'shap_ch1', 'shap_ch2']
means = energy.groupby('category')[
    phi + ['cos_full', 'cos_neutral', 'explained_delta', 'dominance_fraction',
           'energy_distance_ratio']].mean().loc[list(GROUPS)]
print(means.round(3).to_string())
print('dominant channel:', energy['dominant_channel'].value_counts().to_dict())
print('max |efficiency residual|:', energy['efficiency_residual'].abs().max())

fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(GROUPS))
for k, (col, label, colour) in enumerate(zip(
        phi, ['R attractive', 'G repulsive', 'B distance / hydrophobicity'],
        ['#c0392b', '#2e8b57', '#2f5fb3'])):
    ax.bar(x + (k - 1) * 0.26, means[col], 0.26, label=label, color=colour)
ax.axhline(0, color='black', lw=0.8)
ax.set_xticks(x, list(GROUPS.values()))
ax.set_ylabel('mean channel Shapley value')
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(out, 'channel_shapley.png'), dpi=150)

# Faithfulness ---------------------------------------------------------------
curves = load('faithfulness', 'faithfulness_curves.csv')
cols = ['deletion_auc', 'insertion_auc', 'faithfulness_gap']
summary = curves.groupby(['category', 'method'])[cols].mean()
rows = summary.loc[[(c, m) for c in GROUPS for m in sorted(METHODS)]].reset_index()
rows[['method'] + cols + ['category']].to_csv(
    os.path.join(out, 'faithfulness_all_categories.csv'), index=False)
# Paired difference from random on the same pair: mean +/- standard error.
wide = curves.pivot_table(index=['category', 'query_id', 'target_id'],
                          columns='method', values=cols)
for cat in GROUPS:
    print(f'\n{cat}')
    for m in METHODS:
        line = f'  {m:<11}' + ' '.join(
            f'{summary.loc[(cat, m), c]:7.3f}' for c in cols)
        if m != 'random':
            for c in cols:
                d = (wide[c][m] - wide[c]['random']).loc[cat]
                line += f'  {d.mean():+.3f}±{d.sem():.3f}'
        print(line)
print('  (columns: deletion, insertion, gap; then each minus random, ±SE)')

# Grad-CAM location ----------------------------------------------------------
maps = np.stack([np.load(p) for p in sorted(
    glob.glob(os.path.join(res, 'gradcam', '*', '*_gradcam.npy')))])
S = maps.shape[1]
i, j = np.indices((S, S))
below = maps[:, i > j].sum(axis=1) / maps.sum(axis=(1, 2))
peaks = [np.unravel_index(m.argmax(), m.shape) for m in maps]
corr = np.corrcoef(maps.reshape(len(maps), -1))
print(f'\n{len(maps)} Grad-CAM maps: mass below diagonal {below.mean():.1%} '
      f'(range {below.min():.0%}-{below.max():.0%}); '
      f'peaks below {sum(a > b for a, b in peaks)}/{len(maps)}; '
      f'mean pairwise correlation {corr[np.triu_indices(len(maps), 1)].mean():.2f}')

fig, ax = plt.subplots(figsize=(4.6, 4.2))
im = ax.imshow(maps.mean(axis=0), cmap='hot', vmin=0)
ax.plot([0, S - 1], [0, S - 1], 'w--', lw=1)
ax.set_title(f'Mean Grad-CAM map ({len(maps)} pairs)', fontsize=10)
fig.colorbar(im, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(out, 'mean_map.png'), dpi=127)
