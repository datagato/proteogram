"""
Shared aggregation + plotting helpers for the multi-method benchmark results
CSV produced by benchmark_retrieval.py (columns: method, target_length,
actual_length, scope_id, ok, total_seconds), used by both benchmark_retrieval.py
itself (to plot right after a run) and plot_benchmark_time.py (to replot from
a saved CSV without re-running anything).
"""
import csv

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np

# Fixed categorical order/colors (never cycled/reordered) so a method's color
# stays the same across every figure that uses these helpers. Unrecognized
# method names (e.g. a new baseline) fall back to gray rather than reusing
# another method's color.
METHOD_COLORS = {
    'Proteogram': '#2a78d6',
    'Foldseek':   '#eb6834',
    'US-align':   '#1baf7a',
    'GTalign':    '#eda100',
}
GRAY_INK = '#52514e'
GRID = '#e1e0d9'


def load_results(csv_path):
    """Read a benchmark_retrieval.py results CSV. Returns
    {method: {target_length: [(actual_length, total_seconds), ...]}},
    successful ('ok' == True) rows only. Rows from before the 'method' column
    existed are treated as 'Proteogram'.
    """
    by_method = {}
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            if row['ok'] != 'True':
                continue
            method = row.get('method') or 'Proteogram'
            target = float(row['target_length'])
            by_method.setdefault(method, {}).setdefault(target, []).append(
                (int(row['actual_length']), float(row['total_seconds'])))
    return by_method


def plot_methods(by_method, out_path, title='Runtime Scaling with Protein Length',
                 log_scale=True):
    """Plot mean +/- 1 std wall-clock runtime per size bucket, one line per
    method, on a single set of axes (log-scale y by default -- methods here
    can differ by orders of magnitude).
    """
    if not by_method:
        raise RuntimeError('No successful results to plot.')

    fig, ax = plt.subplots(1, 1, figsize=(9, 6.5))

    for method, by_target in by_method.items():
        targets_sorted = sorted(by_target)
        lengths = [np.mean([L for L, _ in by_target[t]]) for t in targets_sorted]
        means = [np.mean([s for _, s in by_target[t]]) for t in targets_sorted]
        stds = [np.std([s for _, s in by_target[t]]) for t in targets_sorted]
        color = METHOD_COLORS.get(method, GRAY_INK)
        ax.errorbar(lengths, means, yerr=stds, color=color, linewidth=2, marker='o',
                    markersize=7, markerfacecolor=color, markeredgecolor='white',
                    markeredgewidth=1, capsize=4, elinewidth=1.5, ecolor=color,
                    label=method, zorder=3)

    if log_scale:
        ax.set_yscale('log')
    ax.set_xlabel('Protein length (residues)', fontsize=14)
    ax.set_ylabel('Wall-Clock Runtime (seconds' + (', log scale)' if log_scale else ')'),
                 fontsize=14)
    ax.set_title(title, fontsize=15, pad=12)

    ax.yaxis.grid(True, which='major', linestyle='--', alpha=0.6, color=GRID)
    if log_scale:
        ax.yaxis.grid(True, which='minor', linestyle='--', alpha=0.3, color=GRID)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=GRAY_INK)

    extra_artists = ()
    if len(by_method) > 1:
        legend = ax.legend(fontsize=11, frameon=False, loc='center left',
                           bbox_to_anchor=(1.01, 0.5))
        extra_artists = (legend,)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_extra_artists=extra_artists, bbox_inches='tight')
