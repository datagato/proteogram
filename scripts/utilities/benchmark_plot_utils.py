"""
Aggregation + plotting for the multi-method benchmark results CSV produced by
benchmark_retrieval.py (columns: method, target_length, actual_length,
scope_id, ok, total_seconds). Imported by benchmark_retrieval.py to plot right
after a run, and runnable on its own to replot a saved CSV without re-running
any benchmark:

    python benchmark_plot_utils.py results.csv
    python benchmark_plot_utils.py results.csv --out_plot runtime.png \\
        --title 'Runtime vs. protein length' --linear

Run from anywhere; --out_plot defaults to the CSV's name with a .png suffix.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import numpy as np

# Fixed categorical order/colors (never cycled/reordered) so a method's color
# stays the same across every figure that uses these helpers. Unrecognized
# method names (e.g. a new baseline) fall back to gray rather than reusing
# another method's color.
METHOD_COLORS = {
    'Proteogram': '#2a78d6',   # blue
    'GTalign': '#c37f00',      # ochre
    'US-align': '#3b6209',      # dark green
    'Foldseek': '#92007e'      # purple
}
# Display labels; the data key 'USalign' is written 'US-align' in the paper.
METHOD_NAMES = {'Proteogram': 'Proteogram', 'GTalign': 'GTalign',
                'USalign': 'US-align', 'Foldseek': 'Foldseek'}
GRAY_INK = '#52514e'
GRID = '#e4e3df'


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

    # Fixed order, Proteogram first, so the legend and colors match the
    # manuscript figures whichever methods a run happens to contain.
    ordered = ([m for m in METHOD_COLORS if m in by_method]
               + sorted(m for m in by_method if m not in METHOD_COLORS))
    for method in ordered:
        by_target = by_method[method]
        targets_sorted = sorted(by_target)
        lengths = [np.mean([L for L, _ in by_target[t]]) for t in targets_sorted]
        means = [np.mean([s for _, s in by_target[t]]) for t in targets_sorted]
        stds = [np.std([s for _, s in by_target[t]]) for t in targets_sorted]
        color = METHOD_COLORS.get(method, GRAY_INK)
        ax.errorbar(lengths, means, yerr=stds, color=color, linewidth=2, marker='o',
                    markersize=7, markerfacecolor=color, markeredgecolor='white',
                    markeredgewidth=1, capsize=4, elinewidth=1.5, ecolor=color,
                    label=METHOD_NAMES.get(method, method), zorder=3)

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
    plt.close(fig)


def summarize(by_method):
    """One line per method: buckets, runs and the total wall-clock time."""
    for method in ([m for m in METHOD_COLORS if m in by_method]
                   + sorted(m for m in by_method if m not in METHOD_COLORS)):
        runs = [s for rows in by_method[method].values() for _, s in rows]
        print(f'  {METHOD_NAMES.get(method, method):<12} '
              f'{len(by_method[method]):>3} size buckets, {len(runs):>4} runs, '
              f'{sum(runs):>9.1f} s total, {np.mean(runs):>7.2f} s per run')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('results_csv', help='benchmark_retrieval.py results CSV')
    p.add_argument('--out_plot', help='output image (default: the CSV with a .png suffix)')
    p.add_argument('--title', default='Runtime Scaling with Protein Length')
    p.add_argument('--linear', action='store_true',
                   help='linear y axis (default: log, since the methods differ '
                        'by orders of magnitude)')
    args = p.parse_args()

    if not os.path.exists(args.results_csv):
        raise SystemExit(f'Missing {args.results_csv}')
    out_plot = args.out_plot or os.path.splitext(args.results_csv)[0] + '.png'

    by_method = load_results(args.results_csv)
    if not by_method:
        raise SystemExit(f'No successful runs in {args.results_csv} '
                         "(every row's ok column is False).")
    print(f'{args.results_csv}: {len(by_method)} method(s)')
    summarize(by_method)
    plot_methods(by_method, out_plot, title=args.title, log_scale=not args.linear)
    print(f'Wrote {out_plot}')


if __name__ == '__main__':
    main()
