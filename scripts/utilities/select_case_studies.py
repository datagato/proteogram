#!/usr/bin/env python
"""Pick case-study pairs where Proteogram does well and where it does poorly.

good  Proteogram finds the right fold where the aligners do not. From an
      explain_similarity_maps.py batch run (--run_dir, its summary.tsv): stratum
      fold_remote (the query's first hit outside its superfamily shares its fold),
      GTalign, USalign and Foldseek all have rP@1 fold = 0 for the query, and the
      hit is at search rank <= --max_rank. Ranked by how well the explanation holds
      up: the mean percentile of
        * deletion gap (random - exact deletion AUC): the map is faithful
        * link margin (residual-link agreement - same-cell baseline)
        * contrast_decoy target-vs-decoy AUROC
        * TM-score (the structures support the fold match)
        * margin over the decoy (contrast_decoy_total)

poor  Proteogram's first hit outside the query's superfamily is another fold
      (rP@1 fold = 0) while at least one aligner gets the fold (rP@1 fold = 1).
      From every query of the eval (candidates.tsv of select_explain_pairs.py),
      search rank <= --max_rank. Ordered by the number of aligners that get the
      fold, then search rank, then cosine (more confident first). USalign checks
      each in turn; pairs with TM-score >= --poor_max_tm (either normalisation)
      are skipped, since there the structures agree and SCOPe's fold labels are
      the disagreement.

Both: one pair per query, at most --max_per_target per target, no reciprocal
pairs (t -> q after q -> t).

Outputs (--out_dir, default <run_dir>/case_studies):
  pairs.tsv       the chosen pairs (good first), with decoys, for
                  PAIRS_FILE=... bash explain_batch.sh
  candidates.tsv  every good candidate and every poor candidate checked, with
                  category, selected, score / TM-score and the main diagnostics
  selection.txt   the command and the rules

Example (from scripts/v2, on the machine that ran the batch):
  python ../utilities/select_case_studies.py \\
      --run_dir ../data/.../explain_runs/explain_run3_20261128-141726
  PAIRS_FILE=../data/.../explain_runs/explain_run3_20261128-141726/case_studies/pairs.tsv \\
      TAG=run3 bash explain_batch.sh
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.normpath(os.path.join(HERE, '..', 'v2'))
sys.path.insert(0, V2)
from explain_similarity_maps import StructureFinder  # noqa: E402
from proteogram.common import read_yaml  # noqa: E402
from proteogram.v2 import usalign as ua  # noqa: E402

ALIGNERS = ['GTalign_rp1_fold', 'USalign_rp1_fold', 'Foldseek_rp1_fold']
PAIR_COLS = ['query', 'target', 'stratum', 'relation', 'query_type', 'search_rank', 'search_cosine',
             'aligners_miss_fold'] + ALIGNERS + [
             'query_decoy', 'query_decoy_cosine', 'target_decoy', 'target_decoy_cosine',
             'centered_cosine', 'centered_rank']
GOOD_CRITERIA = ['del_gap', 'link_margin', 'disc_auroc_contrast_decoy', 'tm_query', 'contrast_decoy_total']


def from_v2(path):
    """Paths in configs and run_info.json are relative to scripts/v2."""
    return path if not path or os.path.isabs(path) else os.path.normpath(os.path.join(V2, path))


class Diversity:
    """One pair per query, <= max_per_target per target, no reciprocal pairs."""
    def __init__(self, max_per_target):
        self.max_per_target, self.queries, self.pairs, self.per_target = max_per_target, set(), set(), {}

    def ok(self, q, t):
        return (q not in self.queries and (t, q) not in self.pairs
                and self.per_target.get(t, 0) < self.max_per_target)

    def add(self, q, t):
        self.queries.add(q)
        self.pairs.add((q, t))
        self.per_target[t] = self.per_target.get(t, 0) + 1


def pick_good(summary, n, max_rank, max_per_target):
    s = summary.drop_duplicates(['query', 'target'])
    g = s[(s.stratum == 'fold_remote') & s.aligners_miss_fold.astype(bool)
          & (s.search_rank <= max_rank)].copy()
    g['del_gap'] = g.deletion_auc_random - g.deletion_auc_exact
    g['link_margin'] = g.link_agree_residual - g.link_base_samecell
    g['tm'] = g[['tm_query', 'tm_target']].max(axis=1)
    g['score'] = g[GOOD_CRITERIA].rank(pct=True).mean(axis=1)
    g = g.sort_values('score', ascending=False)
    div, sel = Diversity(max_per_target), []
    for q, t in zip(g['query'], g['target']):
        ok = sum(sel) < n and div.ok(q, t)
        sel.append(int(ok))
        if ok:
            div.add(q, t)
    return g.assign(category='good', selected=sel)


def pick_poor(cand, n, max_rank, max_per_target, max_tm, tm_of):
    c = cand[(cand.stratum == 'fold_remote_miss') & (cand.search_rank <= max_rank)].copy()
    c['aligners_with_fold'] = c[ALIGNERS].fillna(0).sum(axis=1).astype(int)
    c = c[c.aligners_with_fold > 0].sort_values(['aligners_with_fold', 'search_rank', 'search_cosine'],
                                                ascending=[False, True, False])
    div, rows = Diversity(max_per_target), []
    for _, r in c.iterrows():
        if sum(x['selected'] for x in rows) == n:
            break
        if not div.ok(r['query'], r['target']):
            continue
        tm = tm_of(r['query'], r['target'])
        ok = np.isfinite(tm) and tm < max_tm
        rows.append(dict(r, tm=tm, selected=int(ok)))
        if ok:
            div.add(r['query'], r['target'])
    return pd.DataFrame(rows).assign(category='poor')


def usalign_tm(usalign, finder):
    """TM-score (larger of the two normalisations) of two SCOPe domains, NaN if missing."""
    tmp = tempfile.mkdtemp()

    def tm_of(q, t):
        paths = [finder.ent(s) or finder.production(s) for s in (q, t)]
        if not all(paths):
            print(f'  no structure for {q if not paths[0] else t}; skipped')
            return np.nan
        aln = ua.run_usalign(usalign, paths[0], paths[1], tmp)
        print(f'  {q} -> {t}: TM-score {aln.tm1:.2f} / {aln.tm2:.2f}')
        return max(aln.tm1, aln.tm2)
    return tm_of


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run_dir', required=True, help='explain_<tag>_<time> batch folder')
    p.add_argument('--pairs_dir', help='select_explain_pairs.py output with candidates.tsv '
                                       "(default: the folder of the run's pairs file)")
    p.add_argument('--n', type=int, default=10, help='pairs per category')
    p.add_argument('--max_rank', type=int, default=3, help='largest search rank counted as a confident hit')
    p.add_argument('--max_per_target', type=int, default=2)
    p.add_argument('--poor_max_tm', type=float, default=0.5)
    p.add_argument('--usalign', default='USalign', help='USalign path or command')
    p.add_argument('--structures_dir', help='SCOPe pdbstyle tree (default: config scope_structures_dir)')
    p.add_argument('--config', default=os.path.join(V2, 'config.yml'))
    p.add_argument('--out_dir')
    args = p.parse_args()

    info = json.load(open(os.path.join(args.run_dir, 'run_info.json')))
    run_args = info.get('args', info)
    pairs_dir = args.pairs_dir or os.path.dirname(from_v2(run_args['pairs_file']))
    cand_path = os.path.join(pairs_dir, 'candidates.tsv')
    if not os.path.exists(cand_path):
        sys.exit(f'Missing {cand_path}: rerun select_explain_pairs.py (FORCE_SELECT=1 bash explain_batch.sh '
                 'redoes the selection; the same seed gives the same pairs).')
    usalign = shutil.which(os.path.expanduser(args.usalign)) or shutil.which(
        os.path.expanduser('~/Documents/bin/USalign/USalign'))
    if not usalign:
        sys.exit(f'USalign not found ("{args.usalign}"); give its path with --usalign.')
    cfg = read_yaml(args.config) if os.path.exists(args.config) else {}
    struct_dir = args.structures_dir or from_v2(cfg.get('scope_structures_dir'))
    prod_dir = os.path.join(from_v2(run_args.get('proteograms_dir') or cfg.get('all_proteograms_dir')),
                            'production_structures')

    summary = pd.read_csv(os.path.join(args.run_dir, 'summary.tsv'), sep='\t')
    good = pick_good(summary, args.n, args.max_rank, args.max_per_target)
    print('Checking TM-scores of poor candidates:')
    poor = pick_poor(pd.read_csv(cand_path, sep='\t'), args.n, args.max_rank, args.max_per_target,
                     args.poor_max_tm, usalign_tm(usalign, StructureFinder(struct_dir, prod_dir)))

    out_dir = args.out_dir or os.path.join(args.run_dir, 'case_studies')
    os.makedirs(out_dir, exist_ok=True)
    both = pd.concat([good, poor], ignore_index=True)
    show = ['category', 'selected', 'score', 'tm', 'aligners_with_fold'] + PAIR_COLS + [
        'cosine', 'del_gap', 'link_agree_residual', 'link_base_samecell', 'link_margin',
        'disc_auroc_contrast_decoy', 'contrast_decoy_total']
    both[[c for c in show if c in both]].to_csv(os.path.join(out_dir, 'candidates.tsv'), sep='\t',
                                               index=False, float_format='%.4g')
    chosen = both[both.selected == 1]
    chosen[PAIR_COLS].to_csv(os.path.join(out_dir, 'pairs.tsv'), sep='\t', index=False, float_format='%.6g')
    with open(os.path.join(out_dir, 'selection.txt'), 'w') as f:
        f.write('python ' + ' '.join(sys.argv) + f'\npairs from {cand_path}\n\n' + __doc__.split('Outputs')[0])

    for name, df in (('good', good), ('poor', poor)):
        picked = df[df.selected == 1]
        print(f'\n{name}: {len(picked)} selected of {len(df)} '
              f'{"eligible" if name == "good" else "checked"}')
        cols = ['query', 'target', 'search_rank', 'search_cosine', 'tm'] + (
            ['score'] if name == 'good' else ['aligners_with_fold'])
        print(picked[cols].round(3).to_string(index=False))
    print(f'\nWrote {out_dir}/pairs.tsv ({len(chosen)} pairs), candidates.tsv, selection.txt')


if __name__ == '__main__':
    main()
