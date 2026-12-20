#!/usr/bin/env python
"""Choose query -> target pairs for explain_similarity_maps.py from an eval run.

Re-embeds the eval corpus with the model that run used, rebuilds each query's
full ranked list (the eval's per_query_metrics.tsv keeps only the top 10, and
a query's first remote hit can rank lower), checks the top 10 against the
eval, and samples pairs in strata that match the remote-homology metrics of
evaluate_methods_v2.py:

  family_top1         top-1 hit, same family (reference: near-duplicate matches)
  superfamily_remote  first hit outside the query's family, same superfamily
                      (rP@1 superfamily = 1)
  fold_remote         first hit outside the query's superfamily, same fold
                      (rP@1 fold = 1). Every query where all three aligners
                      miss (their rP@1 fold = 0) is included first, flagged
                      aligners_miss_fold, then random others up to --n.
  fold_remote_miss    first hit outside the query's superfamily, different fold
                      (rP@1 fold = 0): the confident errors, as a control
  novel_superfamily   novel-superfamily queries (superfamily absent from
                      training) -> their top-1 hit

Each pair also gets the references explain_similarity_maps.py uses for its
contrastive maps and target-vs-decoy test: query_decoy / target_decoy (each
side's highest-ranked corpus member from a fold other than both the pair's
folds, so the decoy is a hard negative for the pair and not a near-copy of
the partner). centered_cosine / centered_rank give the pair's cos(q - mu, t - mu)
(mu = corpus mean embedding) and the target's rank under it: the centered_cos
map splits that score, so read it only where centered_rank is close to
search_rank.

Outputs in --out_dir: pairs.tsv (query, target, stratum, relation, ...; the
aligner-miss cases come first so they get figures), corpus_ids.lst,
corpus_mean_embedding.pt (for --center_file), corpus_unit_mean_embedding.pt
(mean of unit-length embeddings, for --contrast_file), ranked_check.txt, and
candidates.tsv (every query's first hit outside its superfamily, same columns
as pairs.tsv, for scripts/utilities/select_case_studies.py).

Example (from scripts/v2):
  python select_explain_pairs.py --model_file MODEL.pt \\
      --eval_dir ../data/.../evaluation/eval_runs/eval_20261125-225516_superfamily_k10 \\
      --out_dir ../data/.../evaluation/explain_runs/pairs_run3
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

from proteogram.common import read_yaml
from proteogram.v2 import similarity_maps as sm

ALIGNERS = ('GTalign', 'USalign', 'Foldseek')


def pick_decoy(i, partner, order, fold, S):
    """The hardest negative for corpus member i given its pair partner.

    The highest-scoring member that shares a fold with neither i nor partner,
    or None if there is none. Excluding the partner's fold (not only i's) is
    what makes the target-vs-decoy test comparable between strata: for a pair
    that shares a fold this is the same as "another fold, not the partner",
    but for a wrong-fold hit the partner's fold is a different fold from i's,
    so the old rule could return a protein from the partner's own fold and the
    test then compared two proteins of the same kind.

    order: per-row indices sorted by decreasing similarity; fold: fold label
    per member; S: similarity matrix with -inf on the diagonal.
    """
    for j in order[i]:
        if fold[j] not in (fold[i], fold[partner]) and np.isfinite(S[i, j]):
            return j
    return None


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model_file', required=True)
    p.add_argument('--eval_dir', required=True, help='evaluate_methods_v2.py run folder for this model.')
    p.add_argument('--proteograms_dir', help='Default: config all_proteograms_dir.')
    p.add_argument('--config', default=os.path.join(here, 'config.yml'))
    p.add_argument('--query_types', help='Query-type TSV (SCOPeID, query_type); default: the one in '
                   "the eval's run_info.json.")
    p.add_argument('--n', type=int, default=100, help='Pairs per stratum (family_top1 gets n/2).')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    cfg = read_yaml(args.config) if os.path.exists(args.config) else {}
    rel_to = lambda x: os.path.normpath(os.path.join(here, x)) if x and not os.path.isabs(x) else x
    prot_dir = args.proteograms_dir or rel_to(cfg.get('all_proteograms_dir'))
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    labels = pd.read_csv(os.path.join(args.eval_dir, 'scope_eval_set_labels.tsv'), sep='\t', dtype=str)
    labels = labels.rename(columns={'pdb_id_chain': 'sid'}).set_index('sid')
    pqm = pd.read_csv(os.path.join(args.eval_dir, 'per_query_metrics.tsv'), sep='\t',
                      dtype={'query_id': str, 'top_hits': str})
    qtypes = {}
    qt_path = args.query_types
    if not qt_path:
        import json
        info = json.load(open(os.path.join(args.eval_dir, 'run_info.json')))
        qt = (info.get('args') or {}).get('query_types')
        qt_path = rel_to(qt) if qt else None
    if qt_path and os.path.exists(qt_path):
        qtypes = pd.read_csv(qt_path, sep='\t', dtype=str).set_index('SCOPeID')['query_type'].to_dict()
    else:
        print('No query-type file found; novel_superfamily stratum skipped.')

    # ---- embed the corpus with the eval's model
    model, meta = sm.load_resnet18_checkpoint(args.model_file, args.device)
    grid, resize = sm.search_grid(meta)
    ids = [s for s in labels.index if os.path.exists(os.path.join(prot_dir, s + '.png'))]
    if len(ids) < len(labels):
        print(f'{len(labels) - len(ids)} corpus proteograms missing in {prot_dir}')
    embs = []
    for k in range(0, len(ids), args.batch_size):
        xs = torch.cat([sm.load_proteogram(os.path.join(prot_dir, s + '.png'), grid, resize,
                                           meta.get('drop_channels'))[0]
                        for s in ids[k:k + args.batch_size]])
        embs.append(sm.embed(model, xs.to(args.device)).cpu())
        print(f'\rEmbedded {min(k + args.batch_size, len(ids))}/{len(ids)}', end='', file=sys.stderr)
    print(file=sys.stderr)
    E = torch.cat(embs)
    torch.save(E.mean(0), os.path.join(args.out_dir, 'corpus_mean_embedding.pt'))
    with open(os.path.join(args.out_dir, 'corpus_ids.lst'), 'w') as f:
        f.write('\n'.join(ids) + '\n')
    En = torch.nn.functional.normalize(E.double(), dim=1)
    S = (En @ En.T).numpy()
    np.fill_diagonal(S, -np.inf)
    order = np.argsort(-S, axis=1, kind='stable')
    lab = labels.loc[ids]
    fam, sf, fold = lab.family.to_numpy(), lab.superfamily.to_numpy(), lab.fold.to_numpy()

    # ---- check the top 10 against the eval
    prot = pqm[pqm.method == 'Proteogram'].set_index('query_id')
    idx = {s: i for i, s in enumerate(ids)}
    same, overlap = 0, []
    for q, row in prot.iterrows():
        if q not in idx or not isinstance(row.top_hits, str):
            continue
        ev = row.top_hits.split(',')
        mine = [ids[j] for j in order[idx[q], :len(ev)]]
        same += mine == ev
        overlap.append(len(set(mine) & set(ev)) / len(ev))
    msg = (f'Top-10 check vs {os.path.basename(os.path.normpath(args.eval_dir))}: identical lists for '
           f'{same}/{len(overlap)} queries, mean overlap {np.mean(overlap):.3f}')
    print(msg)
    with open(os.path.join(args.out_dir, 'ranked_check.txt'), 'w') as f:
        f.write(msg + '\n')
    if np.mean(overlap) < 0.95:
        print('Warning: rankings differ from the eval; check the model file and proteograms.')

    # ---- per-query remote hits
    rp1 = {m: pqm[pqm.method == m].set_index('query_id')['rp1_fold'] for m in ALIGNERS}

    def relation(i, j):
        for lv, arr in (('family', fam), ('superfamily', sf), ('fold', fold)):
            if arr[i] == arr[j]:
                return lv
        return 'class' if lab['class'].iat[i] == lab['class'].iat[j] else 'none'

    rows = []
    for q in prot.index:
        if q not in idx:
            continue
        i = idx[q]
        o = order[i]
        base = dict(query=q, query_type=qtypes.get(q, ''),
                    **{f'{m}_rp1_fold': rp1[m].get(q, np.nan) for m in ALIGNERS})
        top = o[0]
        rows.append(dict(base, kind='top1', target=ids[top], search_rank=1, search_cosine=S[i, top],
                         relation=relation(i, top)))
        for kind, finer in (('remote_sf', fam), ('remote_fold', sf)):
            keep = np.nonzero(finer[o] != finer[i])[0]
            if len(keep):
                j = o[keep[0]]
                rows.append(dict(base, kind=kind, target=ids[j], search_rank=int(keep[0]) + 1,
                                 search_cosine=S[i, j], relation=relation(i, j)))
    cand = pd.DataFrame(rows)
    miss = cand[[f'{m}_rp1_fold' for m in ALIGNERS]].eq(0).all(axis=1)
    cand['aligners_miss_fold'] = miss

    def take(df, n):
        return df if len(df) <= n else df.iloc[rng.permutation(len(df))[:n]]

    picks = []
    fr = cand[(cand.kind == 'remote_fold') & (cand.relation == 'fold')]
    must = fr[fr.aligners_miss_fold]
    picks.append(must.assign(stratum='fold_remote'))
    picks.append(take(fr[~fr.aligners_miss_fold], max(0, args.n - len(must))).assign(stratum='fold_remote'))
    picks.append(take(cand[(cand.kind == 'remote_fold') & ~cand.relation.isin(['family', 'superfamily', 'fold'])],
                      args.n).assign(stratum='fold_remote_miss'))
    picks.append(take(cand[(cand.kind == 'remote_sf') & (cand.relation == 'superfamily')], args.n)
                 .assign(stratum='superfamily_remote'))
    picks.append(take(cand[(cand.kind == 'top1') & (cand.relation == 'family')], args.n // 2)
                 .assign(stratum='family_top1'))
    if qtypes:
        picks.append(take(cand[(cand.kind == 'top1') & (cand.query_type == 'novel_superfamily')], args.n)
                     .assign(stratum='novel_superfamily'))
    out = pd.concat(picks, ignore_index=True)
    out['priority'] = out.aligners_miss_fold & (out.stratum == 'fold_remote')
    out = out.sort_values(['priority', 'stratum'], ascending=[False, True], kind='stable')

    # ---- references for the contrastive maps and the target-vs-decoy test
    # query_decoy: the query's highest-ranked corpus member from a fold other than
    # BOTH the query's and the partner's (a hard negative). target_decoy: the same
    # for the target. Excluding the partner's fold as well as the pair's own keeps
    # the test comparable across strata: when the pair shares a fold (the good hits)
    # the two rules agree, but for a wrong-fold hit the old rule returned the
    # runner-up from the target's own fold, so "target vs decoy" compared two
    # proteins of the same kind and the resulting AUROC was noise. See the decoy
    # fold-overlap check printed below.
    # centered_cosine: cos(q - mu, t - mu), a different score from the search cosine;
    # centered_rank: where it ranks the target.
    Ec = torch.nn.functional.normalize(E.double() - E.double().mean(0), dim=1)
    Sc = (Ec @ Ec.T).numpy()
    np.fill_diagonal(Sc, -np.inf)

    def decoy(i, partner):
        return pick_decoy(i, partner, order, fold, S)

    def references(df):
        refs = []
        for q, t in zip(df['query'], df['target']):
            i, j = idx[q], idx[t]
            dq, dt = decoy(i, j), decoy(j, i)
            refs.append(dict(query_decoy=ids[dq] if dq is not None else '',
                             query_decoy_cosine=S[i, dq] if dq is not None else np.nan,
                             target_decoy=ids[dt] if dt is not None else '',
                             target_decoy_cosine=S[j, dt] if dt is not None else np.nan,
                             centered_cosine=Sc[i, j],
                             centered_rank=int((Sc[i] > Sc[i, j]).sum()) + 1))
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(refs)], axis=1)

    out = references(out)
    fold_of = dict(zip(ids, fold))
    for side, other in (('query_decoy', 'target'), ('target_decoy', 'query')):
        bad = sum(1 for d, o in zip(out[side], out[other])
                  if d and fold_of.get(d) == fold_of.get(o))
        missing = int((out[side] == '').sum())
        print(f'{side}: in the partner\'s fold for {bad} of {len(out)} pairs'
              f'{f", none found for {missing}" if missing else ""}')
    oc = np.argsort(-Sc, axis=1, kind='stable')
    msg = (f'Centered cosine vs search ranking (whole corpus): same top-1 for '
           f'{(oc[:, 0] == order[:, 0]).mean():.3f} of queries, top-10 overlap '
           f'{np.mean([len(set(oc[i, :10]) & set(order[i, :10])) / 10 for i in range(len(ids))]):.3f}; '
           f'selected pairs with the same target rank: {(out.centered_rank == out.search_rank).mean():.3f}')
    print(msg)
    with open(os.path.join(args.out_dir, 'ranked_check.txt'), 'a') as f:
        f.write(msg + '\n')
    torch.save(En.mean(0).float(), os.path.join(args.out_dir, 'corpus_unit_mean_embedding.pt'))

    cols = ['query', 'target', 'stratum', 'relation', 'query_type', 'search_rank', 'search_cosine',
            'aligners_miss_fold'] + [f'{m}_rp1_fold' for m in ALIGNERS] + [
            'query_decoy', 'query_decoy_cosine', 'target_decoy', 'target_decoy_cosine',
            'centered_cosine', 'centered_rank']
    out[cols].to_csv(os.path.join(args.out_dir, 'pairs.tsv'), sep='\t', index=False, float_format='%.6g')
    # Every query's first hit outside its superfamily (not sampled), for
    # scripts/utilities/select_case_studies.py.
    rf = references(cand[cand.kind == 'remote_fold'].assign(
        stratum=lambda d: np.where(d.relation == 'fold', 'fold_remote', 'fold_remote_miss')))
    rf[cols].to_csv(os.path.join(args.out_dir, 'candidates.tsv'), sep='\t', index=False,
                    float_format='%.6g')

    print(f'\nFirst hit outside the query\'s superfamily is in the same fold for {len(fr)} of '
          f'{int((cand.kind == "remote_fold").sum())} queries; all three aligners miss {len(must)} of those.')
    print('Pairs per stratum:')
    print(out.groupby('stratum').size().to_string())
    print(f'{int(out.priority.sum())} aligner-miss fold cases listed first. Wrote '
          f'{os.path.join(args.out_dir, "pairs.tsv")}')


if __name__ == '__main__':
    main()
