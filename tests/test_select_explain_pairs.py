"""Tests for the decoy rule behind the target-vs-decoy test.

The decoy must share a fold with neither side of the pair. For a same-fold
pair that is the same as "another fold, not the partner", but for a
wrong-fold hit it is what stops the decoy being a near-copy of the target.
"""
import numpy as np

from select_explain_pairs import pick_decoy


def corpus(folds, sims):
    """Build (order, fold, S) for a corpus whose row 0 scores `sims` against the rest."""
    n = len(folds)
    S = np.full((n, n), -np.inf)
    for j, v in enumerate(sims):
        S[0, j] = S[j, 0] = v
    np.fill_diagonal(S, -np.inf)
    order = np.argsort(-S, axis=1, kind='stable')
    return order, np.array(folds), S


def test_decoy_avoids_both_folds():
    # query 0 (fold a) hits target 1 (fold b, a wrong-fold hit). Member 2 is the
    # query's best other-fold neighbour but sits in the target's fold, so the
    # decoy must be member 3 instead.
    order, fold, S = corpus(['a', 'b', 'b', 'c'], [-np.inf, 0.90, 0.88, 0.80])
    assert pick_decoy(0, 1, order, fold, S) == 3


def test_same_fold_pair_keeps_the_hardest_negative():
    # query 0 and target 1 share fold a: nothing in the pair's folds is skipped
    # beyond fold a itself, so the top-scoring other-fold member wins.
    order, fold, S = corpus(['a', 'a', 'b', 'c'], [-np.inf, 0.95, 0.88, 0.80])
    assert pick_decoy(0, 1, order, fold, S) == 2


def test_decoy_is_never_the_partner():
    order, fold, S = corpus(['a', 'b', 'c'], [-np.inf, 0.99, 0.10])
    assert pick_decoy(0, 1, order, fold, S) == 2


def test_none_when_every_member_shares_a_fold_with_the_pair():
    order, fold, S = corpus(['a', 'b', 'a', 'b'], [-np.inf, 0.9, 0.8, 0.7])
    assert pick_decoy(0, 1, order, fold, S) is None


def test_skips_members_without_a_finite_score():
    order, fold, S = corpus(['a', 'b', 'c', 'd'], [-np.inf, 0.9, -np.inf, 0.5])
    assert pick_decoy(0, 1, order, fold, S) == 3
