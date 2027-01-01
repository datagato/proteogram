"""Martini 3 constants and bonded-topology rules used by the CG model.

Spot values are copied from martini_v3.0.0.itp and martinize2's martini3001
force field (05-aminoacids.ff, 15-links_M3.ff). These tests build no OpenMM
system and run no MD.
"""

import math

import numpy as np
import pytest

from proteogram.common import constants as c
from proteogram.v2.martini_nonbonded_forces import MartiniNonBondedForceModel

IDX = c.MARTINI_BEAD_TYPE_INDEX


def pair(table, a, b):
    return table[IDX[a], IDX[b]]


def test_pair_tables_symmetric_and_complete():
    n = len(c.MARTINI_BEAD_TYPES)
    for t in (c.MARTINI_PAIR_SIGMA_NM, c.MARTINI_PAIR_EPS_KJ):
        assert t.shape == (n, n)
        assert np.array_equal(t, t.T)
    assert set(c.MARTINI_TYPE_MASS_DA) == set(c.MARTINI_BEAD_TYPES)


@pytest.mark.parametrize('a, b, sigma, eps', [
    ('P2', 'P2', 0.47, 4.06),
    ('W', 'W', 0.47, 4.65),
    ('TQ5', 'TQ5', 0.354, 1.18),
    ('W', 'TQ5', 0.385, 11.46),
    ('P2', 'TQ5', 0.395, 9.642),
    ('SQ5n', 'SQ4p', 0.41, 4.32),
    ('SQ5n', 'Q5n', 0.4375, 5.55),
    ('SC2', 'TQ5', 0.588, 1.749),
    ('SP2a', 'SP2a', 0.41, 3.07),
])
def test_pair_spot_values_from_itp(a, b, sigma, eps):
    assert pair(c.MARTINI_PAIR_SIGMA_NM, a, b) == sigma
    assert pair(c.MARTINI_PAIR_EPS_KJ, a, b) == eps


def test_masses_follow_bead_size():
    for t, mass in c.MARTINI_TYPE_MASS_DA.items():
        expected = 36.0 if t.startswith('T') else 54.0 if t.startswith('S') else 72.0
        assert mass == expected, t
    assert c.MARTINI_ION_MASS_NA == 36.0
    assert c.MARTINI_ION_MASS_CL == 35.453


def test_reaction_field_is_infinite_dielectric_and_zero_at_cutoff():
    rc = c.MARTINI_SOLVENT_CUTOFF_NM
    assert math.isinf(c.MARTINI_EPS_RF)
    assert c.MARTINI_RF_K == pytest.approx(1 / (2 * rc ** 3))
    assert c.MARTINI_RF_C == pytest.approx(3 / (2 * rc))
    assert 1 / rc + c.MARTINI_RF_K * rc ** 2 - c.MARTINI_RF_C == pytest.approx(0, abs=1e-12)
    assert c.MARTINI_COULOMB_K == pytest.approx(138.935456 / 15)


def test_lj_shift_zeroes_each_term_at_cutoff():
    rc = c.MARTINI_SOLVENT_CUTOFF_NM
    sr6 = (c.MARTINI_PAIR_SIGMA_NM / rc) ** 6
    rep = 4 * c.MARTINI_PAIR_EPS_KJ * sr6 ** 2 - c.MARTINI_PAIR_LJ_REP_SHIFT_KJ
    att = -4 * c.MARTINI_PAIR_EPS_KJ * sr6 - c.MARTINI_PAIR_LJ_ATT_SHIFT_KJ
    assert np.allclose(rep, 0) and np.allclose(att, 0)


@pytest.mark.parametrize('resname, types, charge', [
    ('SER', ['P2', 'TP1'], 0), ('THR', ['P2', 'SP1'], 0),
    ('ASN', ['P2', 'SP5'], 0), ('GLN', ['P2', 'P5'], 0),
    ('ARG', ['P2', 'SC3', 'SQ3p'], 1), ('LYS', ['P2', 'SC3', 'SQ4p'], 1),
    ('ASP', ['P2', 'SQ5n'], -1), ('GLU', ['P2', 'Q5n'], -1),
    ('HIS', ['P2', 'TC4', 'TN6d', 'TN5a'], 0),
    ('PHE', ['P2', 'SC4', 'TC5', 'TC5'], 0),
    ('TYR', ['P2', 'TC4', 'TC5', 'TC5', 'TN6'], 0),
    ('TRP', ['P2', 'TC4', 'TN6d', 'TC5', 'TC5', 'TC5'], 0),
    ('GLY', ['SP1'], 0), ('ALA', ['SP2', 'TC3'], 0), ('PRO', ['SP2a', 'SC3'], 0),
])
def test_residue_bead_types_and_charges(resname, types, charge):
    beads = c.MARTINI_RESIDUES[resname]['beads']
    assert [b[0] for b in beads] == types
    assert sum(b[2] for b in beads) == charge
    assert beads[0][1] == 'BB'


def test_residue_topologies_reference_their_own_beads():
    for resname, rt in c.MARTINI_RESIDUES.items():
        labels = {b[1] for b in rt['beads']}
        terms = (rt.get('bonds', []) + rt.get('angles', []) + rt.get('dihedrals', []))
        for term in terms:
            for lab in term:
                if isinstance(lab, str):
                    assert lab in labels, (resname, term)
        for site, parents in rt.get('vsites', {}).items():
            assert site in labels and set(parents) <= labels


def _topology(resnames, ss, bb_pos_nm=None):
    """Run _build_bonded_topology on a single chain of the given residues."""
    beads, ranges, bb = [], [], []
    for ri, r in enumerate(resnames):
        lo = len(beads)
        for btype, label, q, _ in c.MARTINI_RESIDUES[r]['beads']:
            beads.append({'residue_idx': ri, 'bead_type': btype,
                          'bead_label': label, 'charge': q})
        ranges.append((lo, len(beads)))
        bb.append(lo)
        if bb_pos_nm is not None:
            beads[lo]['pos_nm'] = bb_pos_nm[ri]
    seq = [('A', i + 1) for i in range(len(resnames))]
    topo = MartiniNonBondedForceModel._build_bonded_topology(
        resnames, ranges, bb, seq, ss, beads)
    return topo, bb, beads


def _bbb(topo, bb, middle):
    for i, j, k, form, theta, kk in topo['angles']:
        if (i, j, k) == (bb[middle - 1], bb[middle], bb[middle + 1]):
            return form, theta, kk
    raise AssertionError('angle not found')


def _four_beads(phi_deg):
    """Four points with bond angles of 90° and the given dihedral."""
    phi = np.radians(phi_deg)
    return [np.array(p) for p in (
        (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        (np.cos(phi), np.sin(phi), 1.0))]


def test_helical_turn_sign_and_range():
    # phi0 = -120° puts the minimum of k(1 + cos(phi - phi0)) at +60°.
    turn = MartiniNonBondedForceModel._is_helical_turn
    assert turn(_four_beads(60)) and turn(_four_beads(50)) and turn(_four_beads(140))
    assert not any(turn(_four_beads(phi)) for phi in (-140, -40, 180))
    assert turn([None] * 4)   # no positions: keep the dihedral


@pytest.mark.parametrize('phi, n_dihedrals', [(50, 1), (-140, 0)])
def test_helix_dihedral_is_skipped_where_the_input_is_kinked(phi, n_dihedrals):
    res = ['LEU', 'VAL', 'GLY', 'LYS']
    topo, bb, _ = _topology(res, ['H'] * 4, bb_pos_nm=_four_beads(phi))
    assert len(topo['dihedrals']) == n_dihedrals
    assert _bbb(topo, bb, 1) == ('cos', 96.0, 700.0)   # other helix terms stay


def test_backbone_rules_by_secondary_structure():
    res = ['ALA'] * 8
    ss = ['H', 'H', 'H', 'H', 'C', 'E', 'E', 'E']
    topo, bb, _ = _topology(res, ss)
    bonds = {(i, j): (r0, k) for i, j, r0, k in topo['bonds']}
    assert bonds[(bb[0], bb[1])] == (0.310, 30000.0)   # helix–helix
    assert bonds[(bb[3], bb[4])] == (0.330, 30000.0)   # helix–coil
    assert bonds[(bb[4], bb[5])] == (0.350, 4000.0)
    assert _bbb(topo, bb, 1) == ('cos', 96.0, 700.0)   # all helical
    assert _bbb(topo, bb, 3) == ('reb', 127.0, 20.0)   # helix + coil → lowest k
    assert _bbb(topo, bb, 6) == ('reb', 134.0, 25.0)   # all extended
    # One helix dihedral (residues 0–3), no sheet window of four.
    assert [(d[0], d[3]) for d in topo['dihedrals']] == [(bb[0], bb[3])]
    assert not any(r0 in (0.640, 0.970) for _, _, r0, _ in topo['bonds'])


def test_constraints_share_no_bead_outside_rings():
    """Coupled constraints can make OpenMM's solver diverge (NaN coordinates).

    A helix of VAL/ILE/THR/ALA would branch at every residue if the BB–BB
    bonds were constraints too.
    """
    res = ['ASN', 'GLU', 'ASN', 'VAL', 'THR', 'ILE', 'ALA', 'PHE', 'TRP']
    topo, _, beads = _topology(res, ['H'] * len(res))
    rings = {'HIS', 'PHE', 'TYR', 'TRP'}
    ends = [b for i, j, _ in topo['constraints'] for b in (i, j)
            if res[beads[b]['residue_idx']] not in rings]
    assert len(ends) == 2 * 4                 # BB–SC1 of VAL, THR, ILE and ALA
    assert len(ends) == len(set(ends))


def test_helical_proline_and_sheet_elastic_bonds():
    res = ['ALA', 'PRO', 'ALA', 'ALA', 'ALA', 'ALA', 'ALA']
    ss = ['H', 'H', 'H', 'H', 'C', 'C', 'C']
    topo, bb, _ = _topology(res, ss)
    assert _bbb(topo, bb, 1) == ('reb', 98.0, 100.0)   # helical PRO in middle
    assert _bbb(topo, bb, 2) == ('reb', 98.0, 100.0)   # helical PRO proposes lowest k
    assert _bbb(topo, bb, 3) == ('reb', 127.0, 20.0)   # coil neighbour has lower k
    topo, bb, _ = _topology(['ALA'] * 5, ['E'] * 5)
    elastic = {(i, j): r0 for i, j, r0, _ in topo['bonds'] if r0 in (0.640, 0.970)}
    assert elastic == {(bb[0], bb[2]): 0.640, (bb[1], bb[3]): 0.640,
                       (bb[2], bb[4]): 0.640, (bb[0], bb[3]): 0.970,
                       (bb[1], bb[4]): 0.970}
    assert set(elastic) <= topo['extra_exclusions']


def test_ring_residue_terms():
    topo, bb, beads = _topology(['TRP'], ['C'])
    assert len(topo['vsites']) == 1
    site, parents = topo['vsites'][0]
    assert beads[site]['bead_label'] == 'SC3' and beads[site]['is_vsite']
    assert len(parents) == 4
    assert len(topo['impropers']) == 1
    n = len(beads)
    assert len(topo['extra_exclusions']) == n * (n - 1) // 2
    assert len(topo['constraints']) == 5


def _topology_with_positions(resnames, bb_pos_nm, sg_pos_nm=None, chains=None,
                             dummy=None, elastic=True, gap=None):
    """_build_bonded_topology with explicit BB positions (nm) and SG positions."""
    beads, ranges, bb = [], [], []
    for ri, r in enumerate(resnames):
        lo = len(beads)
        for btype, label, q, _ in c.MARTINI_RESIDUES[r]['beads']:
            beads.append({'residue_idx': ri, 'bead_type': btype, 'bead_label': label,
                          'charge': q, 'pos_nm': np.asarray(bb_pos_nm[ri], float)})
        ranges.append((lo, len(beads)))
        bb.append(lo)
    chains = chains or ['A'] * len(resnames)
    seq = [(ch, i + 1) for i, ch in enumerate(chains)]
    topo = MartiniNonBondedForceModel._build_bonded_topology(
        resnames, ranges, bb, seq, ['C'] * len(resnames), beads,
        residue_sg_nm=sg_pos_nm, is_dummy=dummy, elastic_network=elastic,
        gap_before=gap)
    return topo, bb, ranges


def _elastic(topo):
    return {(i, j): (r0, k) for i, j, r0, k in topo['bonds'] if k == c.MARTINI_EN_FORCE_K}


def test_elastic_network_rules():
    # Ten residues folded so every BB is within 0.9 nm of every other.
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 0.5, (10, 3))
    topo, bb, _ = _topology_with_positions(['ALA'] * 10, pos)
    en = _elastic(topo)
    res_of = {b: ri for ri, b in enumerate(bb)}
    seps = {res_of[j] - res_of[i] for i, j in en}
    assert min(seps) == 4                       # res_min_dist 3: |i−j| ≤ 3 excluded
    assert len(en) == sum(1 for i in range(10) for j in range(i + 4, 10))
    i, j = bb[0], bb[5]
    assert en[(i, j)][0] == pytest.approx(np.linalg.norm(pos[0] - pos[5]), abs=1e-5)
    assert topo['n_elastic'] == len(en)
    # Pairs stay in the nonbonded forces unless MARTINI_EN_EXCLUDE_PAIRS.
    assert c.MARTINI_EN_EXCLUDE_PAIRS is False
    assert not (set(en) & topo['extra_exclusions'])


def test_elastic_network_cutoff_chains_and_dummies():
    pos = np.zeros((10, 3))
    pos[:, 0] = np.arange(10) * 0.2        # residue i and i+5 are 1.0 nm apart
    topo, bb, _ = _topology_with_positions(['ALA'] * 10, pos)
    assert all(r0 <= 0.9 for r0, _ in _elastic(topo).values())
    assert (bb[0], bb[4]) in _elastic(topo) and (bb[0], bb[5]) not in _elastic(topo)
    # Separate chains are separate molecules: no elastic bonds between them.
    topo, bb, _ = _topology_with_positions(['ALA'] * 10, np.zeros((10, 3)),
                                           chains=['A'] * 5 + ['B'] * 5)
    assert all((i < bb[5]) == (j < bb[5]) for i, j in _elastic(topo))
    # Dummy gap beads get no elastic bonds.
    dummy = [False] * 10
    dummy[6] = True
    topo, bb, _ = _topology_with_positions(['ALA'] * 10, np.zeros((10, 3)), dummy=dummy)
    assert all(bb[6] not in pair for pair in _elastic(topo))
    # Off switch.
    topo, _, _ = _topology_with_positions(['ALA'] * 10, np.zeros((10, 3)), elastic=False)
    assert topo['n_elastic'] == 0 and not _elastic(topo)


def test_chain_gaps_come_from_ca_distance():
    # Å: bonded, bonded, gap, then another chain (never a gap).
    ca = [np.array([x, 0.0, 0.0]) / 10 for x in (0.0, 3.8, 7.6, 14.0, 60.0)]
    assert MartiniNonBondedForceModel._find_chain_gaps(list('AAAAB'), ca) == [
        False, False, False, True, False]


@pytest.mark.parametrize('spacing, elastic, tether', [
    (0.35, True, False),   # ends 0.35 nm apart: linked by the elastic network
    (0.35, False, True),
    (2.0, True, True),     # ends beyond the elastic-network cutoff
])
def test_no_backbone_terms_across_a_gap(spacing, elastic, tether):
    pos = np.zeros((10, 3))
    pos[:, 0] = np.arange(10) * 0.35
    pos[5:, 0] += spacing - 0.35
    gap = [ri == 5 for ri in range(10)]
    topo, bb, _ = _topology_with_positions(['GLY'] * 10, pos, elastic=elastic, gap=gap)

    def crosses(beads):
        return min(beads) < bb[5] <= max(beads)

    assert not any(crosses(e) for e in topo['graph_edges'])
    assert not any(crosses(a[:3]) for a in topo['angles'])
    # Exactly one bond joins the two ends, at their input distance.
    ends = [b for b in topo['bonds'] if b[:2] == (bb[4], bb[5])]
    assert ends == [(bb[4], bb[5], pytest.approx(spacing), c.MARTINI_EN_FORCE_K)]
    assert (len(topo['bonds']) - topo['n_elastic'] == 8 + tether)


def test_disulfides_and_their_effect_on_elastic_network():
    res = ['CYS'] + ['ALA'] * 8 + ['CYS']
    pos = np.zeros((10, 3))
    pos[:, 0] = np.arange(10) * 2.0                 # far apart: no elastic bonds
    sg = [None] * 10
    sg[0] = np.array([0.0, 0.0, 0.0])
    sg[9] = np.array([0.205, 0.0, 0.0])             # typical S–S 0.205 nm
    topo, bb, ranges = _topology_with_positions(res, pos, sg_pos_nm=sg)
    assert topo['disulfides'] == [(0, 9)]
    sc0, sc9 = ranges[0][0] + 1, ranges[9][0] + 1
    assert (sc0, sc9, c.MARTINI_DISULFIDE_R0_NM) in topo['constraints']
    assert (sc0, sc9) in topo['extra_exclusions']
    # Too far apart: no bridge.
    sg[9] = np.array([0.25, 0.0, 0.0])
    topo, _, _ = _topology_with_positions(res, pos, sg_pos_nm=sg)
    assert topo['disulfides'] == []
    # A bridge makes its residues graph neighbours, so residues 1 and 9 are
    # 2 hops apart (1–0–9) and get no elastic bond.
    pos = np.zeros((10, 3))                          # everything within 0.9 nm
    sg[9] = np.array([0.205, 0.0, 0.0])
    with_ss, bb, _ = _topology_with_positions(res, pos, sg_pos_nm=sg)
    without, _, _ = _topology_with_positions(res, pos, sg_pos_nm=None)
    assert (bb[1], bb[9]) in _elastic(without)
    assert (bb[1], bb[9]) not in _elastic(with_ss)


def test_disulfide_pair_lj_would_dominate_maps():
    """Why the bridged SC1 pair is excluded: its LJ at 0.24 nm is huge."""
    sig = pair(c.MARTINI_PAIR_SIGMA_NM, 'TC6', 'TC6')
    eps = pair(c.MARTINI_PAIR_EPS_KJ, 'TC6', 'TC6')
    sr6 = (sig / c.MARTINI_DISULFIDE_R0_NM) ** 6
    assert 4 * eps * (sr6 ** 2 - sr6) > 300


def test_production_ns_to_steps():
    from proteogram.v2.proteogram import MARTINI_DEFAULT_PRODUCTION_NS, martini_production_steps
    assert MARTINI_DEFAULT_PRODUCTION_NS == 2.0
    assert martini_production_steps(2) == 100000 == MartiniNonBondedForceModel.DEFAULT_PRODUCTION_STEPS
    assert martini_production_steps(5) == 250000
    assert martini_production_steps(0.1) == 5000
    for bad in (0, -1, 0.05, 1.25):
        with pytest.raises(ValueError):
            martini_production_steps(bad)


def test_pdb_copy_with_cryst1(tmp_path):
    """DSSP 4.0.x needs a CRYST1 record; ASTRAL .ent files have none."""
    import os
    from proteogram.v2.martini_nonbonded_forces import _pdb_copy_with_cryst1
    atom = "ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\n"
    src = tmp_path / 'd1abca_.ent'
    src.write_text("REMARK  99 ASTRAL header\n" + atom + "END\n")
    tmp = _pdb_copy_with_cryst1(str(src))
    try:
        lines = open(tmp).read().splitlines()
        assert lines[0].startswith('REMARK') and lines[2] == atom.rstrip('\n')
        cryst1 = lines[1]
        assert cryst1.startswith('CRYST1') and cryst1[55:66].strip() == 'P 1'
        assert float(cryst1[6:15]) == 1.0 and float(cryst1[33:40]) == 90.0
    finally:
        os.remove(tmp)
    # Files that already have CRYST1 are left alone.
    src.write_text(lines[1] + "\n" + atom)
    assert _pdb_copy_with_cryst1(str(src)) is None
