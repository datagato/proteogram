"""Position restraints used during Martini minimization and equilibration.

Unlike test_martini_topology.py, these build a small OpenMM system (a short
synthetic peptide in water) and run a few MD steps on it.
"""

import numpy as np
import pytest
from openmm import (
    Context, CustomExternalForce, Platform, System, Vec3, VerletIntegrator,
)
from openmm.unit import kilojoules_per_mole, nanometer

from proteogram.common import constants as c
from proteogram.v2.martini_nonbonded_forces import MartiniNonBondedForceModel

# Residues 5 and 6 are missing: a chain break, or two dummy beads with fill_gaps.
SEQUENCE = [(1, 'ALA'), (2, 'TRP'), (3, 'GLY'), (4, 'LYS'), (7, 'SER'), (8, 'ALA')]
SIDE_ATOMS = {
    'ALA': ['CB'], 'GLY': [], 'SER': ['CB', 'OG'],
    'LYS': ['CB', 'CG', 'CD', 'CE', 'NZ'],
    'TRP': ['CB', 'CG', 'CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2'],
}


@pytest.fixture
def pdb_path(tmp_path):
    lines, serial = [], 1
    for num, resname in SEQUENCE:
        x0 = 3.5 * num
        atoms = [('N', x0 - 1.2, 0.5, 0.0), ('CA', x0, 0.0, 0.0),
                 ('C', x0 + 1.2, 0.5, 0.0), ('O', x0 + 1.2, 1.7, 0.0)]
        sign = 1 if num % 2 else -1
        for n, name in enumerate(SIDE_ATOMS[resname]):
            atoms.append((name, x0 + 0.7 * (n % 3), sign * 1.5 * (n // 3 + 1),
                          1.0 + 0.6 * (n % 2)))
        for name, x, y, z in atoms:
            lines.append(f"ATOM  {serial:5d}  {name:<3s} {resname} A{num:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {name[0]}\n")
            serial += 1
    path = tmp_path / 'peptide.pdb'
    path.write_text(''.join(lines) + 'END\n')
    return str(path)


@pytest.fixture(autouse=True)
def no_dssp(monkeypatch):
    monkeypatch.setattr(MartiniNonBondedForceModel, '_get_dssp_ss',
                        staticmethod(lambda model, path, info: ['C'] * len(info)))


def restraint_force(model):
    forces = [f for f in model.system.getForces() if isinstance(f, CustomExternalForce)]
    assert len(forces) <= 1
    return forces[0] if forces else None


def restrained_beads(model):
    force = restraint_force(model)
    return [force.getParticleParameters(i)[0] for i in range(force.getNumParticles())]


def test_backbone_restrained_to_input_by_default(pdb_path):
    model = MartiniNonBondedForceModel(pdb_path, fill_gaps=True)
    model.setup_system()
    bb = model._bb_bead_indices[~model._dummy_residue_mask]
    assert model._dummy_residue_mask.sum() == 2 and len(bb) == len(SEQUENCE)
    assert restrained_beads(model) == bb.tolist()

    force = restraint_force(model)
    assert force.getGlobalParameterDefaultValue(0) == c.MARTINI_POSRES_FORCE_K == 1000.0
    for i, b in enumerate(bb):
        ref = force.getParticleParameters(i)[1]
        assert ref == pytest.approx(list(model.positions[b].value_in_unit(nanometer)))


def test_sidechain_option_skips_dummies_and_virtual_sites(pdb_path):
    model = MartiniNonBondedForceModel(pdb_path, restrain_sidechains=True, restraint_k=500,
                                       fill_gaps=True)
    model.setup_system()
    dummy_beads = np.flatnonzero(model._dummy_residue_mask[model._bead_to_residue])
    vsites = np.flatnonzero(model._vsite_mask)
    assert len(dummy_beads) == 2 and len(vsites) == 1   # TRP SC3
    expected = set(range(model._n_protein_beads)) - set(dummy_beads) - set(vsites)
    assert set(restrained_beads(model)) == expected
    assert restraint_force(model).getGlobalParameterDefaultValue(0) == 500


def test_gap_is_a_chain_break_by_default(pdb_path):
    model = MartiniNonBondedForceModel(pdb_path)
    model.setup_system()
    assert len(model._residue_names) == len(SEQUENCE)
    assert not model._dummy_residue_mask.any()


def test_restraints_can_be_turned_off(pdb_path):
    model = MartiniNonBondedForceModel(pdb_path, position_restraints=False)
    model.setup_system()
    assert restraint_force(model) is None


def test_restraint_energy_is_harmonic_and_periodic():
    system = System()
    system.addParticle(72.0)
    system.setDefaultPeriodicBoxVectors(Vec3(4, 0, 0), Vec3(0, 4, 0), Vec3(0, 0, 4))
    system.addForce(MartiniNonBondedForceModel._build_position_restraint_force(
        np.array([0]), np.array([[0.1, 2.0, 2.0]]), 1000.0))
    context = Context(system, VerletIntegrator(0.001),
                      Platform.getPlatformByName('Reference'))
    for x in (0.2, 4.2, -3.8):   # 0.1 nm away, in different periodic images
        context.setPositions([Vec3(x, 2.0, 2.0)])
        energy = context.getState(getEnergy=True).getPotentialEnergy()
        assert energy.value_in_unit(kilojoules_per_mole) == pytest.approx(5.0, rel=1e-4)


def record_steps(monkeypatch):
    """Replace MD stepping by a log of (stage, steps, steps_before, k in context)."""
    log = []

    def step(self, stage, steps, log_interval, steps_before=0):
        params = dict(self.simulation.context.getParameters())
        log.append((stage, steps, steps_before, params.get('k_posres')))

    monkeypatch.setattr(MartiniNonBondedForceModel, '_step_with_energy_logging', step)
    return log


def test_npt_releases_restraints_for_last_100_ps(pdb_path, monkeypatch):
    log = record_steps(monkeypatch)
    model = MartiniNonBondedForceModel(pdb_path)
    model.setup_system()
    model.equilibrate_nvt(steps=25000)
    assert restraint_force(model) is not None
    model.equilibrate_npt(steps=25000)
    assert restraint_force(model) is None
    # 10 fs steps: 10,000 steps = 100 ps without restraints.
    assert log == [('nvt', 25000, 0, 1000.0),
                   ('npt', 15000, 0, 1000.0), ('npt', 10000, 15000, 0.0)]


def test_release_is_at_most_half_of_a_short_stage(pdb_path, monkeypatch):
    log = record_steps(monkeypatch)
    model = MartiniNonBondedForceModel(pdb_path)
    model.setup_system()
    model.equilibrate_npt(steps=1000)
    assert log == [('npt', 500, 0, 1000.0), ('npt', 500, 500, 0.0)]


@pytest.mark.parametrize('restraints', [True, False])
def test_pipeline_production_is_unrestrained(pdb_path, monkeypatch, restraints):
    """Whole pipeline, including NPT, which small proteins used to skip."""
    seen = []
    original = MartiniNonBondedForceModel._create_new_simulation

    def create(self):
        original(self)
        seen.append('k_posres' in self.simulation.context.getParameters())

    monkeypatch.setattr(MartiniNonBondedForceModel, '_create_new_simulation', create)
    model = MartiniNonBondedForceModel(pdb_path, position_restraints=restraints)
    results = model.run_full_pipeline(
        nvt_steps=200, npt_steps=200, production_steps=100, energy_calc_interval=50)
    # Minimization, NVT, NPT, production.
    assert seen == [restraints, restraints, restraints, False]
    assert all(m.shape == (len(SEQUENCE),) * 2 and np.isfinite(m).all() for m in results)


def test_debug_times_continue_across_the_release(pdb_path):
    model = MartiniNonBondedForceModel(pdb_path)
    model.debug = True
    model.setup_system()
    model._create_new_simulation()
    model.minimize_energy()
    model.equilibrate_npt(steps=200, report_interval=50)
    assert model.energy_log['npt']['time_ps'] == pytest.approx([0.5, 1.0, 1.5, 2.0])


@pytest.mark.parametrize('option, expected', [
    (None, {}), (False, {'position_restraints': False}), (True, {'position_restraints': True})])
def test_proteogram_v2_passes_the_option(pdb_path, monkeypatch, option, expected):
    from proteogram.v2 import proteogram as pg

    class Stop(Exception):
        pass

    def fake_model(**kwargs):
        got = {k: v for k, v in kwargs.items() if k == 'position_restraints'}
        assert got == expected
        raise Stop

    proteogram = pg.ProteogramV2(pdb_path, 'out', 'A', cg_method='martini',
                                 position_restraints=option)
    monkeypatch.setattr(pg, 'MartiniNonBondedForceModel', fake_model)
    with pytest.raises(Stop):
        proteogram.calculate_proteogram()
