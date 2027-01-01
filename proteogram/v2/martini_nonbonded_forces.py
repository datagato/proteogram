"""Martini 3 coarse-grained non-bonded force model for proteogram calculation.

Multi-bead-per-residue CG model using the Martini 3 force field (Souza et al.,
Nat. Methods 2021) with martinize2's martini3001 protein topology: Martini 3
bead types, masses, bonds, constraints, angles, ring dihedrals, the TRP virtual
site and secondary-structure-dependent backbone terms. Explicit CG water (W
beads, ~4 H₂O each) and Na⁺/Cl⁻ ions neutralize the system and add 0.15 M salt.
A martinize2-style BB elastic network and CYS–CYS disulfide constraints are on
by default (``elastic_network`` / ``disulfides`` arguments). Backbone position
restraints hold the input structure during minimization and equilibration, also
by default (``position_restraints``), and are gone before production. Not
included: Gō model, charged termini and the optional side-chain "scFix" corrections.

Residue representation
----------------------
Each residue contributes one backbone (BB) bead at the N/CA/C/O centroid plus
0–5 sidechain beads at centroids of the atoms martini3001 maps to them. Missing
atoms fall back to CA automatically (common in sidechain-stripped PDBs).

  GLY                                          1 bead  (BB only)
  ALA/VAL/LEU/ILE/PRO/MET/CYS/
  SER/THR/ASN/GLN/ASP/GLU                      2 beads (BB + SC1)
  LYS/ARG                                      3 beads (BB + SC1 + SC2)
  HIS/PHE                                      4 beads (BB + 3-bead ring)
  TYR                                          5 beads (BB + 4-bead ring)
  TRP                                          6 beads (BB + 5 ring beads, SC3 a virtual site)

Bead types, masses and LJ parameters
------------------------------------
Every bead has its real Martini 3 particle type (e.g. SER SC1 = TP1, ARG SC1 =
SC3, HIS = TC4/TN6d/TN5a). σ_ij and ε_ij for all 24 types used come straight
from martini_v3.0.0.itp [nonbond_params] (no combining rule); see
MARTINI_PAIR_SIGMA_NM / MARTINI_PAIR_EPS_KJ in proteogram/common/constants.py.
Masses follow bead size: regular 72, small 54, tiny 36 Da; Na⁺ 36, Cl⁻ 35.453 Da.

Bonded interactions
-------------------
  HarmonicBondForce     side-chain bonds (residue-specific r0 and k); coil BB–BB
                        (0.350 nm, k=4000); sheet elastic bonds; elastic
                        network (BB pairs ≤ 0.9 nm, > 3 residues apart, k=700)
  Constraints           stiff side-chain bonds and rings; helical BB–BB
                        (0.310 nm, or 0.330 nm next to a non-helical residue);
                        disulfides (CYS SC1–SC1, 0.24 nm)
  CustomAngleForce ×2   restricted bending for coil/turn/bend/sheet BB–BB–BB;
                        cosine-harmonic for helix BB–BB–BB and side chains
  PeriodicTorsionForce  helix BB–BB–BB–BB dihedrals
  CustomTorsionForce    TYR/TRP ring impropers
Secondary structure comes from DSSP; without it every residue is coil.

Non-bonded interactions
-----------------------
  CustomNonbondedForce  LJ-12-6, explicit Martini 3 pair table via
                        Discrete2DFunction, potential-shifted to zero at 1.1 nm
  CustomNonbondedForce  reaction-field Coulomb, ε_r = 15, ε_rf = ∞, 1.1 nm
  Exclusions            1-2/1-3 pairs over bonds and constraints, all
                        intra-residue pairs for ring residues

Output format
-------------
Returns 5 NxN matrices (N = number of residues, upper triangle populated):
  [vdw_att, vdw_rep, es_att, es_rep, dist_avg]

B×B bead-level energies are aggregated to N×N by summing over all bead pairs
belonging to each residue pair. The distance matrix uses BB–BB bead distances.
Format is identical to NonBondedForceModel and CGNonBondedForceModel so
ProteogramV2 can swap models without changes to the downstream pipeline.

Typical speedup vs atomistic: 10–30× (no explicit solvent, 10× larger timestep,
fewer degrees of freedom per residue than all-atom).
"""

import gc
import io
import linecache
import os
import sys
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from openmm.app import (
    PDBFile, Topology, Simulation, Element, StateDataReporter,
)
from openmm import (
    LangevinMiddleIntegrator, MonteCarloBarostat, Platform, System,
    HarmonicBondForce, CustomAngleForce, PeriodicTorsionForce,
    CustomTorsionForce, CustomNonbondedForce, CustomExternalForce,
    LocalCoordinatesSite, Vec3,
    Discrete2DFunction,
)
from openmm.unit import (
    kelvin, picosecond, femtoseconds, nanometer,
    kilojoules_per_mole, dalton, bar,
)
from Bio.PDB.PDBParser import PDBParser

from ..common.constants import (
    RESIDUE_LIST,
    MODIFIED_RESIDUES_TO_STANDARD,
    MARTINI_COULOMB_K            as _COULOMB_K,
    MARTINI_SOLVENT_CUTOFF_NM    as _SOLVENT_CUTOFF_NM,
    MARTINI_RF_K                 as _RF_K,
    MARTINI_RF_C                 as _RF_C,
    MARTINI_SOLVENT_BUFFER_NM    as _SOLVENT_BUFFER_NM,
    MARTINI_SALT_CONC_M          as _SALT_CONC_M,
    MARTINI_BEAD_TYPE_PARAMS     as _BEAD_TYPE_PARAMS,
    MARTINI_BEAD_TYPE_INDEX      as _BEAD_TYPE_INDEX,
    MARTINI_TYPE_MASS_DA         as _TYPE_MASS_DA,
    MARTINI_PAIR_SIGMA_NM        as _PAIR_SIGMA,
    MARTINI_PAIR_EPS_KJ          as _PAIR_EPS,
    MARTINI_PAIR_LJ_REP_SHIFT_KJ as _LJ_REP_SHIFT,
    MARTINI_PAIR_LJ_ATT_SHIFT_KJ as _LJ_ATT_SHIFT,
    MARTINI_RESIDUES             as _RESIDUES,
    MARTINI_DSSP_TO_SS           as _DSSP_TO_SS,
    MARTINI_BB_BB_R0             as _BB_BB_R0,
    MARTINI_BB_BB_K              as _BB_BB_K,
    MARTINI_BB_BB_HELIX_R0       as _BB_BB_HELIX_R0,
    MARTINI_BB_BB_HELIX_MIX_R0   as _BB_BB_HELIX_MIX_R0,
    MARTINI_BB_BB_HELIX_K        as _BB_BB_HELIX_K,
    MARTINI_BBB_ANGLES           as _BBB_ANGLES,
    MARTINI_BBB_HELIX_PRO_MIDDLE as _BBB_HELIX_PRO_MIDDLE,
    MARTINI_BB_HELIX_DIHEDRAL    as _BB_HELIX_DIHEDRAL,
    MARTINI_BB_SHEET_ELASTIC     as _BB_SHEET_ELASTIC,
    MARTINI_USE_ELASTIC_NETWORK  as _USE_ELASTIC_NETWORK,
    MARTINI_EN_FORCE_K           as _EN_FORCE_K,
    MARTINI_EN_LOWER_NM          as _EN_LOWER_NM,
    MARTINI_EN_UPPER_NM          as _EN_UPPER_NM,
    MARTINI_EN_RES_MIN_DIST      as _EN_RES_MIN_DIST,
    MARTINI_EN_EXCLUDE_PAIRS     as _EN_EXCLUDE_PAIRS,
    MARTINI_USE_DISULFIDES       as _USE_DISULFIDES,
    MARTINI_DISULFIDE_SG_CUTOFF_NM as _DISULFIDE_SG_CUTOFF_NM,
    MARTINI_DISULFIDE_R0_NM      as _DISULFIDE_R0_NM,
    MARTINI_GAP_CA_CUTOFF_NM     as _GAP_CA_CUTOFF_NM,
    MARTINI_FILL_GAPS            as _FILL_GAPS,
    MARTINI_USE_POSITION_RESTRAINTS as _USE_POSITION_RESTRAINTS,
    MARTINI_POSRES_FORCE_K       as _POSRES_FORCE_K,
    MARTINI_POSRES_SIDECHAINS    as _POSRES_SIDECHAINS,
    MARTINI_POSRES_RELEASE_PS    as _POSRES_RELEASE_PS,
    MARTINI_WATER_MASS           as _WATER_MASS,
    MARTINI_ION_MASS_NA          as _ION_MASS_NA,
    MARTINI_ION_MASS_CL          as _ION_MASS_CL,
)

# Martini type of the dummy GLY backbone bead inserted at gaps by fill_gaps.
_DUMMY_BB_TYPE = _RESIDUES['GLY']['beads'][0][0]

# Global parameter holding the position-restraint force constant.
_POSRES_PARAMETER = 'k_posres'

# Placeholder unit cell (P 1, 1 Å cube) for PDB files without a CRYST1 record.
_PLACEHOLDER_CRYST1 = (
    f"CRYST1{1.0:9.3f}{1.0:9.3f}{1.0:9.3f}{90.0:7.2f}{90.0:7.2f}{90.0:7.2f}"
    f" {'P 1':<11}{1:4d}\n"
)


def _pdb_copy_with_cryst1(pdb_path: str) -> Optional[str]:
    """Write a temporary copy of a PDB file with a CRYST1 record, for DSSP 4.0.x.

    The placeholder CRYST1 line goes just before the first ATOM/HETATM/MODEL
    record. Returns the temporary file's path (the caller deletes it), or None
    if the file already has a CRYST1 record or cannot be read.
    """
    try:
        with open(pdb_path) as fh:
            lines = fh.readlines()
    except OSError:
        return None
    if any(line.startswith('CRYST1') for line in lines):
        return None
    first = next((i for i, line in enumerate(lines)
                  if line.startswith(('ATOM', 'HETATM', 'MODEL'))), None)
    if first is None:
        return None
    lines.insert(first, _PLACEHOLDER_CRYST1)
    fd, tmp = tempfile.mkstemp(suffix='.pdb', prefix='dssp_')
    with os.fdopen(fd, 'w') as fh:
        fh.writelines(lines)
    return tmp


class MartiniNonBondedForceModel:
    """Martini 3 multi-bead CG MD model for residue-residue interaction maps.

    Each residue is represented by 1–6 beads depending on sidechain complexity.
    Bead positions are computed as centroids of the corresponding heavy atoms in
    the PDB (backbone atoms for BB; sidechain atom subsets for SC beads).

    Bead-level B×B energies are aggregated to residue-level N×N matrices so
    the output format matches NonBondedForceModel and CGNonBondedForceModel.

    Attributes:
        pdb_path (str): Path to input PDB file.
        temperature (Quantity): Simulation temperature.
        timestep (Quantity): Integration timestep (default 10 fs).
        use_gpu (bool): Use CUDA platform if True.
        elastic_network (bool): Add the martinize2 BB elastic network
            (default MARTINI_USE_ELASTIC_NETWORK).
        disulfides (bool): Add CYS–CYS disulfide constraints
            (default MARTINI_USE_DISULFIDES).
        position_restraints (bool): Restrain backbone beads to the input
            structure during minimization and equilibration
            (default MARTINI_USE_POSITION_RESTRAINTS).
        restrain_sidechains (bool): Restrain side-chain beads as well
            (default MARTINI_POSRES_SIDECHAINS).
        restraint_k (float): Restraint force constant in kJ/(mol·nm²)
            (default MARTINI_POSRES_FORCE_K).
        fill_gaps (bool): Bridge jumps in residue numbering with dummy GLY
            beads instead of breaking the chain where residues are missing
            (default MARTINI_FILL_GAPS, off; it often fails).
        topology: OpenMM Topology.
        positions: Bead positions (list of Vec3).
        system (System): OpenMM System.
        simulation (Simulation): OpenMM Simulation.
    """

    DEFAULT_TEMPERATURE        = 310.15  # K (37 °C, physiological)
    DEFAULT_FRICTION           = 1.0     # 1/ps
    DEFAULT_TIMESTEP            = 10.0    # fs — equilibration (conservative while system settles)
    DEFAULT_PRODUCTION_TIMESTEP = 20.0    # fs — production (standard Martini 3 W-model timestep)
    DEFAULT_NVT_STEPS           = 25000   # 250 ps at 10 fs/step
    DEFAULT_PRODUCTION_STEPS    = 100000  # 2 ns at 20 fs/step (energy maps plateau by ~2 ns)
    DEFAULT_REPORTING_INTERVAL = 2500
    DEFAULT_ENERGY_INTERVAL    = 5000

    def __init__(
        self,
        pdb_path: str,
        output_dir: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        timestep: float = DEFAULT_TIMESTEP,
        use_gpu: bool = False,
        elastic_network: bool = _USE_ELASTIC_NETWORK,
        disulfides: bool = _USE_DISULFIDES,
        position_restraints: bool = _USE_POSITION_RESTRAINTS,
        restrain_sidechains: bool = _POSRES_SIDECHAINS,
        restraint_k: float = _POSRES_FORCE_K,
        fill_gaps: bool = _FILL_GAPS,
        **kwargs,
    ):
        self.pdb_path    = pdb_path
        self.output_dir  = Path(output_dir) if output_dir else Path(pdb_path).parent
        self.temperature = temperature * kelvin
        self.timestep    = timestep * femtoseconds
        self.elastic_network = elastic_network
        self.disulfides      = disulfides
        self.position_restraints = position_restraints
        self.restrain_sidechains = restrain_sidechains
        self.restraint_k         = restraint_k
        self.fill_gaps           = fill_gaps
        self.use_gpu     = use_gpu
        self.debug       = False

        self.topology   = None
        self.positions  = None
        self.system     = None
        self.simulation = None

        # Per-bead parameter arrays — populated by setup_system()
        self._residue_names:    list[str]           = []
        self._n_protein_beads:  int                 = 0     # B_prot; solvent beads follow
        self._bead_to_residue:  np.ndarray | None   = None  # (B_prot,) residue index per bead
        self._bb_bead_indices:  np.ndarray | None   = None  # (N,) BB bead index per residue
        self._bead_type_idx:    np.ndarray | None   = None  # (B_prot,) integer type index
        self._bead_sigmas:      np.ndarray | None   = None  # (B_prot,) LJ sigma (nm)  [kept for energy extraction]
        self._bead_epsilons:    np.ndarray | None   = None  # (B_prot,) LJ epsilon (kJ/mol)
        self._bead_charges:     np.ndarray | None   = None  # (B_prot,) charge (e)
        self._indicator:        np.ndarray | None   = None  # (N, B_prot) aggregation matrix
        self._bead_valid_mask:  np.ndarray | None   = None  # (B_prot, B_prot) non-excluded upper triangle
        self._box_lengths:      np.ndarray | None   = None  # (3,) box edge lengths in nm
        self._openmm_exclusions: list[tuple[int, int]] = []

        self.energy_log = {
            'initial':      {'time_ps': [], 'energy_kj': [], 'stage': 'Initial'},
            'minimization': {'time_ps': [], 'energy_kj': [], 'stage': 'Minimization'},
            'nvt':          {'time_ps': [], 'energy_kj': [], 'stage': 'NVT Equilibration'},
            'npt':          {'time_ps': [], 'energy_kj': [], 'stage': 'NPT Equilibration'},
            'production':   {'time_ps': [], 'energy_kj': [], 'stage': 'Production'},
        }

    # ── context manager / cleanup ─────────────────────────────────────────────

    def __del__(self):
        try:
            self.cleanup_all_resources()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cleanup_all_resources()
        return False

    def cleanup_all_resources(self, final_run: bool = False) -> None:
        try:
            linecache.clearcache()
        except Exception:
            pass
        if self.simulation is not None:
            try:
                self.simulation.reporters.clear()
            except Exception:
                pass
            sim, self.simulation = self.simulation, None
            del sim
        for _ in range(3):
            gc.collect()
        if final_run:
            self.system   = None
            self.topology = None
            self.positions = None
        if self.use_gpu:
            self._clear_cuda_cache()

    def _clear_cuda_cache(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ── secondary structure ───────────────────────────────────────────────────

    @staticmethod
    def _get_dssp_ss(model, pdb_path: str, residue_seq_info: list) -> list[str]:
        """Return each residue's Martini secondary-structure class from DSSP.

        DSSP codes map to Martini classes as in martinize2 (vermouth
        dssp.SS_CG): H/G/I → helix 'H', E/B → extended 'E', T → turn 'T',
        S → bend 'S', anything else → coil 'C'. Residues DSSP does not report
        (including dummy gap beads) are coil. If DSSP is unavailable (mkdssp
        not installed, or Bio.PDB.DSSP fails), every residue is coil and a
        warning is printed, since the helix and sheet backbone terms are then
        never applied.
        """
        # Bio.PDB.DSSP infers the format from the extension and rejects .ent
        # (the ASTRAL/SCOP extension), so pass it explicitly.
        suffix = Path(pdb_path).suffix.lower()
        file_type = 'MMCIF' if suffix in ('.cif', '.mmcif') else 'PDB'

        def run_dssp(path):
            """DSSP on path; returns (dssp or None, exception, mkdssp stderr)."""
            # Biopython passes mkdssp's stderr on as a warning. DSSP 4.x starts
            # it with "does not seem to be an mmCIF file" for PDB input, which
            # is noise when DSSP then succeeds but holds the real error when it
            # fails, so record the warnings and only report them on failure.
            recorded = []
            try:
                from Bio.PDB.DSSP import DSSP
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter('always')
                    return DSSP(model, path, file_type=file_type), None, ''
            except Exception as exc:
                stderr = ' | '.join(
                    line.strip() for w in recorded
                    for line in str(w.message).splitlines() if line.strip())
                return None, exc, stderr

        dssp, exc, stderr = run_dssp(pdb_path)
        if dssp is None and file_type == 'PDB':
            # DSSP 4.0.x rejects PDB files without a CRYST1 record ("Expected
            # record CRYST1 but found ATOM"); ASTRAL .ent files have none. Retry
            # on a copy with a placeholder P 1 unit cell before the first atom.
            # DSSP assigns secondary structure from coordinates only, so the
            # placeholder cell does not affect the result.
            patched = _pdb_copy_with_cryst1(pdb_path)
            if patched is not None:
                try:
                    dssp, exc2, stderr2 = run_dssp(patched)
                finally:
                    os.remove(patched)
                if dssp is None:
                    exc, stderr = exc2, stderr2
        if dssp is None:
            detail = f"; mkdssp said: {stderr[:500]}" if stderr else ''
            print(f"  WARNING: DSSP unavailable ({type(exc).__name__}: {exc}{detail}); "
                  "treating every residue as coil for the backbone terms.")
            return ['C'] * len(residue_seq_info)
        classes = []
        for chain_id, seq_num in residue_seq_info:
            key = (chain_id, (' ', seq_num, ' '))
            code = dssp[key][2] if key in dssp else '-'
            classes.append(_DSSP_TO_SS.get(code, 'C'))
        return classes

    # ── bead position helper ──────────────────────────────────────────────────

    @staticmethod
    def _compute_bead_position(residue, atoms: list) -> np.ndarray:
        """Return the weighted centroid (Å) of a bead's atoms, falling back to CA/N/C.

        ``atoms`` holds PDB atom names, or (name, weight) pairs for atoms that
        Martini 3 splits between beads (the PHE ring). Missing atoms are
        skipped; if none are present the bead sits on CA (then N, then C).
        """
        coords, weights = [], []
        for entry in atoms:
            name, weight = (entry, 1.0) if isinstance(entry, str) else entry
            if name in residue:
                coords.append(residue[name].get_vector().get_array())
                weights.append(weight)
        if coords:
            return np.average(coords, axis=0, weights=weights)
        for fallback in ('CA', 'N', 'C'):
            if fallback in residue:
                return residue[fallback].get_vector().get_array()
        raise KeyError(
            f"Residue {residue.resname} {residue.id} has no usable atoms "
            f"(tried {atoms} + CA/N/C fallbacks)"
        )

    # ── system setup ──────────────────────────────────────────────────────────

    def setup_system(self) -> None:
        """Build multi-bead Martini topology and force field from the PDB file.

        Steps:
          1. Extract residue heavy-atom positions via Biopython; compute bead
             centroids for each bead definition in MARTINI_RESIDUES.
          2. Build protein-only numpy parameter arrays (sigma, epsilon, charge),
             the (N, B_prot) indicator matrix, the Martini 3 bonded topology
             (with DSSP secondary structure), and the exclusion mask.
          3. Solvate: place W beads on a cubic grid (_build_solvent_box), remove
             clashes with protein beads.
          4. Add ions: neutralize net protein charge and add 0.15 M NaCl
             (_add_ions), replacing randomly selected water beads.
          5. Build OpenMM Topology (protein chain P, solvent chain S, ion chain I)
             with periodic box vectors set.
          6. Build OpenMM System — protein particles (Martini 3 masses, TRP
             virtual sites), water particles, ion particles; bonds, constraints,
             angles and dihedrals for the protein; shifted LJ-12-6 and
             reaction-field Coulomb as CutoffPeriodic CustomNonbondedForces
             covering all particles; MonteCarloBarostat at 1 bar; position
             restraints on the protein (removed again before production).
        """
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("protein", self.pdb_path)
        model_struct = structure[0]

        # ── Step 1: collect protein beads from PDB residues ───────────────────
        beads_data: list[dict] = []
        residue_names: list[str] = []
        residue_bead_ranges: list[tuple[int, int]] = []
        bb_bead_indices: list[int] = []
        residue_seq_info: list[tuple[str, int]] = []  # (chain_id, seq_num)
        residue_ca_nm: list[np.ndarray] = []   # CA position (nm) for gap detection
        residue_sg_nm: list = []   # CYS SG position (nm) for disulfide detection, else None

        for chain in model_struct.get_chains():
            for res in chain:
                raw = res.resname.strip()
                resname = MODIFIED_RESIDUES_TO_STANDARD.get(raw, raw)
                res_topology = _RESIDUES.get(resname)
                if res_topology is None:
                    continue  # HETATM, solvent, unknown residue — skip
                bead_defs = res_topology['beads']
                if 'CA' not in res:
                    continue  # no alpha carbon — BB bead position unreliable, skip

                ri = len(residue_names)
                residue_names.append(resname)
                residue_seq_info.append((chain.id, res.id[1]))
                residue_ca_nm.append(res['CA'].get_vector().get_array() / 10.0)
                residue_sg_nm.append(
                    res['SG'].get_vector().get_array() / 10.0
                    if resname == 'CYS' and 'SG' in res else None)
                first_bead = len(beads_data)

                for bead_type, bead_label, charge, atom_names in bead_defs:
                    pos_ang = self._compute_bead_position(res, atom_names)
                    beads_data.append({
                        'residue_idx': ri,
                        'bead_type':   bead_type,
                        'bead_label':  bead_label,
                        'charge':      charge,
                        'pos_nm':      pos_ang / 10.0,  # Å → nm
                    })

                bb_bead_indices.append(first_bead)  # BB is always first bead
                residue_bead_ranges.append((first_bead, len(beads_data)))

        if not beads_data:
            raise ValueError(f"No recognised residues found in {self.pdb_path}")

        # ── Chain gaps ────────────────────────────────────────────────────────
        # By default the chain is broken where consecutive CA atoms are too far
        # apart to be bonded (see _build_bonded_topology).
        gap_before = [False] * len(residue_names)
        if not self.fill_gaps:
            gap_before = self._find_chain_gaps(
                [chain_id for chain_id, _ in residue_seq_info], residue_ca_nm)
            if any(gap_before):
                print(f"  Chain breaks: {sum(gap_before)} (missing residues)")

        # ── Gap filling (fill_gaps only): dummy GLY beads at backbone gaps ────
        # When consecutive residues within the same chain are not sequence-
        # adjacent (missing loop in crystal structure), insert dummy GLY BB
        # beads at linearly interpolated positions to restore chain connectivity.
        # Dummy beads: zero charge, GLY backbone type (SP1), no side chain.
        filled_beads_data:        list[dict]         = []
        filled_residue_names:     list[str]           = []
        filled_residue_bead_ranges: list[tuple[int, int]] = []
        filled_bb_bead_indices:   list[int]           = []
        filled_residue_seq_info:  list[tuple[str, int]] = []
        filled_is_dummy:          list[bool]          = []
        filled_residue_sg_nm:     list                = []
        n_dummy = 0

        for ri in range(len(residue_names)):
            if self.fill_gaps and ri > 0:
                cid_prev, seq_prev = residue_seq_info[ri - 1]
                cid_curr, seq_curr = residue_seq_info[ri]
                if cid_prev == cid_curr and seq_curr > seq_prev + 1:
                    n_missing = seq_curr - seq_prev - 1
                    pos_a = beads_data[residue_bead_ranges[ri - 1][0]]['pos_nm']
                    pos_b = beads_data[residue_bead_ranges[ri][0]]['pos_nm']
                    for k in range(1, n_missing + 1):
                        t = k / (n_missing + 1)
                        new_ri = len(filled_residue_names)
                        first_bead = len(filled_beads_data)
                        filled_beads_data.append({
                            'residue_idx': new_ri,
                            'bead_type':   _DUMMY_BB_TYPE,
                            'bead_label':  'BB',
                            'charge':      0.0,
                            'pos_nm':      pos_a + t * (pos_b - pos_a),
                        })
                        filled_residue_names.append('GLY')
                        filled_residue_seq_info.append((cid_prev, seq_prev + k))
                        filled_bb_bead_indices.append(first_bead)
                        filled_residue_bead_ranges.append((first_bead, first_bead + 1))
                        filled_is_dummy.append(True)
                        filled_residue_sg_nm.append(None)
                        n_dummy += 1

            new_ri    = len(filled_residue_names)
            lo, hi    = residue_bead_ranges[ri]
            first_bead = len(filled_beads_data)
            for b in beads_data[lo:hi]:
                b_copy = dict(b)
                b_copy['residue_idx'] = new_ri
                filled_beads_data.append(b_copy)
            filled_residue_names.append(residue_names[ri])
            filled_residue_seq_info.append(residue_seq_info[ri])
            filled_bb_bead_indices.append(first_bead + (bb_bead_indices[ri] - lo))
            filled_residue_bead_ranges.append((first_bead, len(filled_beads_data)))
            filled_is_dummy.append(False)
            filled_residue_sg_nm.append(residue_sg_nm[ri])

        if n_dummy:
            print(f"  Inserted {n_dummy} dummy GLY bead(s) to bridge backbone gaps")

        beads_data          = filled_beads_data
        residue_names       = filled_residue_names
        residue_bead_ranges = filled_residue_bead_ranges
        bb_bead_indices     = filled_bb_bead_indices
        residue_seq_info    = filled_residue_seq_info
        residue_sg_nm       = filled_residue_sg_nm

        N      = len(residue_names)
        B_prot = len(beads_data)

        # ── Step 2: protein-only parameter arrays and exclusion mask ──────────
        self._residue_names     = residue_names
        self._dummy_residue_mask = np.array(filled_is_dummy, dtype=bool)
        self._n_protein_beads   = B_prot
        self._bead_to_residue = np.array([b['residue_idx'] for b in beads_data], dtype=int)
        self._bb_bead_indices = np.array(bb_bead_indices, dtype=int)
        self._bead_type_idx   = np.array([_BEAD_TYPE_INDEX[b['bead_type']] for b in beads_data], dtype=np.int32)
        self._bead_sigmas     = np.array([_BEAD_TYPE_PARAMS[b['bead_type']][0] for b in beads_data])
        self._bead_epsilons   = np.array([_BEAD_TYPE_PARAMS[b['bead_type']][1] for b in beads_data])
        self._bead_charges    = np.array([b['charge'] for b in beads_data])

        # indicator[i, b] = 1 iff bead b belongs to residue i
        self._indicator = np.zeros((N, B_prot))
        for b_idx, b in enumerate(beads_data):
            self._indicator[b['residue_idx'], b_idx] = 1.0

        # ── Martini 3 bonded topology (protein only) ──────────────────────────
        ss_classes = self._get_dssp_ss(model_struct, self.pdb_path, residue_seq_info)
        topo = self._build_bonded_topology(
            residue_names, residue_bead_ranges, bb_bead_indices,
            residue_seq_info, ss_classes, beads_data,
            residue_sg_nm=residue_sg_nm if self.disulfides else None,
            is_dummy=filled_is_dummy,
            gap_before=None if self.fill_gaps else gap_before,
            elastic_network=self.elastic_network,
        )
        bond_list = topo['bonds']             # (i, j, r0_nm, k) harmonic
        constraint_list = topo['constraints']  # (i, j, r0_nm)
        n_helix = sum(c == 'H' for c in ss_classes)
        n_sheet = sum(c == 'E' for c in ss_classes)
        print(f"  Secondary structure: {n_helix} helix, {n_sheet} extended, "
              f"{N - n_helix - n_sheet} coil/turn/bend residues")
        print(f"  Elastic network: "
              f"{topo['n_elastic'] if self.elastic_network else 'off'} BB–BB bonds; "
              f"disulfides: "
              f"{len(topo['disulfides']) if self.disulfides else 'off'}")

        # Exclusions: 1-2 and 1-3 pairs over the bond + constraint graph, every
        # intra-residue pair for ring residues (martini3001 [exclusions]), and
        # the directly bonded pair of each sheet elastic bond.
        neighbors: dict[int, set[int]] = defaultdict(set)
        for i, j in topo['graph_edges']:
            neighbors[i].add(j)
            neighbors[j].add(i)

        exclude_set: set[tuple[int, int]] = set()
        for b in range(B_prot):
            for n1 in list(neighbors[b]):
                exclude_set.add((min(b, n1), max(b, n1)))
                for n2 in list(neighbors[n1]):
                    if n2 != b:
                        exclude_set.add((min(b, n2), max(b, n2)))
        exclude_set.update(topo['extra_exclusions'])

        excl_matrix = np.zeros((B_prot, B_prot), dtype=bool)
        for i, j in exclude_set:
            excl_matrix[i, j] = True
            excl_matrix[j, i] = True
        np.fill_diagonal(excl_matrix, True)
        self._bead_valid_mask    = np.triu(~excl_matrix, k=1)
        self._openmm_exclusions  = list(exclude_set)

        # ── Step 3: solvate ───────────────────────────────────────────────────
        protein_pos_nm = np.array([b['pos_nm'] for b in beads_data])  # (B_prot, 3)
        lo             = protein_pos_nm.min(axis=0) - _SOLVENT_BUFFER_NM
        box_lengths    = protein_pos_nm.max(axis=0) + _SOLVENT_BUFFER_NM - lo
        protein_pos_box = protein_pos_nm - lo          # translate to box frame [0, L)
        self._box_lengths = box_lengths

        print(f"  Solvation box: {box_lengths[0]:.2f} × {box_lengths[1]:.2f} × "
              f"{box_lengths[2]:.2f} nm  ({np.prod(box_lengths):.1f} nm³)")
        water_pos = self._build_solvent_box(protein_pos_box, box_lengths)

        # ── Step 4: add ions ──────────────────────────────────────────────────
        net_charge = float(self._bead_charges.sum())
        water_pos, na_pos, cl_pos = self._add_ions(water_pos, net_charge, box_lengths)

        n_water = len(water_pos)
        n_na    = len(na_pos)
        n_cl    = len(cl_pos)
        B_total = B_prot + n_water + n_na + n_cl

        # ── Step 5: OpenMM Topology ───────────────────────────────────────────
        topology = Topology()
        carbon   = Element.getBySymbol('C')
        openmm_atoms: list = []

        # Protein chain
        prot_chain = topology.addChain('P')
        for ri in range(N):
            res = topology.addResidue(residue_names[ri], prot_chain)
            lo_r, hi_r = residue_bead_ranges[ri]
            for b_idx in range(lo_r, hi_r):
                openmm_atoms.append(
                    topology.addAtom(beads_data[b_idx]['bead_label'], carbon, res))
        for i, j, *_ in bond_list + constraint_list:
            topology.addBond(openmm_atoms[i], openmm_atoms[j])

        # Solvent chain (one residue per W bead)
        if n_water > 0:
            sol_chain = topology.addChain('S')
            for _ in range(n_water):
                res = topology.addResidue('SOL', sol_chain)
                topology.addAtom('W', carbon, res)

        # Ion chain
        if n_na > 0 or n_cl > 0:
            ion_chain = topology.addChain('I')
            for _ in range(n_na):
                res = topology.addResidue('NA', ion_chain)
                topology.addAtom('NA', carbon, res)
            for _ in range(n_cl):
                res = topology.addResidue('CL', ion_chain)
                topology.addAtom('CL', carbon, res)

        bvx = Vec3(box_lengths[0], 0, 0) * nanometer
        bvy = Vec3(0, box_lengths[1], 0) * nanometer
        bvz = Vec3(0, 0, box_lengths[2]) * nanometer
        topology.setPeriodicBoxVectors((bvx, bvy, bvz))
        self.topology = topology

        # All positions in box frame
        pieces = [protein_pos_box, water_pos]
        if n_na > 0:
            pieces.append(na_pos)
        if n_cl > 0:
            pieces.append(cl_pos)
        all_pos_nm = np.vstack(pieces)
        self.positions = [Vec3(*p) * nanometer for p in all_pos_nm]

        # ── Step 6: OpenMM System ─────────────────────────────────────────────
        system = System()
        system.setDefaultPeriodicBoxVectors(bvx, bvy, bvz)

        # Martini 3 [atomtypes] masses (R 72, S 54, T 36 Da); virtual sites
        # are massless.
        for b in beads_data:
            mass = 0.0 if b['is_vsite'] else _TYPE_MASS_DA[b['bead_type']]
            system.addParticle(mass * dalton)
        for _ in range(n_water):
            system.addParticle(_WATER_MASS * dalton)
        for _ in range(n_na):
            system.addParticle(_ION_MASS_NA * dalton)
        for _ in range(n_cl):
            system.addParticle(_ION_MASS_CL * dalton)

        # Virtual sites (TRP SC3): centre of mass of the constructing beads.
        # localPosition is zero, so the x/y direction weights only need to be
        # well defined; they do not move the site.
        for vs, parents in topo['vsites']:
            masses = np.array([_TYPE_MASS_DA[beads_data[p]['bead_type']] for p in parents])
            origin_w = (masses / masses.sum()).tolist()
            x_w = [-1.0, 1.0] + [0.0] * (len(parents) - 2)
            y_w = [-1.0, 0.0, 1.0] + [0.0] * (len(parents) - 3)
            system.setVirtualSite(
                vs, LocalCoordinatesSite(parents, origin_w, x_w, y_w, Vec3(0, 0, 0)))
        self._vsite_mask = np.zeros(B_prot, dtype=bool)
        for vs, _ in topo['vsites']:
            self._vsite_mask[vs] = True

        # Harmonic bonds and constraints (protein beads only)
        bond_force = HarmonicBondForce()
        for i, j, r0, k_b in bond_list:
            bond_force.addBond(i, j, r0 * nanometer,
                               k_b * kilojoules_per_mole / nanometer**2)
        system.addForce(bond_force)
        for i, j, r0 in constraint_list:
            system.addConstraint(i, j, r0 * nanometer)

        # Angles. Restricted bending (GROMACS type 10) for coil/turn/bend/sheet
        # backbone angles and helical PRO; cosine-harmonic (GROMACS type 2) for
        # helical backbone angles and side-chain angles.
        reb_force = CustomAngleForce("0.5*k*(cos(theta)-cos0)^2/sin(theta)^2")
        cos_force = CustomAngleForce("0.5*k*(cos(theta)-cos0)^2")
        for f in (reb_force, cos_force):
            f.addPerAngleParameter('k')
            f.addPerAngleParameter('cos0')
        for i, j, k_idx, form, theta0_deg, k_a in topo['angles']:
            target = reb_force if form == 'reb' else cos_force
            target.addAngle(i, j, k_idx, [k_a, float(np.cos(np.radians(theta0_deg)))])
        system.addForce(reb_force)
        system.addForce(cos_force)

        # Proper backbone dihedrals in helices (GROMACS type 1).
        torsion_force = PeriodicTorsionForce()
        for a, b, c, d, phi0_deg, k_t, n in topo['dihedrals']:
            torsion_force.addTorsion(a, b, c, d, n, np.radians(phi0_deg), k_t)
        system.addForce(torsion_force)

        # Harmonic impropers that keep the TYR/TRP rings flat (GROMACS type 2).
        improper_force = CustomTorsionForce(
            "0.5*k*dxi^2; dxi = min(dt, 2*pi - dt); dt = abs(theta - xi0); pi = 3.141592653589793"
        )
        improper_force.addPerTorsionParameter('k')
        improper_force.addPerTorsionParameter('xi0')
        for a, b, c, d, xi0_deg, k_i in topo['impropers']:
            improper_force.addTorsion(a, b, c, d, [k_i, float(np.radians(xi0_deg))])
        system.addForce(improper_force)

        # LJ-12-6, CutoffPeriodic with explicit pairwise σ/ε from Martini 3 ITP,
        # potential-shifted to zero at the cutoff (GROMACS Potential-shift).
        # Each particle carries an integer type index; σ_ij, ε_ij and the shift
        # are looked up from Discrete2DFunction tables (no combining rule).
        # OpenMM stores Discrete2DFunction as f(x,y) = values[x + xsize*y].
        n_types = _PAIR_SIGMA.shape[0]
        sig_flat = _PAIR_SIGMA.T.flatten().tolist()   # column-major → f(x,y)=values[x+n*y]
        eps_flat = _PAIR_EPS.T.flatten().tolist()
        shift_flat = (_LJ_REP_SHIFT + _LJ_ATT_SHIFT).T.flatten().tolist()
        lj = CustomNonbondedForce(
            "4*eps_tab(itype1,itype2)*((sig_tab(itype1,itype2)/r)^12"
            " - (sig_tab(itype1,itype2)/r)^6) - shift_tab(itype1,itype2);"
        )
        lj.addTabulatedFunction('sig_tab', Discrete2DFunction(n_types, n_types, sig_flat))
        lj.addTabulatedFunction('eps_tab', Discrete2DFunction(n_types, n_types, eps_flat))
        lj.addTabulatedFunction('shift_tab', Discrete2DFunction(n_types, n_types, shift_flat))
        lj.addPerParticleParameter('itype')
        lj.setNonbondedMethod(CustomNonbondedForce.CutoffPeriodic)
        lj.setCutoffDistance(_SOLVENT_CUTOFF_NM * nanometer)

        # Coulomb with reaction-field correction, CutoffPeriodic
        # E = K * q1*q2 * (1/r + k_rf*r² − c_rf)   [kJ/mol, r in nm]
        es = CustomNonbondedForce(
            f"{_COULOMB_K:.8f}*charge1*charge2*(1/r + {_RF_K:.8f}*r^2 - {_RF_C:.8f});"
        )
        es.addPerParticleParameter('charge')
        es.setNonbondedMethod(CustomNonbondedForce.CutoffPeriodic)
        es.setCutoffDistance(_SOLVENT_CUTOFF_NM * nanometer)

        # Add all particles to force objects
        w_idx  = float(_BEAD_TYPE_INDEX['W'])
        ion_idx = float(_BEAD_TYPE_INDEX['TQ5'])   # Na⁺ and Cl⁻ are both TQ5
        for b_idx in range(B_prot):
            lj.addParticle([float(self._bead_type_idx[b_idx])])
            es.addParticle([self._bead_charges[b_idx]])
        for _ in range(n_water):
            lj.addParticle([w_idx])
            es.addParticle([0.0])
        for _ in range(n_na):
            lj.addParticle([ion_idx])
            es.addParticle([+1.0])
        for _ in range(n_cl):
            lj.addParticle([ion_idx])
            es.addParticle([-1.0])

        # Protein-only 1-2/1-3 exclusions
        for i, j in self._openmm_exclusions:
            lj.addExclusion(i, j)
            es.addExclusion(i, j)

        system.addForce(lj)
        system.addForce(es)

        # MonteCarloBarostat at 1 atm, update every 25 steps
        system.addForce(MonteCarloBarostat(1.0 * bar, self.temperature, 25))

        if self.position_restraints:
            restrained = self._restrained_bead_indices()
            system.addForce(self._build_position_restraint_force(
                restrained, protein_pos_box, self.restraint_k))
            print(f"  Position restraints: {len(restrained)} "
                  f"{'protein' if self.restrain_sidechains else 'BB'} beads, "
                  f"k = {self.restraint_k:g} kJ/(mol·nm²)")
        else:
            print("  Position restraints: off")

        self.system = system

        charged = int(np.count_nonzero(self._bead_charges))
        print(f"Martini CG system: {N} residues, {B_prot} protein beads "
              f"+ {n_water} W + {n_na} Na⁺ + {n_cl} Cl⁻ = {B_total} total; "
              f"{len(bond_list)} bonds, {len(constraint_list)} constraints, "
              f"{len(topo['angles'])} angles, "
              f"{len(topo['dihedrals']) + len(topo['impropers'])} dihedrals, "
              f"{len(topo['vsites'])} virtual sites, {charged} charged protein beads")

    # ── chain gaps ────────────────────────────────────────────────────────────

    @staticmethod
    def _find_chain_gaps(chain_ids: list[str], ca_nm: list) -> list[bool]:
        """Flag each residue not bonded to the previous one in its chain.

        Uses the CA–CA distance only. Residue numbers often jump where the
        chain is continuous, so they do not show whether residues are missing.
        """
        return [
            ri > 0 and chain_ids[ri] == chain_ids[ri - 1]
            and float(np.linalg.norm(ca_nm[ri] - ca_nm[ri - 1])) > _GAP_CA_CUTOFF_NM
            for ri in range(len(chain_ids))
        ]

    @staticmethod
    def _is_helical_turn(bb_nm: list) -> bool:
        """Whether four consecutive BB beads twist like a helix in the input.

        True if their dihedral is within 90° of the helix-dihedral minimum
        (φ0 + 180° = 60°), or if any position is missing. DSSP labels two
        helices that meet at a kink (usually a GLY) as one helix. The dihedral
        term is strong enough to force such a kink through a straight backbone
        angle, where the dihedral is undefined and the run ends in NaN.
        """
        if any(p is None for p in bb_nm):
            return True
        a, b, c, d = (np.asarray(p, dtype=float) for p in bb_nm)
        u, v, w = b - a, c - b, d - c
        n1, n2 = np.cross(u, v), np.cross(v, w)
        phi = np.arctan2(np.linalg.norm(v) * np.dot(u, n2), np.dot(n1, n2))
        phi_min = np.radians(_BB_HELIX_DIHEDRAL[0] + 180.0)
        return bool(np.cos(phi - phi_min) > 0.0)

    # ── position restraints ───────────────────────────────────────────────────

    def _restrained_bead_indices(self) -> np.ndarray:
        """Protein beads to restrain: BB beads, or all with restrain_sidechains.

        Skips dummy gap beads, whose positions are interpolated rather than
        observed, and virtual sites, which follow their constructing beads.
        """
        keep = ~self._dummy_residue_mask[self._bead_to_residue] & ~self._vsite_mask
        if not self.restrain_sidechains:
            is_bb = np.zeros(self._n_protein_beads, dtype=bool)
            is_bb[self._bb_bead_indices] = True
            keep &= is_bb
        return np.flatnonzero(keep)

    @staticmethod
    def _build_position_restraint_force(
        bead_indices: np.ndarray, positions_nm: np.ndarray, k: float
    ) -> CustomExternalForce:
        """Harmonic restraint of each bead to its position in positions_nm (nm).

        periodicdistance keeps the restraint valid when a stage starts from
        positions wrapped into the primary box.
        """
        force = CustomExternalForce(
            f"0.5*{_POSRES_PARAMETER}*periodicdistance(x, y, z, x0, y0, z0)^2")
        force.addGlobalParameter(_POSRES_PARAMETER, float(k))
        for name in ('x0', 'y0', 'z0'):
            force.addPerParticleParameter(name)
        for b in bead_indices:
            force.addParticle(int(b), [float(v) for v in positions_nm[b]])
        return force

    def _position_restraint_index(self) -> Optional[int]:
        """Index of the position-restraint force in self.system, or None."""
        if self.system is None:
            return None
        for i in range(self.system.getNumForces()):
            if isinstance(self.system.getForce(i), CustomExternalForce):
                return i
        return None

    def _remove_position_restraints(self) -> None:
        """Remove the restraint force, so later simulations run without it."""
        index = self._position_restraint_index()
        if index is not None:
            self.system.removeForce(index)

    def _run_equilibration_steps(
        self, stage: str, steps: int, report_interval: int, release: bool
    ) -> None:
        """Advance an equilibration stage, optionally releasing the restraints.

        With ``release``, the restraints are switched off for the last
        MARTINI_POSRES_RELEASE_PS of the stage (at most half of it), so the
        protein relaxes before production frames are collected.
        """
        free_steps = 0
        if release and self._position_restraint_index() is not None:
            release_steps = round(
                _POSRES_RELEASE_PS / self.timestep.value_in_unit(picosecond))
            free_steps = min(release_steps, steps // 2)
        held_steps = steps - free_steps
        self._step_with_energy_logging(stage, held_steps, report_interval)
        if free_steps:
            print(f"  Releasing position restraints for the last {free_steps} steps")
            self.simulation.context.setParameter(_POSRES_PARAMETER, 0.0)
            self._step_with_energy_logging(
                stage, free_steps, report_interval, steps_before=held_steps)

    # ── bonded topology ───────────────────────────────────────────────────────

    @staticmethod
    def _build_bonded_topology(
        residue_names: list[str],
        residue_bead_ranges: list[tuple[int, int]],
        bb_bead_indices: list[int],
        residue_seq_info: list[tuple[str, int]],
        ss_classes: list[str],
        beads_data: list[dict],
        residue_sg_nm: Optional[list] = None,
        is_dummy: Optional[list[bool]] = None,
        elastic_network: bool = False,
        gap_before: Optional[list[bool]] = None,
    ) -> dict:
        """Build the Martini 3 (martini3001) bonded terms for the protein.

        Side-chain terms come from each residue's entry in MARTINI_RESIDUES.
        Backbone terms depend on the Martini secondary-structure class of each
        residue (15-links_M3.ff):

          BB–BB          harmonic 0.350 nm / k 4000, or k 30,000 when either
                         residue is helical (0.310 nm both, 0.330 one).
                         martini3001 constrains the helical ones; see
                         MARTINI_BB_BB_HELIX_K for why they are bonds here
          BB–BB–BB       each residue proposes its class's (form, θ0, k); the
                         lowest k wins, then the lowest θ0; a helical PRO at
                         the middle overrides
          BB×4 dihedral  φ0 −120°, k 400, n 1 where all four are helical and
                         the input twists like a helix (_is_helical_turn)
          sheet elastic  BB(i)–BB(i+2), BB(i)–BB(i+3) bonds inside every run
                         of four consecutive extended residues

        Backbone terms only connect residues in the same chain, with no gap
        between them (``gap_before[ri]``: residues are missing just before
        ``ri``). The two ends of a gap get one bond at their input distance
        (k 700), unless the elastic network already links them. Sets
        ``is_vsite`` on every entry of ``beads_data``.

        Optional martinize2 extras:

          disulfides     if ``residue_sg_nm`` is given (CYS SG positions in nm,
                         None for other residues), a 0.24 nm SC1–SC1
                         constraint for every CYS pair with SG–SG within
                         0.216 nm; the pair is excluded from nonbonded forces
          elastic        if ``elastic_network``, BB–BB bonds (k 700, r0 = input
                         distance) for BB pairs within 0.9 nm that are more than
                         3 residues apart in the residue graph (sequence plus
                         disulfide links) and in the same connected molecule;
                         dummy gap beads (``is_dummy``) are skipped

        Returns a dict with lists ``bonds`` (i, j, r0, k), ``constraints``
        (i, j, r0), ``angles`` (i, j, k, form, θ0_deg, k), ``dihedrals``
        (a, b, c, d, φ0_deg, k, n), ``impropers`` (a, b, c, d, ξ0_deg, k),
        ``vsites`` (site, [parents]), ``graph_edges`` (bonded pairs used for
        1-2/1-3 exclusions), ``extra_exclusions`` (pairs excluded directly),
        ``disulfides`` (residue index pairs) and ``n_elastic`` (bond count).
        """
        bonds: list[tuple] = []
        constraints: list[tuple] = []
        angles: list[tuple] = []
        dihedrals: list[tuple] = []
        impropers: list[tuple] = []
        vsites: list[tuple] = []
        graph_edges: list[tuple[int, int]] = []
        extra_exclusions: set[tuple[int, int]] = set()

        for b in beads_data:
            b['is_vsite'] = False

        # Side-chain terms, per residue.
        for ri, resname in enumerate(residue_names):
            lo, hi = residue_bead_ranges[ri]
            labels = {beads_data[b]['bead_label']: b for b in range(lo, hi)}
            if len(labels) == 1:
                continue   # GLY or dummy gap bead: backbone only
            rt = _RESIDUES[resname]
            for a, b, r0, k in rt.get('bonds', []):
                i, j = labels[a], labels[b]
                if k is None:
                    constraints.append((i, j, r0))
                else:
                    bonds.append((i, j, r0, k))
                graph_edges.append((i, j))
            for a, b, c, theta0, k in rt.get('angles', []):
                angles.append((labels[a], labels[b], labels[c], 'cos', theta0, k))
            for a, b, c, d, xi0, k in rt.get('dihedrals', []):
                impropers.append((labels[a], labels[b], labels[c], labels[d], xi0, k))
            for site, parents in rt.get('vsites', {}).items():
                vsites.append((labels[site], [labels[p] for p in parents]))
                beads_data[labels[site]]['is_vsite'] = True
            if rt.get('exclude_all'):
                idx = sorted(labels.values())
                for x in range(len(idx)):
                    for y in range(x + 1, len(idx)):
                        extra_exclusions.add((idx[x], idx[y]))

        # Backbone terms, along runs of same-chain residues.
        n_res = len(residue_names)
        chain = [c for c, _ in residue_seq_info]
        bb = bb_bead_indices
        is_pro = [r == 'PRO' for r in residue_names]

        gap = gap_before or [False] * n_res

        def same_chain(start: int, length: int) -> bool:
            return (start + length <= n_res
                    and all(chain[start + k] == chain[start] for k in range(length))
                    and not any(gap[start + 1:start + length]))

        for ri in range(n_res - 1):
            if not same_chain(ri, 2):
                continue
            hi_a, hi_b = ss_classes[ri] == 'H', ss_classes[ri + 1] == 'H'
            if hi_a and hi_b:
                bonds.append((bb[ri], bb[ri + 1], _BB_BB_HELIX_R0, _BB_BB_HELIX_K))
            elif hi_a or hi_b:
                bonds.append((bb[ri], bb[ri + 1], _BB_BB_HELIX_MIX_R0, _BB_BB_HELIX_K))
            else:
                bonds.append((bb[ri], bb[ri + 1], _BB_BB_R0, _BB_BB_K))
            graph_edges.append((bb[ri], bb[ri + 1]))

        for ri in range(n_res - 2):
            if not same_chain(ri, 3):
                continue
            candidates = [
                _BBB_ANGLES[ss_classes[r]]['PRO' if is_pro[r] else 'default']
                for r in (ri, ri + 1, ri + 2)
            ]
            form, theta0, k = min(candidates, key=lambda c: (c[2], c[1]))
            if is_pro[ri + 1] and ss_classes[ri + 1] == 'H':
                form, theta0, k = _BBB_HELIX_PRO_MIDDLE
            angles.append((bb[ri], bb[ri + 1], bb[ri + 2], form, theta0, k))

        phi0, k_dih, n_dih = _BB_HELIX_DIHEDRAL
        sheet_pairs: dict[tuple[int, int], tuple[float, float]] = {}
        for ri in range(n_res - 3):
            if not same_chain(ri, 4):
                continue
            window = ss_classes[ri:ri + 4]
            if all(c == 'H' for c in window) and MartiniNonBondedForceModel._is_helical_turn(
                    [beads_data[bb[ri + k]].get('pos_nm') for k in range(4)]):
                dihedrals.append((bb[ri], bb[ri + 1], bb[ri + 2], bb[ri + 3],
                                  phi0, k_dih, n_dih))
            if all(c == 'E' for c in window):
                for a, b in ((ri, ri + 2), (ri + 1, ri + 3), (ri, ri + 3)):
                    sheet_pairs[(bb[a], bb[b])] = _BB_SHEET_ELASTIC[b - a]
        for (i, j), (r0, k) in sorted(sheet_pairs.items()):
            bonds.append((i, j, r0, k))
            extra_exclusions.add((min(i, j), max(i, j)))

        # Disulfide bridges: SG–SG within the cutoff, at most one per CYS
        # (closest partner first).
        disulfides: list[tuple[int, int]] = []
        if residue_sg_nm is not None:
            cys = [ri for ri, sg in enumerate(residue_sg_nm) if sg is not None]
            candidates = []
            for x in range(len(cys)):
                for y in range(x + 1, len(cys)):
                    d = float(np.linalg.norm(residue_sg_nm[cys[x]] - residue_sg_nm[cys[y]]))
                    if d <= _DISULFIDE_SG_CUTOFF_NM:
                        candidates.append((d, cys[x], cys[y]))
            used: set[int] = set()
            for _, ra, rb in sorted(candidates):
                if ra in used or rb in used:
                    continue
                used.update((ra, rb))
                disulfides.append((ra, rb))
                sc_a = residue_bead_ranges[ra][0] + 1   # CYS SC1 follows BB
                sc_b = residue_bead_ranges[rb][0] + 1
                constraints.append((sc_a, sc_b, _DISULFIDE_R0_NM))
                extra_exclusions.add((min(sc_a, sc_b), max(sc_a, sc_b)))

        # Elastic network over BB beads (martinize2 -elastic defaults).
        n_elastic = 0
        elastic_pairs: set[tuple[int, int]] = set()
        if elastic_network:
            # Residue graph: sequence neighbours in a chain plus disulfides.
            res_adj: list[set[int]] = [set() for _ in range(n_res)]
            for ri in range(n_res - 1):
                if same_chain(ri, 2):
                    res_adj[ri].add(ri + 1)
                    res_adj[ri + 1].add(ri)
            for ra, rb in disulfides:
                res_adj[ra].add(rb)
                res_adj[rb].add(ra)
            # Connected molecules, and residues within res_min_dist hops.
            molecule = [-1] * n_res
            for start in range(n_res):
                if molecule[start] >= 0:
                    continue
                molecule[start] = start
                stack = [start]
                while stack:
                    u = stack.pop()
                    across_gap = ([u - 1] if gap[u] else []) + (
                        [u + 1] if u + 1 < n_res and gap[u + 1] else [])
                    for v in [*res_adj[u], *across_gap]:
                        if molecule[v] < 0:
                            molecule[v] = start
                            stack.append(v)
            near: list[set[int]] = []
            for start in range(n_res):
                seen = {start}
                frontier = {start}
                for _ in range(_EN_RES_MIN_DIST):
                    frontier = {v for u in frontier for v in res_adj[u]} - seen
                    seen |= frontier
                near.append(seen)

            dummy = is_dummy or [False] * n_res
            real = [ri for ri in range(n_res) if not dummy[ri]]
            bb_pos = np.array([beads_data[bb[ri]]['pos_nm'] for ri in real])
            diff = bb_pos[:, np.newaxis, :] - bb_pos[np.newaxis, :, :]
            dist = np.sqrt((diff ** 2).sum(axis=2))
            for x in range(len(real)):
                for y in range(x + 1, len(real)):
                    ra, rb = real[x], real[y]
                    d = dist[x, y]
                    if not (_EN_LOWER_NM <= d <= _EN_UPPER_NM):
                        continue
                    if molecule[ra] != molecule[rb] or rb in near[ra]:
                        continue
                    bonds.append((bb[ra], bb[rb], round(float(d), 5), _EN_FORCE_K))
                    n_elastic += 1
                    elastic_pairs.add((ra, rb))
                    if _EN_EXCLUDE_PAIRS:
                        extra_exclusions.add((min(bb[ra], bb[rb]), max(bb[ra], bb[rb])))

        # Hold the ends of each gap at their input distance, so that parts of a
        # broken chain cannot drift apart. The pair keeps its nonbonded terms.
        for rb in range(1, n_res):
            if gap[rb] and (rb - 1, rb) not in elastic_pairs:
                d = float(np.linalg.norm(
                    beads_data[bb[rb]]['pos_nm'] - beads_data[bb[rb - 1]]['pos_nm']))
                bonds.append((bb[rb - 1], bb[rb], round(d, 5), _EN_FORCE_K))

        return {
            'bonds': bonds, 'constraints': constraints, 'angles': angles,
            'dihedrals': dihedrals, 'impropers': impropers, 'vsites': vsites,
            'graph_edges': graph_edges, 'extra_exclusions': extra_exclusions,
            'disulfides': disulfides, 'n_elastic': n_elastic,
        }

    # ── solvation helpers ─────────────────────────────────────────────────────

    def _build_solvent_box(
        self,
        protein_pos_box: np.ndarray,
        box_lengths: np.ndarray,
        min_clash_nm: float = 0.53,
    ) -> np.ndarray:
        """Place W beads on a cubic grid and return clash-free positions.

        Grid spacing targets the W–W LJ minimum distance (2^(1/6)·σ_W ≈
        0.527 nm) so that adjacent water beads start at zero force — placing
        them at σ (0.47 nm) puts them in the repulsive region and causes the
        minimiser to launch beads. Density is ~6.8 W/nm³, slightly below the
        Martini liquid target of ~8.4; NPT equilibration shrinks the box to
        reach the correct density. W beads within min_clash_nm of any protein
        bead are removed. Clash detection is chunked to cap peak memory.

        The grid MUST be commensurate with the periodic box: each axis is
        divided into a whole number of planes (n = round(L / spacing)) so the
        actual per-axis spacing is L/n. Using a raw np.arange(0, L, spacing)
        instead leaves a wrap-around gap of (L mod spacing) between the last
        plane and the box edge; when that remainder is near zero the top sheet
        of water beads sits ~0 nm from the bottom sheet's periodic image,
        giving LJ energies of ~10^24 kJ/mol that the minimiser cannot relieve
        (a whole sheet pinned together by periodicity) and blowing up dynamics.
        The chosen spacing stays within ~1% of 0.527 nm across realistic boxes.

        Args:
            protein_pos_box: Protein bead positions in box-frame nm coords.
            box_lengths: Box edge lengths (nm) in x, y, z.
            min_clash_nm: Minimum allowed protein–water bead distance (nm).
                Default 0.53 nm places water at or beyond the W–protein LJ
                minimum, preventing high-energy repulsive starting forces.

        Returns:
            water_pos: (W, 3) float64 array of W positions in box frame (nm).
        """
        sigma_w  = _BEAD_TYPE_PARAMS['W'][0]              # 0.47 nm
        spacing  = 2 ** (1.0 / 6.0) * sigma_w             # LJ minimum ≈ 0.527 nm
        # Commensurate grid: an integer number of planes per axis so the
        # wrap-around gap equals the in-plane spacing (never a near-zero
        # sliver). endpoint=False excludes the plane at x=L (its own periodic
        # image at x=0 is already placed).
        axes = [
            np.linspace(0.0, box_lengths[d],
                        max(1, int(round(box_lengths[d] / spacing))),
                        endpoint=False)
            for d in range(3)
        ]
        gx, gy, gz = np.meshgrid(*axes, indexing='ij')
        grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (G, 3)

        valid = np.ones(len(grid), dtype=bool)
        chunk = 1000
        for start in range(0, len(grid), chunk):
            slc  = grid[start:start + chunk]                              # (c, 3)
            diff = slc[:, np.newaxis, :] - protein_pos_box[np.newaxis, :, :]  # (c, B, 3)
            min_d = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)          # (c,)
            valid[start:start + chunk] = min_d >= min_clash_nm

        water_pos = grid[valid]
        print(f"  Placed {len(water_pos)} W beads "
              f"({len(grid) - len(water_pos)} removed for clashes with protein)")
        return water_pos

    def _add_ions(
        self,
        water_pos: np.ndarray,
        net_charge: float,
        box_lengths: np.ndarray,
        salt_conc_M: float = _SALT_CONC_M,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Replace water beads with Na⁺/Cl⁻ for neutralization and 0.15 M NaCl.

        Neutralization ions are placed first to bring the system to zero net
        charge, then NaCl pairs are added to reach the target concentration.
        Ion positions are chosen by randomly sampling water bead slots (seed=42
        for reproducibility). The net charge is rounded to the nearest integer
        when determining neutralization count.

        Args:
            water_pos: W bead positions in box frame (nm).
            net_charge: Protein net charge (e); rounded to nearest integer.
            box_lengths: Box edge lengths (nm), used to compute box volume.
            salt_conc_M: Target NaCl concentration in mol/L.

        Returns:
            (final_water, na_pos, cl_pos) — position arrays, dtype float64.
        """
        rng     = np.random.default_rng(42)
        n_water = len(water_pos)
        order   = rng.permutation(n_water)
        used    = 0

        na_indices: list[int] = []
        cl_indices: list[int] = []

        # Neutralization: positive protein → add Cl⁻; negative → add Na⁺
        net_int = round(net_charge)
        n_neutralize_na = max(0, -net_int)
        n_neutralize_cl = max(0,  net_int)
        for _ in range(n_neutralize_na):
            na_indices.append(int(order[used])); used += 1
        for _ in range(n_neutralize_cl):
            cl_indices.append(int(order[used])); used += 1

        # Additional NaCl for physiological salt concentration
        vol_l    = float(np.prod(box_lengths)) * 1e-24   # nm³ → litres
        n_pairs  = int(round(salt_conc_M * vol_l * 6.02214076e23))
        for _ in range(n_pairs):
            if used < n_water:
                na_indices.append(int(order[used])); used += 1
            if used < n_water:
                cl_indices.append(int(order[used])); used += 1

        ion_set    = set(na_indices + cl_indices)
        keep       = np.array([i for i in range(n_water) if i not in ion_set])
        final_water = water_pos[keep] if len(keep) else np.empty((0, 3))
        na_pos      = water_pos[na_indices] if na_indices else np.empty((0, 3))
        cl_pos      = water_pos[cl_indices] if cl_indices else np.empty((0, 3))

        system_charge = net_int + len(na_indices) - len(cl_indices)
        print(f"  Net protein charge = {net_int:+d}  →  "
              f"neutralization: {n_neutralize_na} Na⁺, {n_neutralize_cl} Cl⁻")
        print(f"  NaCl ({salt_conc_M} M, {n_pairs} pairs): "
              f"{len(na_indices)} Na⁺ total, {len(cl_indices)} Cl⁻ total  "
              f"[system net charge = {system_charge:+d}]")
        return final_water, na_pos, cl_pos

    # ── simulation helpers ────────────────────────────────────────────────────

    def _get_barostat(self) -> Optional[MonteCarloBarostat]:
        """Return the MonteCarloBarostat from self.system, or None."""
        if self.system is None:
            return None
        for i in range(self.system.getNumForces()):
            force = self.system.getForce(i)
            if isinstance(force, MonteCarloBarostat):
                return force
        return None

    def _get_platform(self) -> Platform:
        if self.use_gpu:
            try:
                return Platform.getPlatformByName('CUDA')
            except Exception:
                print("CUDA not available, falling back to CPU")
        return Platform.getPlatformByName('CPU')

    def _create_new_simulation(self) -> None:
        self.cleanup_all_resources(final_run=False)
        integrator = LangevinMiddleIntegrator(
            self.temperature,
            self.DEFAULT_FRICTION / picosecond,
            self.timestep,
        )
        platform = self._get_platform()
        props = {'CudaPrecision': 'mixed'} if platform.getName() == 'CUDA' else {}
        self.simulation = Simulation(
            self.topology, self.system, integrator, platform, props
        )
        self.simulation.context.setPositions(self.positions)
        bvs = self.topology.getPeriodicBoxVectors()
        if bvs is not None:
            self.simulation.context.setPeriodicBoxVectors(*bvs)
        # Place virtual sites (TRP SC3) from their constructing beads.
        self.simulation.context.computeVirtualSites()

    def _resolve_bead_clashes(self, min_sep_nm: float = 0.20) -> int:
        """Push apart protein bead pairs closer than min_sep_nm.

        Prevents the L-BFGS minimizer from encountering LJ singularities caused
        by sidechain beads falling back to CA (landing on top of the BB bead),
        by dummy GLY beads interpolated into a crowded region, or by unusual
        crystallographic geometry. Only protein beads are checked — solvent is
        on a regular grid and cannot produce coincident pairs. Virtual sites
        are skipped: OpenMM recomputes them from their constructing beads.

        Returns the number of pairs resolved.
        """
        B_prot = self._n_protein_beads
        if B_prot == 0:
            return 0

        full_state = self.simulation.context.getState(getPositions=True)
        full_pos = np.asarray(
            full_state.getPositions(asNumpy=True).value_in_unit(nanometer),
            dtype=np.float64,
        )
        del full_state

        pos = full_pos[:B_prot].copy()
        rng = np.random.default_rng(99)
        n_fixed = 0
        vsite = getattr(self, '_vsite_mask', np.zeros(B_prot, dtype=bool))

        for i in range(B_prot):
            if vsite[i]:
                continue
            diffs = pos[i + 1:] - pos[i]
            dists = np.linalg.norm(diffs, axis=1)
            for ci in np.where(dists < min_sep_nm)[0]:
                j = i + 1 + ci
                if vsite[j]:
                    continue
                dist = dists[ci]
                if dist > 1e-10:
                    direction = diffs[ci] / dist
                else:
                    direction = rng.uniform(-1, 1, 3)
                    direction /= np.linalg.norm(direction)
                pos[j] += (min_sep_nm - dist + 0.02) * direction
                n_fixed += 1

        if n_fixed:
            full_pos[:B_prot] = pos
            self.positions = [Vec3(*p) * nanometer for p in full_pos]
            self.simulation.context.setPositions(self.positions)
            self.simulation.context.computeVirtualSites()

        return n_fixed

    def minimize_energy(self, max_iterations: int = 2000) -> None:
        """Minimize energy with up to 3 attempts, jittering positions on NaN.

        OpenMM raises an exception (not a return value) when minimization
        produces NaN coordinates, so each attempt is wrapped in try/except.
        After any failure the simulation is recreated (the context is invalid
        after an OpenMM exception) and positions are jittered with increasing
        amplitude before retrying.
        """
        print("Performing energy minimization...")

        # Pre-minimization: resolve overlapping protein beads.
        n_fixed = self._resolve_bead_clashes()
        if n_fixed:
            print(f"  Resolved {n_fixed} close bead pair(s) before minimization")

        # Snapshot positions after clash resolution — this is the restart point.
        init_state = self.simulation.context.getState(getPositions=True)
        init_pos_nm = np.asarray(
            init_state.getPositions(asNumpy=True).value_in_unit(nanometer),
            dtype=np.float64,
        )
        del init_state

        # Record the pre-minimization potential energy as the 'initial' stage
        # single point (debug mode only).
        if self.debug:
            init_energy_state = self.simulation.context.getState(getEnergy=True)
            initial_energy_kj = init_energy_state.getPotentialEnergy().value_in_unit(
                kilojoules_per_mole
            )
            del init_energy_state
            self.energy_log['initial']['time_ps'].append(0.0)
            self.energy_log['initial']['energy_kj'].append(initial_energy_kj)

        rng = np.random.default_rng(42)
        final_energy_kj = None
        for attempt in range(3):
            failed = False
            try:
                self.simulation.minimizeEnergy(maxIterations=max_iterations)
                state = self.simulation.context.getState(
                    getPositions=True, getEnergy=True, enforcePeriodicBox=True
                )
                pos_nm = np.asarray(
                    state.getPositions(asNumpy=True).value_in_unit(nanometer),
                    dtype=np.float64,
                )
                energy_kj = state.getPotentialEnergy().value_in_unit(
                    kilojoules_per_mole
                )
                del state
                if np.any(np.isnan(pos_nm)):
                    failed = True
                else:
                    self.positions = [Vec3(*p) * nanometer for p in pos_nm]
                    final_energy_kj = energy_kj
            except Exception as exc:
                if 'NaN' not in str(exc) and 'nan' not in str(exc).lower():
                    raise
                failed = True

            if not failed:
                break

            if attempt < 2:
                jitter_amp = 0.05 * (attempt + 1)   # 0.05 nm → 0.10 nm
                print(f"  Minimization attempt {attempt + 1} produced NaN; "
                      f"jittering positions by ±{jitter_amp:.2f} nm and retrying...")
                jittered = init_pos_nm + rng.uniform(
                    -jitter_amp, jitter_amp, init_pos_nm.shape
                )
                self.positions = [Vec3(*p) * nanometer for p in jittered]
                self.cleanup_all_resources(final_run=False)
                self._create_new_simulation()
        else:
            raise RuntimeError(
                f"Energy minimization failed with NaN after 3 attempts: {self.pdb_path}"
            )

        # Sanity guard: a healthy CG system minimises to a strongly *negative*
        # potential energy (order −10 kJ/mol per particle). A large positive
        # value means the minimiser could not relieve the starting geometry —
        # e.g. an entire sheet of water beads overlapping their periodic images
        # (see _build_solvent_box). L-BFGS reports success on such configs (no
        # NaN), so without this check dynamics would silently explode and the
        # resulting proteogram would be garbage. Threshold is far above any
        # legitimate energy yet far below the ~10^15 kJ/mol pathology.
        n_particles = self.system.getNumParticles() if self.system else 1
        energy_threshold_kj = 1.0e4 * max(1, n_particles)   # ~10^4 kJ/mol/particle
        if final_energy_kj is not None and final_energy_kj > energy_threshold_kj:
            print(
                f"  WARNING: post-minimization potential energy is "
                f"{final_energy_kj:.3e} kJ/mol "
                f"({final_energy_kj / n_particles:.3e} kJ/mol/particle) — "
                f"far above the expected negative range. This indicates "
                f"unrelievable overlapping particles (commonly water beads "
                f"clashing across the periodic boundary); dynamics will explode."
            )
            raise RuntimeError(
                f"Energy minimization did not converge to a physical energy for "
                f"{self.pdb_path}: {final_energy_kj:.3e} kJ/mol "
                f"(> {energy_threshold_kj:.3e} kJ/mol threshold). See warning above."
            )

        # Record the converged post-minimization energy as the 'minimization'
        # stage single point (debug mode only).
        if self.debug and final_energy_kj is not None:
            self.energy_log['minimization']['time_ps'].append(0.0)
            self.energy_log['minimization']['energy_kj'].append(final_energy_kj)

        self.cleanup_all_resources(final_run=False)
        print("Energy minimization complete.")

    # ── NVT equilibration ─────────────────────────────────────────────────────

    def equilibrate_nvt(
        self,
        steps: int = DEFAULT_NVT_STEPS,
        report_interval: int = DEFAULT_REPORTING_INTERVAL,
    ) -> None:
        """NVT equilibration — thermalise at constant volume.

        Args:
            steps: Number of integration steps.
            report_interval: Steps between StateDataReporter outputs.
        """
        # Disable barostat so this is a true constant-volume phase.
        # The system is under-dense immediately after solvation; allowing
        # box rescaling before the temperature is established causes the
        # integrator to produce NaN when it encounters the resulting
        # large forces.
        barostat = self._get_barostat()
        if barostat is not None:
            barostat.setFrequency(0)
        print(f"Running NVT equilibration for {steps} steps...")
        self._create_new_simulation()
        self.simulation.context.setVelocitiesToTemperature(self.temperature)
        self.simulation.reporters.append(
            StateDataReporter(sys.stdout, report_interval,
                              step=True, potentialEnergy=True,
                              temperature=True, separator='\t')
        )
        self._step_with_energy_logging('nvt', steps, report_interval)
        state = self.simulation.context.getState(
            getPositions=True, enforcePeriodicBox=True
        )
        self.positions = state.getPositions()
        del state
        self.cleanup_all_resources(final_run=False)
        # Re-enable barostat for the NPT and production phases that follow.
        if barostat is not None:
            barostat.setFrequency(25)
        print("NVT equilibration complete.")

    def equilibrate_npt(
        self,
        steps: int = DEFAULT_NVT_STEPS,
        report_interval: int = DEFAULT_REPORTING_INTERVAL,
        release_restraints: bool = True,
    ) -> None:
        """NPT equilibration — allow box volume to relax under barostat control.

        The MonteCarloBarostat added during setup_system() is active throughout
        all phases; this step gives the box volume explicit time to converge
        before production data collection begins.

        Args:
            steps: Number of integration steps.
            report_interval: Steps between StateDataReporter outputs.
            release_restraints: Release the position restraints near the end
                of this stage.
        """
        print(f"Running NPT equilibration for {steps} steps...")
        self._create_new_simulation()
        self.simulation.context.setVelocitiesToTemperature(self.temperature)
        self.simulation.reporters.append(
            StateDataReporter(sys.stdout, report_interval,
                              step=True, potentialEnergy=True,
                              temperature=True, volume=True, separator='\t')
        )
        self._run_equilibration_steps(
            'npt', steps, report_interval, release_restraints)
        state = self.simulation.context.getState(
            getPositions=True, getParameterDerivatives=False,
            enforcePeriodicBox=True,
        )
        self.positions = state.getPositions()

        # Propagate the NPT-equilibrated box back to topology, system defaults,
        # and _box_lengths. Without this, _create_new_simulation for production
        # resets to the original (over-large) box, placing compressed positions
        # in a corner and creating extreme local density on the first MD step.
        new_bvs = self.simulation.context.getState(
            getPositions=False
        ).getPeriodicBoxVectors()
        self.topology.setPeriodicBoxVectors((new_bvs[0], new_bvs[1], new_bvs[2]))
        self.system.setDefaultPeriodicBoxVectors(*new_bvs)
        self._box_lengths = np.array([
            new_bvs[0][0].value_in_unit(nanometer),
            new_bvs[1][1].value_in_unit(nanometer),
            new_bvs[2][2].value_in_unit(nanometer),
        ])
        del state
        self.cleanup_all_resources(final_run=False)
        if release_restraints:
            self._remove_position_restraints()
        print("NPT equilibration complete.")

    def _step_with_energy_logging(
        self, stage: str, steps: int, log_interval: int, steps_before: int = 0
    ) -> None:
        """Advance the simulation, recording potential energy for debug plots.

        When debug mode is off this is a single ``simulation.step(steps)`` call,
        preserving the original one-shot behaviour and cost. When debug mode is
        on the run is chunked into ``log_interval``-sized blocks and the
        potential energy after each block is appended to ``self.energy_log[stage]``
        for later plotting by :meth:`plot_energy_history`.

        Args:
            stage: Key into ``self.energy_log`` to accumulate into.
            steps: Total integration steps to advance.
            log_interval: Steps between energy snapshots (debug mode only).
            steps_before: Steps already run in this stage, added to the logged
                times when a stage is split over several calls.
        """
        if not self.debug:
            self.simulation.step(steps)
            return

        timestep_ps = self.timestep.value_in_unit(picosecond)
        chunk = max(1, log_interval)
        done = 0
        while done < steps:
            this_chunk = min(chunk, steps - done)
            self.simulation.step(this_chunk)
            done += this_chunk
            state = self.simulation.context.getState(getEnergy=True)
            energy_kj = state.getPotentialEnergy().value_in_unit(kilojoules_per_mole)
            del state
            self.energy_log[stage]['time_ps'].append(
                (steps_before + done) * timestep_ps)
            self.energy_log[stage]['energy_kj'].append(energy_kj)

    # ── production MD ─────────────────────────────────────────────────────────

    def run_production(
        self,
        steps: int = DEFAULT_PRODUCTION_STEPS,
        energy_calc_interval: int = DEFAULT_ENERGY_INTERVAL,
        subtract_solvent: bool = False,  # no-op — no solvent in CG
    ) -> list:
        """Run production MD and accumulate frame-averaged residue-level energies.

        At each energy snapshot bead positions are extracted, pairwise bead
        energies are computed in numpy, aggregated from B×B to N×N via the
        indicator matrix, and accumulated for averaging.

        Args:
            steps: Total production steps.
            energy_calc_interval: Steps between energy-snapshot frames.
            subtract_solvent: No-op; present for API compatibility.

        Returns:
            [vdw_att, vdw_rep, es_att, es_rep, dist_avg] — each NxN ndarray,
            upper-triangle populated, matching NonBondedForceModel convention.
        """
        print(f"Running Martini production MD for {steps} steps...")
        # Production is always unrestrained, also when an equilibration stage
        # was skipped or run without releasing the restraints.
        self._remove_position_restraints()
        self._create_new_simulation()
        self.simulation.context.setVelocitiesToTemperature(self.temperature)

        report_interval = max(steps // 10, self.DEFAULT_REPORTING_INTERVAL)
        self.simulation.reporters.append(
            StateDataReporter(sys.stdout, report_interval,
                              step=True, potentialEnergy=True,
                              temperature=True, separator='\t')
        )

        N = len(self._residue_names)
        vdw_att_sum = np.zeros((N, N))
        vdw_rep_sum = np.zeros((N, N))
        es_att_sum  = np.zeros((N, N))
        es_rep_sum  = np.zeros((N, N))
        dist_sum    = np.zeros((N, N))
        frame_count = 0

        timestep_ps = self.timestep.value_in_unit(picosecond)

        for step_start in range(0, steps, energy_calc_interval):
            self.simulation.step(energy_calc_interval)
            state = self.simulation.context.getState(
                getPositions=True, getEnergy=True
            )
            pos_nm = np.asarray(
                state.getPositions(asNumpy=True).value_in_unit(nanometer),
                dtype=np.float64,
            )
            current_energy = state.getPotentialEnergy().value_in_unit(
                kilojoules_per_mole
            )
            del state

            if self.debug:
                time_ps = (step_start + energy_calc_interval) * timestep_ps
                self.energy_log['production']['time_ps'].append(time_ps)
                self.energy_log['production']['energy_kj'].append(current_energy)

            vdw_a, vdw_r, es_a, es_r, dist = self._calc_pairwise_martini_energies(pos_nm)
            vdw_att_sum += vdw_a
            vdw_rep_sum += vdw_r
            es_att_sum  += es_a
            es_rep_sum  += es_r
            dist_sum    += dist
            frame_count += 1

            if frame_count % 5 == 0:
                gc.collect()

        avg = 1.0 / frame_count
        # Wrap all bead positions back into the primary periodic box before
        # storing them — without enforcePeriodicBox, coordinates accumulate
        # unbounded drift across image boundaries and cannot be written to PDB.
        state = self.simulation.context.getState(
            getPositions=True, enforcePeriodicBox=True
        )
        self.positions = state.getPositions()
        del state
        print("Martini production MD complete.")

        results = [
            vdw_att_sum * avg, vdw_rep_sum * avg,
            es_att_sum  * avg, es_rep_sum  * avg,
            dist_sum    * avg,
        ]

        # Strip dummy-residue rows/columns so the returned N×N matrices match
        # the real sequence length expected by ProteogramV2.
        if np.any(self._dummy_residue_mask):
            real = ~self._dummy_residue_mask
            results = [m[np.ix_(real, real)] for m in results]

        return results

    # ── pairwise energy calculation ───────────────────────────────────────────

    def _calc_pairwise_martini_energies(
        self, positions_nm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute pairwise bead energies and aggregate to residue-level N×N.

        Computes all B×B bead-pair interactions using vectorised numpy, then
        collapses to N×N via the indicator matrix:
            E_residue[i, j] = sum of E_bead[b1, b2]
                               for all b1 in residue i, b2 in residue j.

        Only non-excluded upper-triangle pairs are populated (see
        _bead_valid_mask built in setup_system). The BB–BB distance matrix is
        computed separately using only backbone bead positions.

        Args:
            positions_nm: (B, 3) float64 array of all bead positions in nm.

        Returns:
            (vdw_att, vdw_rep, es_att, es_rep, dist_angstrom) — each NxN ndarray,
            upper triangle populated, lower triangle zero.
        """
        N = len(self._residue_names)

        # Slice to protein beads only — solvent beads drive dynamics but are
        # excluded from the residue-level energy maps.
        pos_prot = positions_nm[:self._n_protein_beads]  # (B_prot, 3)

        # ── B_prot×B_prot pairwise distances with minimum image convention ────
        diff = pos_prot[:, np.newaxis, :] - pos_prot[np.newaxis, :, :]
        if self._box_lengths is not None:
            diff -= np.round(diff / self._box_lengths) * self._box_lengths
        dist_nm = np.sqrt(np.einsum('ijk,ijk->ij', diff, diff))
        del diff

        # Apply the same 1.1 nm cutoff as the OpenMM CutoffPeriodic forces.
        # Without this, the RF term k_rf·r² grows unboundedly beyond the
        # cutoff, producing spuriously large energies for distant residue pairs
        # and inflating map intensities relative to atomistic.
        cutoff_mask = self._bead_valid_mask & (dist_nm < _SOLVENT_CUTOFF_NM)
        r_safe = np.where(cutoff_mask, dist_nm, 1.0)

        # ── LJ-12-6 (explicit Martini 3 pair table — matches simulation) ──────
        # Look up σ_ij/ε_ij from the same per-type-pair tables the simulation
        # LJ force uses (Discrete2DFunction in setup_system), rather than
        # recombining single-bead σ/ε via Lorentz-Berthelot. LB deviates by up
        # to 9 kJ/mol for key Martini 3 pairs, so recomputing the map with it
        # would score the trajectory under a different, less accurate potential
        # than the one that produced it. Martini 3 defines nonbonded strengths
        # as an explicit ε interaction matrix, not via combining rules, so the
        # pair table is the force field. _bead_type_idx is protein-bead length
        # (built alongside _bead_sigmas in setup_system), matching this usage.
        # Potential shift as in the simulation: the r⁻¹² and r⁻⁶ terms are each
        # offset to zero at the cutoff, so repulsive stays ≥ 0, attractive ≤ 0,
        # and their sum is the shifted LJ energy OpenMM integrates.
        ti      = self._bead_type_idx
        pair_ix = (ti[:, np.newaxis], ti[np.newaxis, :])
        sig_ij  = _PAIR_SIGMA[pair_ix]
        eps_ij  = _PAIR_EPS[pair_ix]
        sr6     = (sig_ij / r_safe) ** 6
        lj_rep_b = np.where(cutoff_mask,  4.0 * eps_ij * sr6 * sr6 - _LJ_REP_SHIFT[pair_ix], 0.0)
        lj_att_b = np.where(cutoff_mask, -4.0 * eps_ij * sr6       - _LJ_ATT_SHIFT[pair_ix], 0.0)
        del sr6, sig_ij, eps_ij, pair_ix

        # ── Coulomb with reaction-field correction ────────────────────────────
        # Matches the OpenMM CustomNonbondedForce expression exactly:
        #   E = K * q1*q2 * (1/r + k_rf*r² − c_rf)   for r < cutoff
        #   E = 0                                       for r >= cutoff
        q_ij    = self._bead_charges[:, np.newaxis] * self._bead_charges[np.newaxis, :]
        es_raw  = np.where(
            cutoff_mask,
            _COULOMB_K * q_ij * (1.0 / r_safe + _RF_K * r_safe ** 2 - _RF_C),
            0.0,
        )
        es_att_b = np.where(es_raw < 0, es_raw, 0.0)
        es_rep_b = np.where(es_raw > 0, es_raw, 0.0)
        del q_ij, es_raw, dist_nm, r_safe

        # ── Aggregate B×B → N×N via indicator matrix ─────────────────────────
        # Because beads are ordered by residue and lj_att_b is upper-triangle,
        # the aggregation naturally preserves upper-triangle structure: all
        # bead pairs b1 < b2 with residue[b1] < residue[b2] land in [i, j] i<j.
        ind = self._indicator
        vdw_att = ind @ lj_att_b @ ind.T
        vdw_rep = ind @ lj_rep_b @ ind.T
        es_att  = ind @ es_att_b @ ind.T
        es_rep  = ind @ es_rep_b @ ind.T
        del lj_att_b, lj_rep_b, es_att_b, es_rep_b

        # ── BB–BB distance matrix (N×N), upper triangle, k=3 exclusion ───────
        # Uses backbone bead positions only — matches the Cα-bead convention and
        # provides the distance map returned by the pipeline (no longer part of the image; the hydrophobicity maps use crystal Cα distances).
        bb_pos  = pos_prot[self._bb_bead_indices]
        bb_diff = bb_pos[:, np.newaxis, :] - bb_pos[np.newaxis, :, :]
        bb_dist = np.sqrt(np.einsum('ijk,ijk->ij', bb_diff, bb_diff))
        del bb_diff

        i_idx, j_idx = np.triu_indices(N, k=3)
        dist_mask = np.zeros((N, N), dtype=bool)
        dist_mask[i_idx, j_idx] = True
        dist_ang = np.where(dist_mask, bb_dist * 10.0, 0.0)

        return vdw_att, vdw_rep, es_att, es_rep, dist_ang

    # ── full pipeline (mirrors NonBondedForceModel.run_full_pipeline) ─────────

    def run_full_pipeline(
        self,
        npt_steps: int = DEFAULT_NVT_STEPS,
        nvt_steps: int = DEFAULT_NVT_STEPS,
        production_steps: int = DEFAULT_PRODUCTION_STEPS,
        energy_calc_interval: int = DEFAULT_ENERGY_INTERVAL,
        return_simulated_pdb: bool = False,
        subtract_solvent_energies: bool = False,       # no-op for CG
        debug: bool = False,
    ) -> list:
        """Run the complete Martini CG MD pipeline with explicit solvent.

        Mirrors NonBondedForceModel.run_full_pipeline() in signature and return
        format. The pipeline includes an NPT equilibration phase to allow the
        solvation box volume to relax before production data collection.

        Pipeline:
          1. setup_system     — build multi-bead topology, solvate, add ions
          2. minimize_energy  — relax initial bead geometry
          3. equilibrate_nvt  — thermal equilibration (NVT, barostat off)
          4. equilibrate_npt  — box volume equilibration (NPT)
          5. run_production   — accumulate frame-averaged residue-level energies

        With position_restraints, the backbone is held at the input structure
        from step 2 and released during the last 100 ps of step 4.

        Args:
            npt_steps: NPT equilibration steps (default 25 000 = 250 ps).
            nvt_steps: NVT equilibration steps (default 25 000 = 250 ps).
            production_steps: Production steps (default 100 000 = 2 ns at 20 fs/step).
            energy_calc_interval: Steps between energy-snapshot frames.
            return_simulated_pdb: If True, append a BB-bead PDB stream as the
                last element of the returned list.
            subtract_solvent_energies: Ignored; present for API compatibility.
            debug: Log per-frame energies to self.energy_log if True.

        Returns:
            [vdw_att, vdw_rep, es_att, es_rep, dist_avg]  (5 NxN ndarrays)
            or [..., pdb_stream] if return_simulated_pdb=True.
        """
        print("=" * 60)
        print("Starting Martini CG MD pipeline (explicit solvent)")
        print("=" * 60)
        self.debug = debug

        print("\n[Step 1/5] Setting up Martini CG system...")
        self.setup_system()

        print("\n[Step 2/5] Energy minimization...")
        self._create_new_simulation()
        self.minimize_energy()

        print("\n[Step 3/5] NVT equilibration...")
        self.equilibrate_nvt(steps=nvt_steps)

        print("\n[Step 4/5] NPT equilibration...")
        self.equilibrate_npt(steps=npt_steps)

        print("\n[Step 5/5] Production MD...")
        # Switch to the larger production timestep now that the system is
        # thermally and mechanically equilibrated.
        self.timestep = self.DEFAULT_PRODUCTION_TIMESTEP * femtoseconds
        results = self.run_production(
            steps=production_steps,
            energy_calc_interval=energy_calc_interval,
        )

        if return_simulated_pdb:
            results.append(self._get_bb_pdb_stream())

        print("\n" + "=" * 60, flush=True)
        print("Martini CG pipeline complete!", flush=True)
        print("=" * 60, flush=True)

        # Generate energy plots if debug mode is enabled.
        if self.debug:
            print("\nGenerating energy plots...")
            self.plot_energy_history()
            print("Energy plots saved to debug_plots directory")

        self.cleanup_all_resources(final_run=True)
        return results

    # ── energy plotting ───────────────────────────────────────────────────────

    def plot_energy_history(
        self,
        output_path: Optional[str] = None,
        show_plot: bool = False,
    ) -> None:
        """Plot potential energy vs. time for all Martini simulation stages.

        Mirrors the atomistic pipeline's debug plot: a combined cumulative-time
        panel on top and per-stage inset panels below. Only stages with recorded
        data (populated when the pipeline runs with ``debug=True``) are drawn.

        Args:
            output_path (str, optional): Path to save the figure. If None, saves
                to ``<output_dir>/debug_plots/<pdb_stem>_energy.png``.
            show_plot (bool): Whether to display the plot interactively.
                Defaults to False.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            import warnings
            warnings.warn(
                "matplotlib not installed. Cannot generate energy plot. "
                "Install with: pip install matplotlib"
            )
            return

        # Collect stages that have data, preserving the logical stage order.
        stages_with_data = [
            (key, data) for key, data in self.energy_log.items()
            if data['energy_kj']
        ]
        if not stages_with_data:
            print("No energy data to plot.")
            return

        stage_colors = {
            'initial':      '#2ecc71',  # Green
            'minimization': '#3498db',  # Blue
            'nvt':          '#e67e22',  # Orange
            'npt':          '#9b59b6',  # Purple
            'production':   '#e74c3c',  # Red
        }

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[1, 2])

        # Top panel: combined view with cumulative time across stages.
        ax_combined = axes[0]
        cumulative_time = 0.0
        stage_boundaries = []
        for stage_key, stage_data in stages_with_data:
            times = np.array(stage_data['time_ps'])
            energies = np.array(stage_data['energy_kj'])
            color = stage_colors.get(stage_key, '#7f8c8d')
            if len(times) == 0:
                continue
            adjusted_times = times + cumulative_time
            if len(times) == 1:
                ax_combined.scatter(adjusted_times, energies, color=color,
                                    s=100, zorder=5, label=stage_data['stage'])
            else:
                ax_combined.plot(adjusted_times, energies, color=color,
                                 linewidth=1.5, label=stage_data['stage'])
                cumulative_time = adjusted_times[-1]
                stage_boundaries.append((cumulative_time, stage_data['stage']))

        for boundary_time, _ in stage_boundaries[:-1]:
            ax_combined.axvline(x=boundary_time, color='gray', linestyle='--',
                                alpha=0.5, linewidth=0.8)

        ax_combined.set_xlabel('Time (ps)', fontsize=11)
        ax_combined.set_ylabel('Potential Energy (kJ/mol)', fontsize=11)
        ax_combined.set_title('Martini CG Energy Evolution Throughout Simulation',
                              fontsize=12, fontweight='bold')
        ax_combined.legend(loc='upper right', fontsize=9)
        ax_combined.grid(True, alpha=0.3)

        # Bottom panel: individual per-stage inset panels for multi-point stages.
        ax_individual = axes[1]
        multi_point_stages = [
            (k, d) for k, d in stages_with_data if len(d['energy_kj']) > 1
        ]
        if multi_point_stages:
            n_stages = len(multi_point_stages)
            for i, (stage_key, stage_data) in enumerate(multi_point_stages):
                times = np.array(stage_data['time_ps'])
                energies = np.array(stage_data['energy_kj'])
                color = stage_colors.get(stage_key, '#7f8c8d')

                width = 0.8 / n_stages
                left = 0.1 + i * (0.85 / n_stages)
                ax_inset = ax_individual.inset_axes([left, 0.15, width * 0.9, 0.75])
                ax_inset.plot(times, energies, color=color, linewidth=1.2)
                ax_inset.set_title(stage_data['stage'], fontsize=10, fontweight='bold')
                ax_inset.set_xlabel('Time (ps)', fontsize=8)
                ax_inset.set_ylabel('Energy (kJ/mol)', fontsize=8)
                ax_inset.tick_params(axis='both', labelsize=7)
                ax_inset.grid(True, alpha=0.3)

                energy_change = energies[-1] - energies[0]
                change_text = f'ΔE = {energy_change:+.1f} kJ/mol'
                ax_inset.annotate(change_text, xy=(0.5, 0.02), xycoords='axes fraction',
                                  ha='center', fontsize=8,
                                  color='green' if energy_change < 0 else 'red')

        ax_individual.set_visible(False)
        plt.tight_layout()

        if output_path is None:
            debug_plots_dir = self.output_dir / "debug_plots"
            debug_plots_dir.mkdir(parents=True, exist_ok=True)
            pdb_stem = Path(self.pdb_path).stem
            output_path = debug_plots_dir / f"{pdb_stem}_energy.png"

        plt.savefig(output_path, dpi=150, bbox_inches='tight')

        if show_plot:
            plt.show()
        else:
            plt.close()

    # ── PDB output ────────────────────────────────────────────────────────────

    def _get_bb_pdb_stream(self) -> io.StringIO:
        """Return current BB bead positions as an in-memory CA-only PDB stream."""
        topo  = Topology()
        chain = topo.addChain()
        carbon = Element.getBySymbol('C')
        for resname in self._residue_names:
            res = topo.addResidue(resname, chain)
            topo.addAtom('CA', carbon, res)

        # Extract raw Vec3 values (no units) then re-wrap as ONE Quantity.
        # A plain Python list of individual Quantity(Vec3, nm) objects would
        # cause PDBFile.writeFile to call np.array() on the list, producing an
        # object-dtype array, and the subsequent np.isnan() call raises TypeError.
        pos_values = self.positions.value_in_unit(nanometer)
        bb_vecs = [pos_values[int(idx)] for idx in self._bb_bead_indices]

        # Wrap backbone bead coordinates into the primary box using Python
        # float64 arithmetic. OpenMM's enforcePeriodicBox uses single-precision
        # internally, which loses all decimal precision when coordinates have
        # drifted by hundreds of millions of box widths, leaving coordinates
        # unchanged or incorrectly wrapped. Python's % operator is exact in
        # float64 even for values at 10^9 nm scale.
        if self._box_lengths is not None:
            Lx, Ly, Lz = float(self._box_lengths[0]), float(self._box_lengths[1]), float(self._box_lengths[2])
            bb_vecs = [Vec3(v.x % Lx, v.y % Ly, v.z % Lz) for v in bb_vecs]

        bb_positions = bb_vecs * nanometer  # single Quantity(list[Vec3], nm)

        stream = io.StringIO()
        PDBFile.writeFile(topo, bb_positions, stream)
        stream.seek(0)
        return stream
