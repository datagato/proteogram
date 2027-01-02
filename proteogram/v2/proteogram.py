"""Proteogram V2 module for protein structure analysis and visualization.

This module defines the ProteogramV2 class, which generates a Proteogram from a
PDB file: an N x N RGB image in which every residue pair (i, j), i < j, appears
twice, once in each triangle.

    upper triangle (pixel i, j):         R VdW attractive, G VdW repulsive,
                                         B hydrophobicity difference |h_i - h_j|
    lower triangle (rotated 180 deg):    R electrostatic attractive,
                                         G electrostatic repulsive,
                                         B hydrophobicity mean (h_i + h_j) / 2

The four energies come from a short MD simulation (NonBondedForceModel) and are
scaled to 0-255 by scale_energy_maps: by default per image (clipped at the 99th
percentile of non-zero values for Martini, then min-max), or on a fixed,
corpus-wide linear or asinh scale (energy_scaling; see scale_energy_map and
fit_energy_scaling). The two hydrophobicity channels are on a fixed scale
(see hydrophobicity_pair_maps), so the same residue pair has the same value in
every protein. Internally (similarity_maps.CHANNELS, --drop_channels) the two
blue channels keep their historical names, 'distance' (upper) and
'hydrophobicity' (lower)."""

import json
import os
import numpy as np
import warnings
import gc

from Bio.PDB.PDBParser import PDBParser, PDBConstructionWarning
from Bio.PDB.Polypeptide import PPBuilder

from ..common.constants import HYDROPHOBICITY_LIST, RESIDUE_LIST, MODIFIED_RESIDUES_TO_STANDARD
from .atomistic_nonbonded_forces import AtomisticNonBondedForceModel
from .martini_nonbonded_forces import MartiniNonBondedForceModel

# Martini production MD: 20 fs/step, one energy frame every 5000 steps (0.1 ns).
MARTINI_DEFAULT_PRODUCTION_NS = 2.0
MARTINI_ENERGY_INTERVAL_STEPS = MartiniNonBondedForceModel.DEFAULT_ENERGY_INTERVAL


def martini_production_steps(production_ns):
    """Convert a Martini production length in ns to integration steps.

    Steps are 20 fs and energy frames are taken every 0.1 ns, so the length
    must be a positive multiple of 0.1 ns (2 ns -> 100,000 steps, 20 frames).

    Raises:
        ValueError: if production_ns is not a positive multiple of 0.1.
    """
    fs = MartiniNonBondedForceModel.DEFAULT_PRODUCTION_TIMESTEP
    frame_ns = MARTINI_ENERGY_INTERVAL_STEPS * fs * 1e-6
    n_frames = round(production_ns / frame_ns)
    if n_frames < 1 or abs(n_frames * frame_ns - production_ns) > 1e-9:
        raise ValueError(f'production_ns must be a positive multiple of '
                         f'{frame_ns:g} ns, got {production_ns}')
    return n_frames * MARTINI_ENERGY_INTERVAL_STEPS


# Ignore PDB construction warnings
warnings.filterwarnings("ignore", category=PDBConstructionWarning)

# Hydrophobicity scale bounds (HYDROPHOBICITY_LIST, pH 7, Monera et al. 1995:
# D -55 ... F 100), used to put h on a fixed [0, 1] scale.
HYDRO_MIN = min(HYDROPHOBICITY_LIST.values())
HYDRO_MAX = max(HYDROPHOBICITY_LIST.values())
# Inside a contact both hydrophobicity channels are lifted to
# CONTACT_FLOOR + (1 - CONTACT_FLOOR) * value, so a contact is never 0 (pixel
# values 64-255) and identical or equally hydrophobic residues do not look like
# "no contact".
CONTACT_FLOOR = 0.25


def hydrophobicity_pair_maps(sequence, dist_matrix, cutoff=10.0, floor=CONTACT_FLOOR):
    """Hydrophobicity difference and mean maps for residue pairs in contact.

    h is HYDROPHOBICITY_LIST rescaled to [0, 1] on its fixed range. For pairs
    i < j whose Calpha-Calpha distance is below cutoff (Angstrom), the maps are
    |h_i - h_j| and (h_i + h_j) / 2, lifted to floor + (1 - floor) * value;
    every other entry (non-contacts, the diagonal and the lower triangle) is 0.
    A residue missing from the scale contributes the floor value.

    Args:
        sequence (str): one-letter sequence, one letter per row of dist_matrix.
        dist_matrix (numpy.ndarray): Calpha distances; only the upper triangle
            (i < j) is read, as filled by ProteogramV2.calc_dist_matrix.
        cutoff (float): contact cutoff in Angstrom.
        floor (float): minimum value of a contact, in [0, 1).

    Returns:
        tuple(numpy.ndarray, numpy.ndarray): (difference, mean) as uint8 arrays
            of shape (n, n), upper triangle only.
    """
    n = len(sequence)
    if dist_matrix.shape != (n, n):
        raise ValueError(f'dist_matrix shape {dist_matrix.shape} does not match sequence length {n}')
    contact = np.triu(dist_matrix < cutoff, k=1)
    h = np.array([HYDROPHOBICITY_LIST.get(a, np.nan) for a in sequence], dtype=np.float64)
    hn = (h - HYDRO_MIN) / (HYDRO_MAX - HYDRO_MIN)
    maps = []
    for v in (np.abs(hn[:, None] - hn[None, :]), (hn[:, None] + hn[None, :]) / 2):
        v = np.nan_to_num(v, nan=0.0)
        v = np.where(contact, floor + (1 - floor) * v, 0.0)
        maps.append(np.round(np.clip(v, 0, 1) * 255).astype(np.uint8))
    return maps[0], maps[1]


# ---------------------------------------------------------------------------
# Energy channel scaling
# ---------------------------------------------------------------------------
# Raw energy matrices, in the order (and with the keys) used for the .npz files
# and the energy_scaling constants. Attractive energies are <= 0; they are
# scaled as magnitudes, so that no interaction is 0 (dark) in every channel.
ENERGY_CHANNELS = ('vdw_att', 'vdw_rep', 'es_att', 'es_rep')
# 'p99'    per image: clip at the 99th percentile of non-zero values, then
#          min-max (the Martini default).
# 'minmax' per image: min-max without clipping (the atomistic default).
# 'fixed'  one scale for every image: magnitude / clip, clipped to [0, 1].
# 'asinh'  one scale for every image: asinh(m / scale) / asinh(clip / scale),
#          clipped to [0, 1]; about linear below `scale` and logarithmic above,
#          so the bulk of weak contacts is not crushed toward 0 by the tail.
ENERGY_SCHEMES = ('p99', 'minmax', 'fixed', 'asinh')
PER_IMAGE_SCHEMES = ('p99', 'minmax')
# Name of the constants file written next to a rescaled image folder; the
# trainer copies it into the checkpoint meta ('energy_scaling') so that
# query-time Proteograms are scaled the same way.
ENERGY_SCALING_FILE = 'energy_scaling.json'
# Error-dict keys reported by calculate_proteogram, per channel.
_ENERGY_ERROR_KEYS = {'vdw_att': 'vdw_attractive', 'vdw_rep': 'vdw_repulsive',
                      'es_att': 'electrostatic_attractive', 'es_rep': 'electrostatic_repulsive'}


def energy_magnitudes(raw):
    """Non-negative magnitudes of the raw energy maps, as float64.

    Attractive maps (<= 0) are negated via abs(); repulsive maps are >= 0 and are
    used as they are (negative round-off is clipped to 0). Values are first
    cast to float32, the precision the .npz files store, so a Proteogram made
    in the MD run and one rebuilt from its .npz are identical.
    """
    out = {}
    for k in ENERGY_CHANNELS:
        a = np.asarray(raw[k], dtype=np.float32).astype(np.float64)
        out[k] = np.abs(a) if k.endswith('_att') else np.clip(a, 0, None)
    return out


def scale_energy_map(mag, scheme='p99', clip=None, scale=None):
    """Scale one magnitude map (>= 0) to uint8 [0, 255].

    Args:
        mag (numpy.ndarray): energy magnitudes, 0 = no interaction.
        scheme (str): one of ENERGY_SCHEMES.
        clip (float | None): 'fixed'/'asinh': magnitude mapped to 255.
        scale (float | None): 'asinh': the linear-to-log transition.

    Returns:
        tuple(numpy.ndarray, str): uint8 map and an error message ('' if none).
    """
    if scheme == 'p99':
        return ProteogramV2.normalize_map(mag, percentile=99)
    if scheme == 'minmax':
        return ProteogramV2.normalize_map(mag, percentile=None)
    err = ''
    try:
        if scheme == 'fixed':
            if not clip or clip <= 0:
                raise ValueError(f"'fixed' needs clip > 0, got {clip}")
            v = mag / clip
        elif scheme == 'asinh':
            if not clip or clip <= 0 or not scale or scale <= 0:
                raise ValueError(f"'asinh' needs clip > 0 and scale > 0, got {clip}, {scale}")
            v = np.arcsinh(mag / scale) / np.arcsinh(clip / scale)
        else:
            raise ValueError(f'unknown energy scheme {scheme!r} (expected one of {ENERGY_SCHEMES})')
        out = np.round(np.clip(v, 0, 1) * 255).astype(np.uint8)
    except Exception as e:  # noqa: BLE001 - reported like normalize_map
        err = f'Problem scaling map: {e}'
        out = np.zeros(np.shape(mag), dtype=np.uint8)
    return out, err


def scale_energy_maps(raw, energy_scaling=None, cg_method='martini'):
    """Scale the four raw energy maps to uint8 channels.

    Args:
        raw (dict): ENERGY_CHANNELS -> raw energy matrix (attractive <= 0).
        energy_scaling (dict | None): {'scheme': ..., 'channels': {key: {'clip':
            ..., 'scale': ...}}}, as written by fit_energy_scaling. None keeps
            the per-image default: 'p99' for Martini, 'minmax' for atomistic.
        cg_method (str | None): used only to pick that default.

    Returns:
        tuple(dict, dict): ENERGY_CHANNELS -> uint8 map, and an error dict
            (calculate_proteogram's keys) holding only the channels that failed.
    """
    if energy_scaling is None:
        scheme, consts = ('p99' if cg_method == 'martini' else 'minmax'), {}
    else:
        scheme = energy_scaling['scheme']
        consts = energy_scaling.get('channels', {})
        if scheme not in PER_IMAGE_SCHEMES and set(consts) != set(ENERGY_CHANNELS):
            raise ValueError(f"energy_scaling for {scheme!r} needs constants for {ENERGY_CHANNELS}")
    mags = energy_magnitudes(raw)
    maps, errors = {}, {}
    for k in ENERGY_CHANNELS:
        c = consts.get(k, {})
        maps[k], err = scale_energy_map(mags[k], scheme, clip=c.get('clip'), scale=c.get('scale'))
        if err:
            errors[_ENERGY_ERROR_KEYS[k]] = err
    return maps, errors


def stack_proteogram(energy_maps, hydro_diff_map, hydro_mean_map):
    """Stack the uint8 maps into the N x N x 3 Proteogram (module docstring)."""
    upper = np.dstack([energy_maps['vdw_att'], energy_maps['vdw_rep'], hydro_diff_map])
    lower = np.rot90(np.dstack([energy_maps['es_att'], energy_maps['es_rep'], hydro_mean_map]), 2)
    return upper + lower


def save_raw_energies(path, raw, sequence, cg_method):
    """Write the raw energy matrices (float32) and their sequence to a .npz."""
    np.savez_compressed(
        path, sequence=np.array(sequence), cg_method=np.array(cg_method or 'atomistic'),
        **{k: np.asarray(raw[k], dtype=np.float32) for k in ENERGY_CHANNELS})


def load_raw_energies(path):
    """Read a .npz from save_raw_energies: (raw dict, sequence, cg_method)."""
    with np.load(path) as z:
        raw = {k: z[k] for k in ENERGY_CHANNELS}
        seq = str(z['sequence'])
        method = str(z['cg_method'])
    return raw, seq, (None if method == 'atomistic' else method)


def fit_energy_scaling(npz_files, scheme, clip_pct=99.9, scale_pct=50.0,
                       max_values_per_protein=20000, seed=0):
    """Fit corpus-wide constants for the 'fixed' or 'asinh' scheme.

    Pools the non-zero magnitudes of each channel over npz_files (pass the
    training proteins only, so validation and test don't shape the scale),
    with at most max_values_per_protein values drawn per protein so large
    proteins don't dominate. clip is the clip_pct percentile; scale ('asinh')
    is the scale_pct percentile.

    Returns:
        dict: {'scheme', 'channels': {key: {'clip', 'scale'}}, 'fit': {...}},
            JSON-serializable, ready for scale_energy_maps / ENERGY_SCALING_FILE.
    """
    if scheme not in ('fixed', 'asinh'):
        raise ValueError(f"only 'fixed' and 'asinh' are fitted, got {scheme!r}")
    rng = np.random.default_rng(seed)
    pooled = {k: [] for k in ENERGY_CHANNELS}
    n = 0
    for f in npz_files:
        raw, _, _ = load_raw_energies(f)
        for k, m in energy_magnitudes(raw).items():
            v = m[m > 0]
            if len(v) > max_values_per_protein:
                v = rng.choice(v, max_values_per_protein, replace=False)
            pooled[k].append(v)
        n += 1
    if n == 0:
        raise ValueError('no .npz files to fit on')
    channels = {}
    for k in ENERGY_CHANNELS:
        v = np.concatenate(pooled[k]) if pooled[k] else np.array([])
        if len(v) == 0:
            raise ValueError(f'channel {k} has no non-zero values in the fit set')
        c = {'clip': float(np.percentile(v, clip_pct))}
        if scheme == 'asinh':
            c['scale'] = float(np.percentile(v, scale_pct))
        c['n_values'] = int(len(v))
        channels[k] = c
    return {'scheme': scheme, 'channels': channels,
            'fit': {'n_proteins': n, 'clip_pct': clip_pct, 'scale_pct': scale_pct,
                    'max_values_per_protein': max_values_per_protein, 'seed': seed}}


def read_energy_scaling(image_dir):
    """The energy_scaling dict stored next to a Proteogram folder, or None."""
    path = os.path.join(image_dir, ENERGY_SCALING_FILE)
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


class ProteogramV2:
    """Proteogram V2 class for generating protein structure maps.

    This class computes the MD energy maps and the hydrophobicity maps of a
    chain and stacks them into a Proteogram (see the module docstring for the
    channel layout).

    Attributes:
        pdb_path (str): Path to the PDB file.
        structure: Parsed PDB structure.
        model: First model from the PDB structure.
        chain: Selected chain from the model.
        allowed_amino_acids (dict): Mapping of residue names to single-letter codes.
        sequence (str): Amino acid sequence of the chain.
        calpha_atom_distance_cutoff (float): Cα contact cutoff for the hydrophobicity maps in Angstroms.
        sequence_len_lower_cutoff (int): Minimum sequence length for valid chains.
        sequence_len_upper_cutoff (float): Maximum sequence length for valid chains.
    """

    def __init__(self,
                 pdb_path,
                 output_dir,
                 chain_id,
                 calpha_atom_distance_cutoff=10,
                 sequence_len_lower_cutoff=20,
                 sequence_len_upper_cutoff=1e9,
                 use_gpu=False,
                 cg_method=None,
                 sidechain_completeness_cutoff=0.5,
                 elastic_network=None,
                 production_ns=MARTINI_DEFAULT_PRODUCTION_NS,
                 position_restraints=None):
        """Initialize the ProteogramV2 instance.

        Args:
            pdb_path (str): Path to the PDB file.
            chain_id (str): Chain identifier to extract from the PDB file.
            calpha_atom_distance_cutoff (float, optional): Cα distance cutoff
                for hydrophobicity map in Angstroms. Defaults to 10.
            sequence_len_lower_cutoff (int, optional): Minimum sequence length
                for valid chains. Defaults to 20.
            sequence_len_upper_cutoff (float, optional): Maximum sequence length
                for valid chains. Defaults to 1e9.
            use_gpu (bool, optional): Whether to use GPU acceleration. Defaults to False.
            cg_method (str | None, optional): Coarse-grained MD method to use.
                'martini' — Martini 3 multi-bead model.
                None      — full atomistic simulation (default).
            sidechain_completeness_cutoff (float, optional): Minimum fraction of
                non-GLY residues that must have a CB atom. Structures below this
                threshold (e.g. CA-only or backbone-only PDBs) are rejected by
                is_valid_chain. Defaults to 0.5.
            elastic_network (bool | None, optional): Martini only. Whether to
                add the backbone elastic network. None uses
                MARTINI_USE_ELASTIC_NETWORK from constants.py (on by default).
            production_ns (float, optional): Martini only. Production MD length
                in ns, at 20 fs/step with an energy frame every 0.1 ns, so it
                must be a positive multiple of 0.1. Defaults to 2 ns (100,000
                steps); the energy maps plateau by about 2 ns.
            position_restraints (bool | None, optional): Martini only. Whether
                to restrain the backbone to the input structure during
                minimization and equilibration (never production). None uses
                MARTINI_USE_POSITION_RESTRAINTS from constants.py (on by
                default).

        Raises:
            KeyError: If the specified chain_id is not found in the PDB file.
            ValueError: If cg_method is not one of 'martini' or None.
        """
        self.pdb_path = pdb_path
        self.output_dir = output_dir
        self.elastic_network = elastic_network
        self.position_restraints = position_restraints
        self.martini_production_steps = martini_production_steps(production_ns)
        parser = PDBParser()
        self.structure = parser.get_structure("protein_id", self.pdb_path)
        self.model = self.structure[0]
        try:
            # Get the first chain from PDB file from the PDBParser structure model
            self.chain = self.model.get_chains().__next__()
        except StopIteration as e:
            raise StopIteration(f"No chains found in PDB file {pdb_path}") from e
        self.allowed_amino_acids = {b: a for a, b in RESIDUE_LIST}
        # Extend with modified residues. MODIFIED_RESIDUES_TO_STANDARD maps
        # 3-letter modified codes → 3-letter standard codes ('M3L' → 'LYS').
        # allowed_amino_acids needs 3-letter → 1-letter ('M3L' → 'K'), so we
        # compose through the already-built dict to get the right value.
        self.allowed_amino_acids.update({
            mod: self.allowed_amino_acids[std]
            for mod, std in MODIFIED_RESIDUES_TO_STANDARD.items()
            if std in self.allowed_amino_acids
        })
        self.sequence = ''.join(
            [self.allowed_amino_acids[res.resname]
             for res in self.chain
             if res.resname in self.allowed_amino_acids and "CA" in res])
        self.calpha_atom_distance_cutoff = calpha_atom_distance_cutoff
        self.sequence_len_lower_cutoff = sequence_len_lower_cutoff
        self.sequence_len_upper_cutoff = sequence_len_upper_cutoff
        _valid = {'martini', None}
        if cg_method not in _valid:
            raise ValueError(f"cg_method must be one of {_valid}, got {cg_method!r}")
        self.use_gpu = use_gpu
        self.cg_method = cg_method
        self.sidechain_completeness_cutoff = sidechain_completeness_cutoff
    
    def is_valid_chain(self):
        """Check if the chain meets sequence length and sidechain completeness criteria.

        Returns:
            bool: True if the chain length is within the specified cutoffs and
                at least sidechain_completeness_cutoff fraction of non-GLY
                residues have a CB atom, False otherwise.
        """
        seq_len = len(self.sequence)
        if not (self.sequence_len_lower_cutoff <= seq_len <= self.sequence_len_upper_cutoff):
            return False
        if self.sidechain_completeness_cutoff > 0:
            non_gly = [res for res in self.chain
                       if res.resname in self.allowed_amino_acids
                       and self.allowed_amino_acids[res.resname] != 'G']
            if non_gly:
                cb_present = sum(1 for res in non_gly if 'CB' in res)
                if cb_present / len(non_gly) < self.sidechain_completeness_cutoff:
                    return False
        return True
    
    def calculate_proteogram(self,
                             return_simulated_pdb: bool = False,
                             debug: bool = False,
                             subtract_solvent_energies: bool = True,
                             memory_efficient: bool = False,
                             cg_method: str | None = 'use_instance',
                             energy_scaling: dict | None = None,
                             keep_raw_energies: bool = False):
        """Calculate the proteogram maps.

        Computes the Van der Waals and electrostatic maps (MD) and the
        hydrophobicity difference and mean maps (crystal structure) and stacks
        them as described in the module docstring.

        Args:
            return_simulated_pdb (bool): If True, also return the final
                production structure from the MD simulation as a PDB stream.
                Defaults to False.
            debug (bool): If True, print debug information during calculations.
                Defaults to False.
            subtract_solvent_energies (bool): If True, subtract solvent-only
                energies from the protein+solvent energies to isolate the protein
                contributions. Ignored for CG methods (no solvent). Defaults to True.
            memory_efficient (bool): Lower memory footprint at cost of speed.
                Ignored for CG methods. Defaults to False.
            cg_method (str | None): Override the instance-level cg_method for
                this call. 'martini' or None (atomistic). The sentinel
                'use_instance' (default) falls back to self.cg_method.
            energy_scaling (dict | None): fixed energy scale for the four
                energy channels (see scale_energy_maps; e.g. a model's
                checkpoint meta['energy_scaling']). None (default) keeps the
                per-image scaling the reported models were trained on.
            keep_raw_energies (bool): If True, keep the raw energy matrices
                (float32) in self.raw_energies, for save_raw_energies. Default:
                False (self.raw_energies is set to None).

        Returns:
            tuple: A tuple containing:
                - numpy.ndarray | None: The stacked proteogram array if
                    successful, None otherwise.
                - dict | None: Error dictionary if any errors occurred,
                    None otherwise.
                - io.StringIO | None: Production PDB structure stream
                    (only if return_simulated_pdb=True).
        """
        method = self.cg_method if cg_method == 'use_instance' else cg_method

        if method == 'martini':
            martini_kwargs = {}
            if self.elastic_network is not None:
                martini_kwargs['elastic_network'] = self.elastic_network
            if self.position_restraints is not None:
                martini_kwargs['position_restraints'] = self.position_restraints
            model = MartiniNonBondedForceModel(
                pdb_path=self.pdb_path,
                output_dir=self.output_dir,
                temperature=310.15,
                use_gpu=self.use_gpu,
                **martini_kwargs,
            )
            pipeline_result = model.run_full_pipeline(
                nvt_steps=25000,          # 250 ps NVT equilibration
                npt_steps=25000,          # 250 ps NPT equilibration (box volume)
                production_steps=self.martini_production_steps,
                energy_calc_interval=MARTINI_ENERGY_INTERVAL_STEPS,  # 0.1 ns
                return_simulated_pdb=return_simulated_pdb,
                debug=debug,
            )
        else:
            model = AtomisticNonBondedForceModel(
                pdb_path=self.pdb_path,
                output_dir=self.output_dir,
                temperature=310.15,
                timestep=2.0,
                use_gpu=self.use_gpu,
                memory_efficient=memory_efficient,
            )
            energy_calc_interval = 10000
            if memory_efficient:
                energy_calc_interval = 50000
            pipeline_result = model.run_full_pipeline(
                nvt_steps=50000,
                npt_steps=50000,
                production_steps=500000,
                energy_calc_interval=energy_calc_interval,
                return_simulated_pdb=return_simulated_pdb,
                debug=debug,
                subtract_solvent_energies=subtract_solvent_energies,
            )

        # Explicit clean-up of OpenMM resources after pipeline completion
        model.cleanup_all_resources(final_run=True)
        model._clear_cuda_cache()
        del model
        
        # Unpack results based on whether simulated PDB was requested
        if return_simulated_pdb:
            vdw_e_att, vdw_e_rep, es_e_att, es_e_rep, \
                disto_map, simulated_pdb = pipeline_result
        else:
            vdw_e_att, vdw_e_rep, es_e_att, es_e_rep, disto_map = pipeline_result
            simulated_pdb = None

        # Hydrophobicity maps: always use crystal-structure Cα distances so the
        # pattern is consistent across atomistic and CG runs. The MD-derived
        # disto_map uses BB bead centroids in CG (shifted ~0.5–1 Å from Cα),
        # which changes which pairs fall within the distance cutoff. They are
        # on a fixed scale already (uint8), so they are not min-max scaled.
        hydro_diff_map, hydro_mean_map = self.calc_hydrophobicity_maps()

        # Scale the energy maps to [0-255] (scale_energy_maps). Attractive maps
        # (vdw_att, es_att) are <= 0 and are scaled as magnitudes, so that no
        # interaction is 0 (dark) rather than the brightest value. With no
        # energy_scaling, each image is scaled on its own: for CG (Martini),
        # where the hard 1.1 nm cutoff creates many exact zeros, clipped at the
        # 99th percentile of non-zero values and then min-max scaled. A fixed
        # energy_scaling puts every image on one corpus-wide scale instead.
        raw = {'vdw_att': vdw_e_att, 'vdw_rep': vdw_e_rep,
               'es_att': es_e_att, 'es_rep': es_e_rep}
        self.raw_energies = ({k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}
                             if keep_raw_energies else None)
        try:
            energy_maps, errors = scale_energy_maps(raw, energy_scaling, cg_method=method)
        except Exception as e:  # e.g. malformed energy_scaling
            if return_simulated_pdb:
                return None, {'Error scaling energies': str(e)}, simulated_pdb
            return None, {'Error scaling energies': str(e)}

        # Clear the original energy maps to save memory. The MD distance map is
        # no longer part of the image.
        del raw, disto_map, vdw_e_att, vdw_e_rep, es_e_att, es_e_rep
        del pipeline_result
        gc.collect()  # Force garbage collection after deleting large arrays

        # Create upper and lower triangle
        try:
            final_data = stack_proteogram(energy_maps, hydro_diff_map, hydro_mean_map)
            # Clear intermediate arrays
            del hydro_diff_map, hydro_mean_map, energy_maps
            gc.collect()  # Force garbage collection after large array operations
            # A channel that failed to scale is all zeros; report it.
            if return_simulated_pdb:
                return final_data, (errors or None), simulated_pdb
            return final_data, (errors or None)
        except Exception as e:
            gc.collect()  # Force garbage collection even on error
            if return_simulated_pdb:
                return None, {'Error stacking maps': str(e)}, simulated_pdb
            return None, {'Error stacking maps': str(e)}

    @staticmethod
    def normalize_map(arr, percentile=None):
        """Normalize any numpy array to [0-255] using Min-Max linear scaling.

        Args:
            arr (numpy.ndarray): Input array to normalize.
            percentile (float | None): If set, clip the array at this percentile
                of non-zero values before normalizing. Useful for CG maps where
                the hard interaction cutoff produces many exact zeros that would
                otherwise compress the dynamic range. Defaults to None (no clip).

        Returns:
            tuple: A tuple containing:
                - numpy.ndarray: Normalized array with values in range [0, 255].
                - str: Error message if normalization failed, empty string otherwise.
        """
        err = ''
        try:
            arr = arr.astype(np.float64)
            if percentile is not None:
                nonzero = arr[arr > 0]
                if len(nonzero) > 0:
                    clip_val = np.percentile(nonzero, percentile)
                    arr = np.clip(arr, 0, clip_val)
            lo, hi = arr.min(), arr.max()
            if lo == hi:
                arr = np.zeros_like(arr, dtype=np.uint8)
            else:
                arr = ((arr - lo) * (255.0 / (hi - lo))).clip(0, 255).astype(np.uint8)
        except Exception as e:
            err = f'Problem normalizing map: {e}'
            arr = np.zeros_like(arr, dtype=np.uint8)
        return arr, err
        
    def calc_dist_matrix(self):
        """Calculate the C-alpha distance matrix for the chain.

        Computes pairwise distances between the C-alpha atoms of the residues
        in self.sequence (allowed residue names with a CA), so row i matches
        sequence[i]. Residues outside the allowed list (e.g. UNK, ABA) are
        skipped, as in the sequence and the MD maps. Only the upper triangle of
        the matrix is populated; the lower triangle contains zeros.

        Returns:
            numpy.ndarray: A matrix of shape (len(sequence), len(sequence))
                containing C-alpha distances in Angstroms.
        """
        ca_atoms = [res["CA"] for res in self.chain
                    if res.resname in self.allowed_amino_acids and "CA" in res]
        n_residues = len(ca_atoms)
        distogram = np.zeros((n_residues, n_residues), dtype=np.float64)
        for i in range(n_residues):
            for j in range(i + 1, n_residues):
                distogram[i, j] = ca_atoms[i] - ca_atoms[j]
        return distogram

    def calc_hydrophobicity_maps(self, floor=CONTACT_FLOOR):
        """Hydrophobicity difference and mean maps for this chain.

        Uses the crystal-structure Cα distances (calc_dist_matrix) and
        self.calpha_atom_distance_cutoff; see hydrophobicity_pair_maps.

        Returns:
            tuple(numpy.ndarray, numpy.ndarray): (difference, mean), uint8,
                shape (len(sequence), len(sequence)), upper triangle only.
        """
        return hydrophobicity_pair_maps(self.sequence, self.calc_dist_matrix(),
                                        cutoff=self.calpha_atom_distance_cutoff, floor=floor)

    def set_sequence(self):
        """Set the protein sequence from the PDB structure.

        Uses Biopython's PPBuilder to extract the amino acid sequence
        from the structure and stores it in self.sequence.
        """
        ppb = PPBuilder()
        seq = ''
        for pp in ppb.build_peptides(self.structure):
            seq += pp.get_sequence()
        self.sequence = seq
        