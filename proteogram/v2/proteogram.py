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
min-max scaled per image. The two hydrophobicity channels are on a fixed scale
(see hydrophobicity_pair_maps), so the same residue pair has the same value in
every protein. Internally (similarity_maps.CHANNELS, --drop_channels) the two
blue channels keep their historical names, 'distance' (upper) and
'hydrophobicity' (lower)."""

import numpy as np
import warnings
import gc

from Bio.PDB.PDBParser import PDBParser, PDBConstructionWarning
from Bio.PDB.Polypeptide import PPBuilder

from ..common.constants import HYDROPHOBICITY_LIST, RESIDUE_LIST, MODIFIED_RESIDUES_TO_STANDARD
from .atomistic_nonbonded_forces import AtomisticNonBondedForceModel
from .martini_nonbonded_forces import MartiniNonBondedForceModel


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
                 sidechain_completeness_cutoff=0.5):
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
                'martini' — Martini 3-inspired multi-bead model.
                None      — full atomistic simulation (default).
            sidechain_completeness_cutoff (float, optional): Minimum fraction of
                non-GLY residues that must have a CB atom. Structures below this
                threshold (e.g. CA-only or backbone-only PDBs) are rejected by
                is_valid_chain. Defaults to 0.5.

        Raises:
            KeyError: If the specified chain_id is not found in the PDB file.
            ValueError: If cg_method is not one of 'martini' or None.
        """
        self.pdb_path = pdb_path
        self.output_dir = output_dir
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
                             cg_method: str | None = 'use_instance'):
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
            model = MartiniNonBondedForceModel(
                pdb_path=self.pdb_path,
                output_dir=self.output_dir,
                temperature=310.15,
                use_gpu=self.use_gpu,
            )
            pipeline_result = model.run_full_pipeline(
                nvt_steps=25000,          # 250 ps NVT equilibration
                npt_steps=25000,          # 250 ps NPT equilibration (box volume)
                production_steps=250000,  # 5 ns production
                energy_calc_interval=5000,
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

        # Normalize the energy maps to [0-255].
        # Attractive energy maps (vdw_att, es_att) have values ≤ 0; zero means no
        # interaction and would otherwise normalize to 255 (brightest), flooding the
        # image with spurious signal. Taking abs() first makes zero → 0 (dark = no
        # interaction) and large magnitude → bright, which is the correct convention.
        # Repulsive maps (vdw_rep, es_rep) are already ≥ 0 so zero naturally
        # normalizes to 0 — no transformation needed for those.
        # For CG (Martini) the hard 1.1 nm cutoff creates many exact zeros; clipping
        # at the 99th percentile of non-zero values before normalizing spreads the
        # dynamic range across the actual interaction region rather than letting a few
        # outlier pairs compress everything else toward black.
        # TODO: before the next generation run, also save the raw energy matrices
        # (vdw_e_att, vdw_e_rep, es_e_att, es_e_rep) as a compressed .npz next to
        # the PNG, so the energy scaling can be changed later by re-patching the
        # images (like scripts/v2/patch_hydro_channels.py) instead of rerunning MD.
        _pct = 99 if method == 'martini' else None
        norm_vdw_att_map, vdw_att_err = self.normalize_map(np.abs(vdw_e_att), percentile=_pct)
        norm_vdw_rep_map, vdw_rep_err = self.normalize_map(vdw_e_rep, percentile=_pct)
        norm_es_att_map, es_att_err = self.normalize_map(np.abs(es_e_att), percentile=_pct)
        norm_es_rep_map, es_rep_err = self.normalize_map(es_e_rep, percentile=_pct)
        
        # Clear the original energy maps to save memory. The MD distance map is
        # no longer part of the image.
        del disto_map, vdw_e_att, vdw_e_rep, es_e_att, es_e_rep
        del pipeline_result
        gc.collect()  # Force garbage collection after deleting large arrays
        
        # Check for normalization errors
        errors = {
            'vdw_attractive': vdw_att_err,
            'electronic_repulsive': vdw_rep_err,
            'electrostatic_attractive': es_att_err,
            'electrostatic_repulsive': es_rep_err
        }
        # Filter to only include actual errors
        errors = {k: v for k, v in errors.items() if v}
                
        # Create upper and lower triangle
        try:
            final_upper = np.dstack(
                [norm_vdw_att_map, norm_vdw_rep_map, hydro_diff_map])
            final_lower = np.rot90(np.dstack(
                [norm_es_att_map, norm_es_rep_map, hydro_mean_map]),
                2
            )
            final_data = final_upper + final_lower
            # Clear intermediate arrays
            del hydro_diff_map, hydro_mean_map, norm_vdw_att_map, norm_vdw_rep_map
            del norm_es_att_map, norm_es_rep_map, final_upper, final_lower
            gc.collect()  # Force garbage collection after large array operations
            if return_simulated_pdb:
                return final_data, None, simulated_pdb
            return final_data, None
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
        