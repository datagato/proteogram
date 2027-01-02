import math
import numpy as np

RESIDUE_LIST = [
    ("A", "ALA"),
    ("R", "ARG"),
    ("N", "ASN"),
    ("D", "ASP"),
    ("C", "CYS"),
    ("Q", "GLN"),
    ("E", "GLU"),
    ("G", "GLY"),
    ("H", "HIS"),
    ("I", "ILE"),
    ("L", "LEU"),
    ("K", "LYS"),
    ("M", "MET"),
    ("F", "PHE"),
    ("P", "PRO"),
    ("S", "SER"),
    ("T", "THR"),
    ("W", "TRP"),
    ("Y", "TYR"),
    ("V", "VAL"),
]

MODIFIED_RESIDUES_TO_STANDARD = {
            # Methionine variants
            'MSE': 'MET',  # Selenomethionine
            'FME': 'MET',  # N-formylmethionine
            'CXM': 'MET',  # N-carboxymethionine
            # Lysine variants
            'M3L': 'LYS',  # N6,N6,N6-trimethyllysine
            'MLY': 'LYS',  # N6-methyllysine
            'MLZ': 'LYS',  # N6-methyllysine (alt code)
            'KCX': 'LYS',  # Lysine NZ-carboxylic acid
            'ALY': 'LYS',  # N6-acetyllysine
            'LLP': 'LYS',  # Lysine-pyridoxal-5-phosphate
            # Cysteine variants
            'CSO': 'CYS',  # S-hydroxycysteine
            'CME': 'CYS',  # S,S-(2-hydroxyethyl)thiocysteine
            'OCS': 'CYS',  # Cysteinesulfonic acid
            'SEC': 'CYS',  # Selenocysteine
            'SMC': 'CYS',  # S-methylcysteine
            'CSD': 'CYS',  # 3-sulfoalanine (treated as Cys)
            # Serine/Threonine variants
            'SEP': 'SER',  # Phosphoserine
            'TPO': 'THR',  # Phosphothreonine
            # Tyrosine variants
            'PTR': 'TYR',  # Phosphotyrosine
            'TYS': 'TYR',  # Sulfotyrosine
            # Proline variants
            'HYP': 'PRO',  # 4-hydroxyproline
            # Aspartate variants
            'BHD': 'ASP',  # (3S)-3-hydroxy-L-aspartic acid (beta-hydroxyaspartic acid)
            # Glutamate/Glutamine variants
            'CGU': 'GLU',  # Gamma-carboxyglutamate
            'PCA': 'GLN',  # Pyroglutamate (from Gln)
            # Histidine variants
            'NEP': 'HIS',  # N1-phosphohistidine
            'HIC': 'HIS',  # 4-methyl-histidine
        }

# Solvent residue names to exclude when parsing PDB files. This is not an exhaustive list, but covers common cases.
SOLVENT_RESIDUES = {'HOH', 'WAT', 'TIP3', 'SOL', 'NA', 'CL', 'K', 'MG', 'ZN'}

UNKNOWN_RESIDUE = ("X", "UNK")

BACKBONE_ATOMS = ["N", "CA", "C"]

BACKBONE_POSITIONS = {
    "ALA": [
        ("N", [-0.525, 1.363, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.526, -0.000, -0.000]),
    ],
    "ARG": [
        ("N", [-0.524, 1.362, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.525, -0.000, -0.000]),
    ],
    "ASN": [
        ("N", [-0.536, 1.357, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.526, -0.000, -0.000]),
    ],
    "ASP": [
        ("N", [-0.525, 1.362, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.527, 0.000, -0.000]),
    ],
    "CYS": [
        ("N", [-0.522, 1.362, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.524, 0.000, 0.000]),
    ],
    "GLN": [
        ("N", [-0.526, 1.361, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.526, 0.000, 0.000]),
    ],
    "GLU": [
        ("N", [-0.528, 1.361, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.526, -0.000, -0.000]),
    ],
    "GLY": [
        ("N", [-0.572, 1.337, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.517, -0.000, -0.000]),
    ],
    "HIS": [
        ("N", [-0.527, 1.360, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.525, 0.000, 0.000]),
    ],
    "ILE": [
        ("N", [-0.493, 1.373, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.527, -0.000, -0.000]),
    ],
    "LEU": [
        ("N", [-0.520, 1.363, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.525, -0.000, -0.000]),
    ],
    "LYS": [
        ("N", [-0.526, 1.362, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.526, 0.000, 0.000]),
    ],
    "MET": [
        ("N", [-0.521, 1.364, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.525, 0.000, 0.000]),
    ],
    "PHE": [
        ("N", [-0.518, 1.363, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.524, 0.000, -0.000]),
    ],
    "PRO": [
        ("N", [-0.566, 1.351, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.527, -0.000, 0.000]),
    ],
    "SER": [
        ("N", [-0.529, 1.360, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.525, -0.000, -0.000]),
    ],
    "THR": [
        ("N", [-0.517, 1.364, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.526, 0.000, -0.000]),
    ],
    "TRP": [
        ("N", [-0.521, 1.363, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.525, -0.000, 0.000]),
    ],
    "TYR": [
        ("N", [-0.522, 1.362, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.524, -0.000, -0.000]),
    ],
    "VAL": [
        ("N", [-0.494, 1.373, -0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [1.527, -0.000, -0.000]),
    ],
    "UNK": [
        ("N", [0.000, 0.000, 0.000]),
        ("CA", [0.000, 0.000, 0.000]),
        ("C", [0.000, 0.000, 0.000]),
    ],
}

# 0 is hydrophobic / 1 is hydrophilic
HYDROPHOBICITY_LIST_BINARY = {
    "A": 0,
    "R": 1,
    "N": 1,
    "D": 1,
    "C": 0,
    "Q": 1,
    "E": 1,
    "G": 0,
    "H": 1,
    "I": 0,
    "L": 0,
    "K": 1,
    "M": 0,
    "F": 0,
    "P": 0,
    "S": 1,
    "T": 1,
    "W": 0,
    "Y": 1,
    "V": 0,
}

# -1 is negative / 100 is neutral (sentinel value) / 1 is positive
CHARGE_LIST = {
    "A": 100,
    "R": 1,
    "N": 100,
    "D": -1,
    "C": 100,
    "Q": 100,
    "E": -1,
    "G": 100,
    "H": 1,
    "I": 100,
    "L": 100,
    "K": 1,
    "M": 100,
    "F": 100,
    "P": 100,
    "S": 100,
    "T": 100,
    "W": 100,
    "Y": 100,
    "V": 100,
}

# Hydrophobicity table of AAs (numbers are relative to Gly which is set to 0)
HYDROPHOBICITY_LIST = {
    # Very hydrophobic
    'F': 100,
    'I': 99,
    'W': 97,
    'L': 97,
    'V': 76,
    'M': 74,
    
    # Hydrophobic
    'Y': 63,
    'C': 49,
    'A': 41,
    
    # Neutral
    'T': 13,
    'H': 8,
    'G': 0,
    'S': -5,
    'Q': -10,
    
    # Hydrophilic
    'R': -14,
    'K': -23,
    'N': -28,
    'E': -31,
    'P': -46,
    'D': -55
}

# ── Martini 3 CG force field constants ───────────────────────────────────────
# Sources: https://cgmartini.nl/docs/downloads/force-field-parameters/martini3/particle-definitions.html, https://github.com/maccallumlab/martini_openmm/tree/master/tutorial/martini_v3.0.0.itp and Tironi et al. (J. Chem. Phys. 1995) for RF parameters.
# Protein topology (bead types, bonds, constraints, angles, dihedrals, virtual
# sites, secondary-structure rules) follows martinize2's martini3001 force field:
# https://github.com/marrink-lab/vermouth-martinize/tree/master/vermouth/data/force_fields/martini3001
# (05-aminoacids.ff, 15-links_M3.ff) and its atom-to-bead mappings
# (vermouth/data/mappings/martini3001/*.charmm36.map).
# Run settings follow the standard Martini 3 mdp: 1.1 nm cutoff, potential-shifted
# LJ, reaction field with ε_r = 15 and ε_rf = ∞.

# ── Electrostatics ───────────────────────────────────────────────────────────
# Coulomb prefactor f/ε_r. ε_r = 15 is Martini's uniform relative dielectric: it
# screens every charge in the system, not only those in the protein interior.
# Reaction field (Tironi et al., J. Chem. Phys. 1995) with ε_rf = ∞, the Martini 3
# default (GROMACS epsilon_rf = 0): k_rf = 1/(2·rc³), c_rf = 3/(2·rc). The RF
# energy is zero at the cutoff.
MARTINI_EPS_R             = 15.0                 # Martini relative dielectric ε_r
MARTINI_EPS_RF            = math.inf             # reaction-field dielectric ε_rf
MARTINI_COULOMB_K         = 138.935456 / MARTINI_EPS_R   # kJ·nm/(mol·e²)
MARTINI_SOLVENT_CUTOFF_NM = 1.1                  # nm — LJ and RF cutoff
if math.isinf(MARTINI_EPS_RF):
    MARTINI_RF_K = 1.0 / (2.0 * MARTINI_SOLVENT_CUTOFF_NM ** 3)
    MARTINI_RF_C = 3.0 / (2.0 * MARTINI_SOLVENT_CUTOFF_NM)
else:
    MARTINI_RF_K = ((MARTINI_EPS_RF - MARTINI_EPS_R)
                    / (2 * MARTINI_EPS_RF + MARTINI_EPS_R)
                    / MARTINI_SOLVENT_CUTOFF_NM ** 3)
    MARTINI_RF_C = 1.0 / MARTINI_SOLVENT_CUTOFF_NM + MARTINI_RF_K * MARTINI_SOLVENT_CUTOFF_NM ** 2
MARTINI_SOLVENT_BUFFER_NM = 1.2                  # nm padding around protein
MARTINI_SALT_CONC_M       = 0.15                 # mol/L — physiological NaCl

# ── Particle types, masses and LJ pair tables ────────────────────────────────
# Every Martini 3 particle type the model uses. Tables below were generated
# from martini_v3.0.0.itp with scripts/v2/extract_martini3_pair_table.py; rerun
# it to audit or regenerate them.
MARTINI_BEAD_TYPES = (
    'P2', 'SP1', 'SP2', 'SP2a', 'TC3', 'TC6', 'SC3', 'SC2', 'C6', 'SP5', 'P5',
    'SQ5n', 'Q5n', 'TP1', 'SQ4p', 'SQ3p', 'TC4', 'TN6d', 'TN5a', 'SC4', 'TC5',
    'TN6', 'W', 'TQ5',
)
MARTINI_BEAD_TYPE_INDEX: dict[str, int] = {t: i for i, t in enumerate(MARTINI_BEAD_TYPES)}

# [atomtypes] masses: regular (R) beads 72 Da, small (S) 54 Da, tiny (T) 36 Da.
MARTINI_TYPE_MASS_DA = {
    'P2': 72.0, 'SP1': 54.0, 'SP2': 54.0, 'SP2a': 54.0, 'TC3': 36.0, 'TC6': 36.0,
    'SC3': 54.0, 'SC2': 54.0, 'C6': 72.0, 'SP5': 54.0, 'P5': 72.0, 'SQ5n': 54.0,
    'Q5n': 72.0, 'TP1': 36.0, 'SQ4p': 54.0, 'SQ3p': 54.0, 'TC4': 36.0, 'TN6d': 36.0,
    'TN5a': 36.0, 'SC4': 54.0, 'TC5': 36.0, 'TN6': 36.0, 'W': 72.0, 'TQ5': 36.0,
}
MARTINI_WATER_MASS  = 72.0     # W bead (4 × 18 Da)
MARTINI_ION_MASS_NA = 36.0     # NA in martini_v3.0.0_ions_v1.itp: TQ5 default mass
MARTINI_ION_MASS_CL = 35.453   # CL in martini_v3.0.0_ions_v1.itp: explicit mass

# Explicit pairwise LJ σ (nm) and ε (kJ/mol) from martini_v3.0.0.itp
# [nonbond_params]. Martini 3 uses no combining rule; every cross term is listed.
# Row/column order matches MARTINI_BEAD_TYPES. Symmetric, shape 24×24.
_M3_SIGMA = [
    #     P2    SP1    SP2   SP2a    TC3    TC6    SC3    SC2     C6    SP5     P5   SQ5n    Q5n    TP1   SQ4p   SQ3p    TC4   TN6d   TN5a    SC4    TC5    TN6      W    TQ5
    [  0.47,  0.43,  0.43,  0.43, 0.398, 0.395,  0.43,  0.43,  0.47,  0.43,  0.47,  0.43,  0.47, 0.395,  0.43,  0.43, 0.395, 0.395, 0.395,  0.43, 0.395, 0.395, 0.465, 0.395],  # P2
    [  0.43,  0.41,  0.41,  0.41, 0.394, 0.365,  0.41,  0.41,  0.43,  0.41,  0.43,  0.41,  0.43, 0.365,  0.41,  0.41, 0.378, 0.365, 0.365,  0.41, 0.366, 0.365, 0.425, 0.365],  # SP1
    [  0.43,  0.41,  0.41,  0.41, 0.394, 0.365,  0.41,  0.41,  0.43,  0.41,  0.43,  0.41,  0.43, 0.365,  0.41,  0.41, 0.378, 0.365, 0.365,  0.41, 0.366, 0.365, 0.425, 0.365],  # SP2
    [  0.43,  0.41,  0.41,  0.41, 0.394, 0.365,  0.41,  0.41,  0.43,  0.41,  0.43,  0.41,  0.43, 0.365,  0.41,  0.41, 0.378, 0.365, 0.365,  0.41, 0.366, 0.365, 0.425, 0.365],  # SP2a
    [ 0.398, 0.394, 0.394, 0.394,  0.34,  0.34, 0.365, 0.365, 0.395, 0.404, 0.399, 0.484, 0.465, 0.385, 0.404, 0.378,  0.34, 0.366, 0.352, 0.365,  0.34, 0.366, 0.393, 0.505],  # TC3
    [ 0.395, 0.365, 0.365, 0.365,  0.34,  0.34, 0.365, 0.366, 0.395, 0.378, 0.395, 0.366, 0.395,  0.34, 0.365, 0.365,  0.34,  0.34,  0.34, 0.365,  0.34,  0.34, 0.385, 0.352],  # TC6
    [  0.43,  0.41,  0.41,  0.41, 0.365, 0.365,  0.41,  0.41,  0.43, 0.414,  0.43, 0.453, 0.473, 0.394, 0.414,  0.41, 0.365, 0.378, 0.366,  0.41, 0.365, 0.378, 0.425, 0.484],  # SC3
    [  0.43,  0.41,  0.41,  0.41, 0.365, 0.366,  0.41,  0.41,  0.43, 0.414,  0.43, 0.535, 0.552, 0.394, 0.453, 0.421, 0.365, 0.378, 0.378,  0.41, 0.366, 0.378, 0.425, 0.588],  # SC2
    [  0.47,  0.43,  0.43,  0.43, 0.395, 0.395,  0.43,  0.43,  0.47,  0.43,  0.47,  0.43,  0.47, 0.395,  0.43,  0.43, 0.395, 0.395, 0.395,  0.43, 0.395, 0.395, 0.465, 0.395],  # C6
    [  0.43,  0.41,  0.41,  0.41, 0.404, 0.378, 0.414, 0.414,  0.43,  0.41,  0.43,  0.41,  0.43, 0.365,  0.41,  0.41, 0.394, 0.365, 0.365,  0.41, 0.378, 0.365, 0.425, 0.365],  # SP5
    [  0.47,  0.43,  0.43,  0.43, 0.399, 0.395,  0.43,  0.43,  0.47,  0.43,  0.47,  0.43,  0.47, 0.395,  0.43,  0.43, 0.398, 0.395, 0.395,  0.43, 0.395, 0.395, 0.465, 0.395],  # P5
    [  0.43,  0.41,  0.41,  0.41, 0.484, 0.366, 0.453, 0.535,  0.43,  0.41,  0.43,  0.41,0.4375, 0.365,  0.41,  0.41, 0.423, 0.365, 0.365, 0.421, 0.409, 0.365, 0.425, 0.373],  # SQ5n
    [  0.47,  0.43,  0.43,  0.43, 0.465, 0.395, 0.473, 0.552,  0.47,  0.43,  0.47,0.4375,  0.47, 0.395,0.4375,0.4375, 0.404, 0.395, 0.395, 0.443, 0.401, 0.395, 0.465, 0.405],  # Q5n
    [ 0.395, 0.365, 0.365, 0.365, 0.385,  0.34, 0.394, 0.394, 0.395, 0.365, 0.395, 0.365, 0.395,  0.34, 0.365, 0.365, 0.366,  0.34,  0.34, 0.378, 0.352,  0.34, 0.385,  0.34],  # TP1
    [  0.43,  0.41,  0.41,  0.41, 0.404, 0.365, 0.414, 0.453,  0.43,  0.41,  0.43,  0.41,0.4375, 0.365,  0.41,  0.41, 0.394, 0.365, 0.365,  0.41, 0.378, 0.365, 0.425, 0.373],  # SQ4p
    [  0.43,  0.41,  0.41,  0.41, 0.378, 0.365,  0.41, 0.421,  0.43,  0.41,  0.43,  0.41,0.4375, 0.365,  0.41,  0.41, 0.366, 0.365, 0.365,  0.41, 0.365, 0.365, 0.425, 0.373],  # SQ3p
    [ 0.395, 0.378, 0.378, 0.378,  0.34,  0.34, 0.365, 0.365, 0.395, 0.394, 0.398, 0.423, 0.404, 0.366, 0.394, 0.366,  0.34, 0.352, 0.352, 0.365,  0.34, 0.352, 0.393, 0.438],  # TC4
    [ 0.395, 0.365, 0.365, 0.365, 0.366,  0.34, 0.378, 0.378, 0.395, 0.365, 0.395, 0.365, 0.395,  0.34, 0.365, 0.365, 0.352,  0.34,  0.34, 0.366,  0.34,  0.34, 0.385,  0.34],  # TN6d
    [ 0.395, 0.365, 0.365, 0.365, 0.352,  0.34, 0.366, 0.378, 0.395, 0.365, 0.395, 0.365, 0.395,  0.34, 0.365, 0.365, 0.352,  0.34,  0.34, 0.366,  0.34,  0.34, 0.385,  0.34],  # TN5a
    [  0.43,  0.41,  0.41,  0.41, 0.365, 0.365,  0.41,  0.41,  0.43,  0.41,  0.43, 0.421, 0.443, 0.378,  0.41,  0.41, 0.365, 0.366, 0.366,  0.41, 0.365, 0.366, 0.425, 0.423],  # SC4
    [ 0.395, 0.366, 0.366, 0.366,  0.34,  0.34, 0.365, 0.366, 0.395, 0.378, 0.395, 0.409, 0.401, 0.352, 0.378, 0.365,  0.34,  0.34,  0.34, 0.365,  0.34,  0.34, 0.387, 0.424],  # TC5
    [ 0.395, 0.365, 0.365, 0.365, 0.366,  0.34, 0.378, 0.378, 0.395, 0.365, 0.395, 0.365, 0.395,  0.34, 0.365, 0.365, 0.352,  0.34,  0.34, 0.366,  0.34,  0.34, 0.385,  0.34],  # TN6
    [ 0.465, 0.425, 0.425, 0.425, 0.393, 0.385, 0.425, 0.425, 0.465, 0.425, 0.465, 0.425, 0.465, 0.385, 0.425, 0.425, 0.393, 0.385, 0.385, 0.425, 0.387, 0.385,  0.47, 0.385],  # W
    [ 0.395, 0.365, 0.365, 0.365, 0.505, 0.352, 0.484, 0.588, 0.395, 0.365, 0.395, 0.373, 0.405,  0.34, 0.373, 0.373, 0.438,  0.34,  0.34, 0.423, 0.424,  0.34, 0.385, 0.354],  # TQ5
]
_M3_EPS = [
    #     P2    SP1    SP2   SP2a    TC3    TC6    SC3    SC2     C6    SP5     P5   SQ5n    Q5n    TP1   SQ4p   SQ3p    TC4   TN6d   TN5a    SC4    TC5    TN6      W    TQ5
    [  4.06,  3.59,  3.77,  3.77,  1.45,  2.11,  2.16,  2.16,  3.24,  3.77,  4.06, 7.159, 5.668,  2.94, 6.612,  6.41,  1.67,  2.94,   2.7,  2.32,  1.85,  2.94,  4.33, 9.642],  # P2
    [  3.59,  3.07,  3.07,  3.07,  1.29,  1.75,  1.75,  1.75,  2.77,  3.07,  3.59, 6.272, 4.839,  2.57, 5.802, 5.626,  1.45,  2.57,  2.34,  1.91,   1.6,  2.57,  3.83, 8.036],  # SP1
    [  3.77,  3.07,  3.31,  3.31,  1.29,  1.75,  1.75,  1.75,  2.77,  3.31,  3.77, 6.551, 5.125,  2.57, 6.098, 5.885,  1.45,  2.57,  2.34,  1.91,   1.6,  2.57,  4.03, 8.366],  # SP2
    [  3.77,  3.07,  3.31,  3.07,  1.29,  1.75,  1.75,  1.75,  2.77,  3.31,  3.77, 6.081, 4.415,  2.57, 6.568, 6.375,  1.45,  2.83,  2.11,  1.91,   1.6,  2.57,  3.83, 8.366],  # SP2a
    [  1.45,  1.29,  1.29,  1.29,  1.51,  1.23,  1.91,  1.91,  2.11,  1.13,  1.18, 1.469, 0.822, 0.855, 2.059, 2.715,  1.51, 0.935,  1.05,  1.91,  1.23, 0.935,  1.12, 1.818],  # TC3
    [  2.11,  1.75,  1.75,  1.75,  1.23,  1.77,  1.75,   1.6,   2.5,  1.45,  1.67, 3.028, 2.111,  1.23, 3.472, 3.673,  1.51,  1.51,  1.51,  1.91,  1.51,  1.51,  1.55, 4.093],  # TC6
    [  2.16,  1.75,  1.75,  1.75,  1.91,  1.75,  2.35,  2.35,  2.77,  1.56,  1.93, 2.078, 1.463,  1.29, 2.725,  3.25,  1.91,  1.45,   1.6,  2.35,  1.75,  1.45,   1.8, 2.506],  # SC3
    [  2.16,  1.75,  1.75,  1.75,  1.91,   1.6,  2.35,  2.35,  2.53,  1.56,  1.93, 1.568, 1.126,  1.29,   2.0,  2.34,  1.75,  1.45,  1.45,   2.2,   1.6,  1.45,  1.69, 1.749],  # SC2
    [  3.24,  2.77,  2.77,  2.77,  2.11,   2.5,  2.77,  2.53,  3.52,  2.32,  2.96, 4.409, 3.584,  2.11, 4.834, 4.888,  2.31,  2.31,  2.31,  2.92,  2.31,  2.31,  2.78, 6.196],  # C6
    [  3.77,  3.07,  3.31,  3.31,  1.13,  1.45,  1.56,  1.56,  2.32,  3.82,  4.17, 6.993, 5.401,  2.57,  6.48, 6.265,  1.29,  2.34,  2.11,  1.75,  1.45,  2.34,  4.53, 9.037],  # SP5
    [  4.06,  3.59,  3.77,  3.77,  1.18,  1.67,  1.93,  1.93,  2.96,  4.17,  4.48, 7.575, 5.966,  2.94, 7.001, 6.736,  1.45,   2.7,   2.5,  2.16,  1.67,   2.7,  4.75,10.369],  # P5
    [ 7.159, 6.272, 6.551, 6.081, 1.469, 3.028, 2.078, 1.568, 4.409, 6.993, 7.575,  4.08,  5.55, 5.599,  4.32,  3.85, 1.928, 5.856, 4.719, 2.574, 2.238, 5.566,  7.93,   3.6],  # SQ5n
    [ 5.668, 4.839, 5.125, 4.415, 0.822, 2.111, 1.463, 1.126, 3.584, 5.401, 5.966,  5.55,   5.7, 4.267,  5.77,  5.35, 1.026, 4.581, 3.534,  1.74, 1.216, 4.261,  6.34,  6.62],  # Q5n
    [  2.94,  2.57,  2.57,  2.57, 0.855,  1.23,  1.29,  1.29,  2.11,  2.57,  2.94, 5.599, 4.267,  2.28, 5.092, 4.928, 0.935,  2.28,  2.02,  1.45,  1.05,  2.28,  3.42, 7.299],  # TP1
    [ 6.612, 5.802, 6.098, 6.568, 2.059, 3.472, 2.725,   2.0, 4.834,  6.48, 7.001,  4.32,  5.77, 5.092,  3.69,  3.31, 2.488, 4.795, 5.573, 3.224, 2.853, 5.065,  7.65,   3.4],  # SQ4p
    [  6.41, 5.626, 5.885, 6.375, 2.715, 3.673,  3.25,  2.34, 4.888, 6.265, 6.736,  3.85,  5.35, 4.928,  3.31,  3.31, 3.131,  4.91, 5.428, 3.658, 3.421,  4.91,  7.37,   3.0],  # SQ3p
    [  1.67,  1.45,  1.45,  1.45,  1.51,  1.51,  1.91,  1.75,  2.31,  1.29,  1.45, 1.928, 1.026, 0.935, 2.488, 3.131,  1.51,  1.05,  1.05,  1.91,  1.51,  1.05,  1.12, 2.605],  # TC4
    [  2.94,  2.57,  2.57,  2.83, 0.935,  1.51,  1.45,  1.45,  2.31,  2.34,   2.7, 5.856, 4.581,  2.28, 4.795,  4.91,  1.05,  2.02,  2.99,   1.6,  1.23,  2.28,   3.1, 7.228],  # TN6d
    [   2.7,  2.34,  2.34,  2.11,  1.05,  1.51,   1.6,  1.45,  2.31,  2.11,   2.5, 4.719, 3.534,  2.02, 5.573, 5.428,  1.05,  2.99,  1.77,   1.6,  1.23,  2.28,  2.78, 6.895],  # TN5a
    [  2.32,  1.91,  1.91,  1.91,  1.91,  1.91,  2.35,   2.2,  2.92,  1.75,  2.16, 2.574,  1.74,  1.45, 3.224, 3.658,  1.91,   1.6,   1.6,  2.35,  1.91,   1.6,   1.8, 3.433],  # SC4
    [  1.85,   1.6,   1.6,   1.6,  1.23,  1.51,  1.75,   1.6,  2.31,  1.45,  1.67, 2.238, 1.216,  1.05, 2.853, 3.421,  1.51,  1.23,  1.23,  1.91,  1.51,  1.23,  1.36, 3.064],  # TC5
    [  2.94,  2.57,  2.57,  2.57, 0.935,  1.51,  1.45,  1.45,  2.31,  2.34,   2.7, 5.566, 4.261,  2.28, 5.065,  4.91,  1.05,  2.28,  2.28,   1.6,  1.23,  2.28,  3.42, 7.228],  # TN6
    [  4.33,  3.83,  4.03,  3.83,  1.12,  1.55,   1.8,  1.69,  2.78,  4.53,  4.75,  7.93,  6.34,  3.42,  7.65,  7.37,  1.12,   3.1,  2.78,   1.8,  1.36,  3.42,  4.65, 11.46],  # W
    [ 9.642, 8.036, 8.366, 8.366, 1.818, 4.093, 2.506, 1.749, 6.196, 9.037,10.369,   3.6,  6.62, 7.299,   3.4,   3.0, 2.605, 7.228, 6.895, 3.433, 3.064, 7.228, 11.46,  1.18],  # TQ5
]
MARTINI_PAIR_SIGMA_NM = np.array(_M3_SIGMA, dtype=np.float64)
MARTINI_PAIR_EPS_KJ   = np.array(_M3_EPS,   dtype=np.float64)

# LJ potential shift (GROMACS vdw-modifier = Potential-shift): each pair's energy
# is offset so it is zero at the cutoff. The r⁻¹² and r⁻⁶ terms are shifted
# separately, so the repulsive and attractive energy maps each go to zero at rc
# and still sum to the shifted LJ energy.
_SR6_RC = (MARTINI_PAIR_SIGMA_NM / MARTINI_SOLVENT_CUTOFF_NM) ** 6
MARTINI_PAIR_LJ_REP_SHIFT_KJ = 4.0 * MARTINI_PAIR_EPS_KJ * _SR6_RC ** 2   # 4ε(σ/rc)¹²
MARTINI_PAIR_LJ_ATT_SHIFT_KJ = -4.0 * MARTINI_PAIR_EPS_KJ * _SR6_RC       # −4ε(σ/rc)⁶
del _SR6_RC

# Self-interaction (i–i) σ/ε per type: the table diagonal. Reference values only;
# all pair interactions come from the full tables above.
MARTINI_BEAD_TYPE_PARAMS = {
    t: (float(MARTINI_PAIR_SIGMA_NM[i, i]), float(MARTINI_PAIR_EPS_KJ[i, i]))
    for i, t in enumerate(MARTINI_BEAD_TYPES)
}

# ── Residue topologies (martini3001 05-aminoacids.ff) ────────────────────────
# Per residue:
#   beads:      (martini_type, label, charge_e, atoms). BB is always first.
#               atoms are PDB names, or (name, weight) for atoms that Martini 3
#               splits between beads (PHE ring). Missing atoms fall back to CA.
#   bonds:      (a, b, r0_nm, k_kJ_per_mol_nm2). k = None is a constraint
#               (martini3001 [constraints], the default non-FLEXIBLE topology).
#   angles:     (a, b, c, theta0_deg, k_kJ_per_mol), cosine-harmonic
#               (GROMACS angle type 2).
#   dihedrals:  (a, b, c, d, xi0_deg, k_kJ_per_mol_rad2), harmonic improper
#               (GROMACS dihedral type 2).
#   vsites:     {label: [constructing labels]}: centre of mass of the
#               constructing beads (GROMACS virtual_sitesn type 2), mass 0.
#   exclude_all: True if every intra-residue bead pair is excluded from the
#               nonbonded forces (martini3001 [exclusions] for ring residues).
# HIS is the default neutral tautomer (HSD); martini3001 has no partial charge.
_BB_ATOMS = ['N', 'CA', 'C', 'O']

MARTINI_RESIDUES = {
    'GLY': {
        'beads': [('SP1', 'BB', 0.0, _BB_ATOMS)],
    },
    'ALA': {
        'beads': [('SP2', 'BB', 0.0, _BB_ATOMS),
                  ('TC3', 'SC1', 0.0, ['CB'])],
        'bonds': [('BB', 'SC1', 0.270, None)],
    },
    'CYS': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('TC6', 'SC1', 0.0, ['CB', 'SG'])],
        'bonds': [('BB', 'SC1', 0.341, 7500.0)],
    },
    'VAL': {
        'beads': [('SP2', 'BB', 0.0, _BB_ATOMS),
                  ('SC3', 'SC1', 0.0, ['CB', 'CG1', 'CG2'])],
        'bonds': [('BB', 'SC1', 0.292, None)],
    },
    'LEU': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('SC2', 'SC1', 0.0, ['CB', 'CG', 'CD1', 'CD2'])],
        'bonds': [('BB', 'SC1', 0.363, 7500.0)],
    },
    'ILE': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('SC2', 'SC1', 0.0, ['CB', 'CG1', 'CG2', 'CD1'])],
        'bonds': [('BB', 'SC1', 0.341, None)],
    },
    'MET': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('C6', 'SC1', 0.0, ['CB', 'CG', 'SD', 'CE'])],
        'bonds': [('BB', 'SC1', 0.40, 2500.0)],
    },
    'PRO': {
        'beads': [('SP2a', 'BB', 0.0, _BB_ATOMS),
                  ('SC3', 'SC1', 0.0, ['CB', 'CG', 'CD'])],
        'bonds': [('BB', 'SC1', 0.330, 7500.0)],
    },
    'ASN': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('SP5', 'SC1', 0.0, ['CB', 'CG', 'OD1', 'ND2'])],
        'bonds': [('BB', 'SC1', 0.352, 5000.0)],
    },
    'GLN': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('P5', 'SC1', 0.0, ['CB', 'CG', 'CD', 'OE1', 'NE2'])],
        'bonds': [('BB', 'SC1', 0.400, 5000.0)],
    },
    'ASP': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('SQ5n', 'SC1', -1.0, ['CB', 'CG', 'OD1', 'OD2'])],
        'bonds': [('BB', 'SC1', 0.352, 7500.0)],
    },
    'GLU': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('Q5n', 'SC1', -1.0, ['CB', 'CG', 'CD', 'OE1', 'OE2'])],
        'bonds': [('BB', 'SC1', 0.400, 5000.0)],
    },
    'THR': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('SP1', 'SC1', 0.0, ['CB', 'OG1', 'CG2'])],
        'bonds': [('BB', 'SC1', 0.305, None)],
    },
    'SER': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('TP1', 'SC1', 0.0, ['CB', 'OG'])],
        'bonds': [('BB', 'SC1', 0.287, 7500.0)],
    },
    'LYS': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('SC3', 'SC1', 0.0, ['CB', 'CG', 'CD']),
                  ('SQ4p', 'SC2', 1.0, ['CE', 'NZ'])],
        'bonds': [('BB', 'SC1', 0.330, 5000.0),
                  ('SC1', 'SC2', 0.360, 5000.0)],
        'angles': [('BB', 'SC1', 'SC2', 180.0, 25.0)],
    },
    'ARG': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('SC3', 'SC1', 0.0, ['CB', 'CG', 'CD']),
                  ('SQ3p', 'SC2', 1.0, ['NE', 'CZ', 'NH1', 'NH2'])],
        'bonds': [('BB', 'SC1', 0.330, 5000.0),
                  ('SC1', 'SC2', 0.380, 5000.0)],
        'angles': [('BB', 'SC1', 'SC2', 180.0, 25.0)],
    },
    'HIS': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('TC4', 'SC1', 0.0, ['CB', 'CG']),
                  ('TN6d', 'SC2', 0.0, ['CD2', 'NE2']),
                  ('TN5a', 'SC3', 0.0, ['ND1', 'CE1'])],
        'bonds': [('BB', 'SC1', 0.336, 7500.0),
                  ('SC1', 'SC2', 0.320, None),
                  ('SC1', 'SC3', 0.300, None),
                  ('SC2', 'SC3', 0.270, None)],
        'angles': [('BB', 'SC1', 'SC2', 120.0, 50.0),
                   ('BB', 'SC1', 'SC3', 120.0, 50.0)],
        'exclude_all': True,
    },
    'PHE': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('SC4', 'SC1', 0.0, [('CB', 1.0), ('CG', 1.0),
                                       ('CD1', 1 / 3), ('CD2', 1 / 3)]),
                  ('TC5', 'SC2', 0.0, [('CD1', 2 / 3), ('CE1', 1.0), ('CZ', 0.5)]),
                  ('TC5', 'SC3', 0.0, [('CZ', 0.5), ('CD2', 2 / 3), ('CE2', 1.0)])],
        'bonds': [('BB', 'SC1', 0.325, 7500.0),
                  ('SC1', 'SC2', 0.340, None),
                  ('SC1', 'SC3', 0.340, None),
                  ('SC2', 'SC3', 0.290, None)],
        'angles': [('BB', 'SC1', 'SC2', 120.0, 50.0),
                   ('BB', 'SC1', 'SC3', 120.0, 50.0)],
        'exclude_all': True,
    },
    'TYR': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('TC4', 'SC1', 0.0, ['CB', 'CG']),
                  ('TC5', 'SC2', 0.0, ['CD1', 'CE1']),
                  ('TC5', 'SC3', 0.0, ['CD2', 'CE2']),
                  ('TN6', 'SC4', 0.0, ['CZ', 'OH'])],
        'bonds': [('BB', 'SC1', 0.325, 5000.0),
                  ('SC1', 'SC2', 0.300, None),
                  ('SC1', 'SC3', 0.300, None),
                  ('SC2', 'SC4', 0.285, None),
                  ('SC3', 'SC4', 0.285, None),
                  ('SC2', 'SC3', 0.300, None)],
        'angles': [('BB', 'SC1', 'SC2', 120.0, 60.0),
                   ('BB', 'SC1', 'SC3', 120.0, 60.0)],
        'dihedrals': [('SC4', 'SC2', 'SC3', 'SC1', 180.0, 50.0)],
        'exclude_all': True,
    },
    'TRP': {
        'beads': [('P2', 'BB', 0.0, _BB_ATOMS),
                  ('TC4', 'SC1', 0.0, ['CB', 'CG']),
                  ('TN6d', 'SC2', 0.0, ['CD1', 'NE1']),
                  ('TC5', 'SC3', 0.0, ['CE2', 'CD2']),     # virtual site
                  ('TC5', 'SC4', 0.0, ['CE3', 'CZ3']),
                  ('TC5', 'SC5', 0.0, ['CZ2', 'CH2'])],
        'bonds': [('BB', 'SC1', 0.315, 5000.0),
                  ('SC1', 'SC2', 0.335, None),
                  ('SC2', 'SC5', 0.412, None),
                  ('SC4', 'SC5', 0.293, None),
                  ('SC1', 'SC4', 0.404, None),
                  ('SC2', 'SC4', 0.470, None)],
        'angles': [('BB', 'SC1', 'SC2', 120.0, 60.0),
                   ('BB', 'SC1', 'SC4', 130.0, 60.0)],
        'dihedrals': [('SC5', 'SC4', 'SC2', 'SC1', 180.0, 100.0)],
        'vsites': {'SC3': ['SC5', 'SC4', 'SC2', 'SC1']},
        'exclude_all': True,
    },
}

# ── Backbone, by secondary structure (martini3001 15-links_M3.ff) ────────────
# DSSP code → Martini secondary-structure class (vermouth dssp.SS_CG). Any other
# code (coil ' '/'-', PPII 'P', missing) is coil 'C'.
MARTINI_DSSP_TO_SS = {'H': 'H', 'G': 'H', 'I': 'H', 'E': 'E', 'B': 'E',
                      'T': 'T', 'S': 'S'}

# BB–BB bonds, all harmonic. When either residue is helical the bond is stiff:
# 0.310 nm when both are, 0.330 nm when only one is. martini3001 makes these
# helical bonds constraints. Here they are not, because they would form chains
# that branch at ALA, VAL, ILE and THR (whose BB–SC1 is also a constraint).
# OpenMM's iterative constraint solver (CCMA) can diverge on such a branch when
# the backbone straightens there, without reporting it, and the run then fails
# with NaN coordinates. k = 30,000 lets the length vary by about 0.009 nm
# (sqrt(kT/k)) and is stable at the 20 fs production step.
MARTINI_BB_BB_R0          = 0.350    # nm
MARTINI_BB_BB_K           = 4000.0   # kJ/(mol·nm²)
MARTINI_BB_BB_HELIX_R0    = 0.310    # nm, both helical
MARTINI_BB_BB_HELIX_MIX_R0 = 0.330   # nm, one helical
MARTINI_BB_BB_HELIX_K     = 30000.0  # kJ/(mol·nm²)

# BB–BB–BB angles: (form, theta0_deg, k_kJ_per_mol) per residue SS class, for
# non-PRO and PRO residues. form 'reb' is restricted bending (GROMACS type 10),
# 'cos' is cosine-harmonic (GROMACS type 2). Each of the three residues in the
# angle proposes its class's parameters; the lowest k wins, then the lowest
# angle. A helical PRO at the middle of the angle overrides that choice.
MARTINI_BBB_ANGLES = {
    'C': {'default': ('reb', 127.0, 20.0),  'PRO': ('reb', 127.0, 25.0)},
    'S': {'default': ('reb', 130.0, 20.0),  'PRO': ('reb', 130.0, 25.0)},
    'T': {'default': ('reb', 100.0, 20.0),  'PRO': ('reb', 100.0, 25.0)},
    'E': {'default': ('reb', 134.0, 25.0),  'PRO': ('reb', 134.0, 25.0)},
    'H': {'default': ('cos',  96.0, 700.0), 'PRO': ('reb',  98.0, 100.0)},
}
MARTINI_BBB_HELIX_PRO_MIDDLE = ('reb', 98.0, 100.0)

# BB–BB–BB–BB proper dihedral where all four residues are helical
# (GROMACS type 1): k·(1 + cos(φ − φ0)) with φ0 = −120°, k = 400 kJ/mol, n = 1.
MARTINI_BB_HELIX_DIHEDRAL = (-120.0, 400.0, 1)   # (phi0_deg, k_kJ_per_mol, n)

# Short-range elastic bonds that stabilise extended (sheet) regions, applied to
# every run of four consecutive E residues: BB(i)–BB(i+2) and BB(i+1)–BB(i+3)
# at 0.640 nm, BB(i)–BB(i+3) at 0.970 nm, k = 2500 kJ/(mol·nm²).
MARTINI_BB_SHEET_ELASTIC = {2: (0.640, 2500.0), 3: (0.970, 2500.0)}   # offset: (r0, k)

# ── Elastic network (martinize2 -elastic defaults) ───────────────────────────
# Harmonic bonds between every pair of BB beads within MARTINI_EN_UPPER_NM of
# each other in the input structure, at their input distance, k = 700
# kJ/(mol·nm²) (-ef 700, -el 0, -eu 0.9, -ea 0: no distance decay). Residues
# up to MARTINI_EN_RES_MIN_DIST apart in the residue graph (sequence neighbours
# plus disulfide links) get no elastic bond (martini3001 res_min_dist 3), and
# bonds stay within one connected molecule (-eunit molecule); the two sides of
# a chain gap count as one molecule. Dummy gap beads
# get none. martini3001 writes these as GROMACS bond type 1, which with
# nrexcl = 1 also excludes the bonded BB pair from LJ/Coulomb. Here the pair is
# kept (MARTINI_EN_EXCLUDE_PAIRS = False) so backbone contacts stay in the
# energy maps; set True to follow martini3001 exactly.
MARTINI_USE_ELASTIC_NETWORK = True
MARTINI_EN_FORCE_K          = 700.0   # kJ/(mol·nm²)
MARTINI_EN_LOWER_NM         = 0.0
MARTINI_EN_UPPER_NM         = 0.9
MARTINI_EN_RES_MIN_DIST     = 3
MARTINI_EN_EXCLUDE_PAIRS    = False

# ── Disulfide bridges (martinize2 -cys auto, 15-links_M3.ff) ─────────────────
# Two CYS are bridged when their SG atoms are within 0.216 nm, martinize2's
# distance-based bond guess for S–S (1.2 × the 0.18 nm S van der Waals radius).
# Each bridge is a 0.24 nm constraint between the two CYS SC1 beads. The
# constrained pair is excluded from LJ/Coulomb, as nrexcl = 1 does in
# martini3001: at 0.24 nm the TC6–TC6 LJ repulsion would be several hundred
# kJ/mol and dominate the repulsive energy map.
MARTINI_USE_DISULFIDES          = True
MARTINI_DISULFIDE_SG_CUTOFF_NM  = 0.216
MARTINI_DISULFIDE_R0_NM         = 0.24

# ── Chain gaps ───────────────────────────────────────────────────────────────
# Consecutive residues whose CA atoms are further apart than this are not
# bonded: residues are missing between them. Residue numbers are not used, as
# they often jump where the chain is continuous. Bonded CA–CA distances are
# ≤ 0.42 nm; distances across one or more missing residues are nearly all
# > 0.5 nm. No bond, angle or dihedral crosses a gap. If the elastic network
# does not already link its two ends, one bond with the elastic-network force
# constant holds them at their input distance.
MARTINI_GAP_CA_CUTOFF_NM = 0.45
# Old behaviour (True): bridge every jump in residue numbering with dummy GLY
# beads on a straight line. This often fails: the beads overlap when many
# residues are missing over a short distance, can run through the protein, and
# start with 180° angles, where the coil angle potential is singular.
MARTINI_FILL_GAPS        = False

# ── Position restraints during minimization and equilibration ────────────────
# Harmonic restraints, E = k/2·|r − r0|², holding the backbone beads at their
# input-structure positions while the solvent and box relax. k = 1000
# kJ/(mol·nm²) is the usual GROMACS/Martini POSRES value. They are switched off
# for the last MARTINI_POSRES_RELEASE_PS of equilibration, so the protein
# relaxes before production, and removed from the system before production.
MARTINI_USE_POSITION_RESTRAINTS = True
MARTINI_POSRES_FORCE_K          = 1000.0   # kJ/(mol·nm²)
MARTINI_POSRES_SIDECHAINS       = False    # also restrain side-chain beads
MARTINI_POSRES_RELEASE_PS       = 100.0    # ps
