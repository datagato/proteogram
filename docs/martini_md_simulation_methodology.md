# Coarse-Grained Molecular Dynamics Simulation Methodology: Martini 3 Multi-Bead Model

This document describes the Martini 3 coarse-grained (CG) pipeline for calculating pairwise residue-residue interaction energies from molecular dynamics simulations using OpenMM. It is a companion to the atomistic methodology document and covers the scientific basis, force-field parameterisation, explicit solvent treatment, simulation pipeline, and usage of the `MartiniNonBondedForceModel` class.

## Table of Contents

1. [Overview](#overview)
2. [Motivation: Why Martini?](#motivation-why-martini)
3. [System Representation](#system-representation)
   - [Multi-Bead Residue Mapping](#multi-bead-residue-mapping)
   - [Bead Types and LJ Parameters](#bead-types-and-lj-parameters)
   - [Bead Charges](#bead-charges)
   - [Explicit Solvent and Ions](#explicit-solvent-and-ions)
4. [Force Field](#force-field)
   - [Bonded Interactions](#bonded-interactions)
   - [Van der Waals Interactions](#van-der-waals-lennard-jones-interactions)
   - [Electrostatic Interactions: Reaction-Field Coulomb](#electrostatic-interactions-reaction-field-coulomb)
   - [Exclusions and Cutoff](#exclusions-and-cutoff)
   - [Barostat](#barostat)
5. [Solvation Protocol](#solvation-protocol)
   - [Water Bead Placement](#water-bead-placement)
   - [Ion Placement](#ion-placement)
6. [Simulation Pipeline](#simulation-pipeline)
   - [Position Restraints](#position-restraints)
   - [Energy Minimization](#1-energy-minimization)
   - [NVT Equilibration](#2-nvt-equilibration)
   - [NPT Equilibration](#3-npt-equilibration)
   - [Production MD](#4-production-md)
7. [Energy Calculations](#energy-calculations)
   - [Bead-Level Pairwise Energies](#bead-level-pairwise-energies)
   - [Aggregation to Residue Level](#aggregation-to-residue-level)
   - [Distance Matrix](#distance-matrix)
8. [Output Matrices](#output-matrices)
9. [Comparison with Atomistic Model](#comparison-with-atomistic-model)
10. [Usage Example](#usage-example)
11. [Appendix](#appendix)
12. [Future Work](#future-work)
13. [References](#references)

---

## Overview

The Martini pipeline computes the same **pairwise residue-residue interaction energies** as the atomistic pipeline — Van der Waals (attractive and repulsive) and electrostatic (attractive and repulsive) — using the Martini 3 force field [1] with the protein topology that martinize2 generates for it (the `martini3001` force field in vermouth [4]).

Each residue is represented by **1–6 beads** depending on sidechain complexity. Bead positions are computed as centroids of the heavy atoms that Martini 3 maps to each bead. Compared to the atomistic model, this model:

- Encodes sidechain geometry explicitly through multiple beads per residue, with rigid ring residues
- Gives every bead its Martini 3 particle type, with LJ parameters taken directly from the Martini 3 interaction matrix
- Uses secondary-structure-dependent backbone bonds, angles and dihedrals assigned with DSSP
- Simulates **explicit CG water** (W beads, each representing ~4 H₂O molecules) and **NaCl ions**
- Applies **reaction-field electrostatics** and potential-shifted LJ with the standard Martini 3 run settings

The `MartiniNonBondedForceModel` class implements an identical `run_full_pipeline()` interface to `AtomisticNonBondedForceModel`, returning the same five output matrices. `ProteogramV2` selects between models via the `cg_method` argument (`'martini'` or `None` for atomistic).

---

## Motivation: Why Martini?

| Property | Atomistic | Martini |
|---|---|---|
| Beads/atoms per residue | ~10 heavy + H | 1–6 |
| Sidechain geometry | Full | Coarse (0–5 SC beads) |
| Solvent | Explicit TIP3P water | Explicit CG W beads |
| Electrostatics | PME (full long-range) | Reaction-field, 1.1 nm cutoff |
| Timestep | 2 fs | 10 fs (eq) / 20 fs (prod) |
| Typical speedup vs atomistic | 1× | 10–30× |

Martini provides a faster alternative to the atomistic model while retaining explicit solvent and chemically distinct sidechain representations:

- **Faster than atomistic**: the system has ~5–10× fewer particles than all-atom + TIP3P, and the 10–20 fs timestep (vs. 2 fs) further reduces wall time.
- **Explicit solvent with periodic boundaries**: solvates the protein in a periodic CG water box and equilibrates the box volume via NPT before production, providing realistic dielectric screening.
- **Chemically distinct sidechain beads**: Martini 3 particle types (apolar C, intermediate N, polar P, charged Q, in regular, small and tiny sizes) encode sidechain chemical identity more explicitly than a single epsilon value.

---

## System Representation

### Multi-Bead Residue Mapping

Each residue contributes one **backbone (BB)** bead placed at the centroid of `N, CA, C, O` backbone atoms, plus 0–5 **sidechain (SC)** beads. Each SC bead sits at the centroid of the atoms that the martini3001 mapping files assign to it; in PHE, ring atoms shared between two beads contribute to both with fractional weights. If an expected atom is missing from the PDB, the bead falls back to the Cα position automatically.

| Residue(s) | Beads | Labels |
|---|---|---|
| GLY | 1 | BB |
| ALA, VAL, LEU, ILE, PRO, MET, CYS | 2 | BB, SC1 |
| SER, THR, ASN, GLN, ASP, GLU | 2 | BB, SC1 |
| LYS, ARG | 3 | BB, SC1, SC2 |
| HIS, PHE | 4 | BB, SC1–SC3 (ring triangle) |
| TYR | 5 | BB, SC1–SC4 (ring) |
| TRP | 6 | BB, SC1–SC5 (ring; SC3 is a virtual site) |

The BB bead is always the first bead within a residue. This ordering is used throughout the aggregation pipeline. The full bead table is in [Appendix B](#appendix-b-residue-bead-definitions).

---

### Bead Types and LJ Parameters

Every bead carries its actual Martini 3 particle type, as assigned by martini3001 (`05-aminoacids.ff`). The model uses 22 protein types plus water (W) and the ion type (TQ5):

| Role | Martini 3 types |
|---|---|
| Backbone | P2 (most residues), SP1 (GLY), SP2 (ALA, VAL), SP2a (PRO) |
| Apolar side chains | TC3 (ALA), TC6 (CYS), SC3 (VAL, PRO, LYS/ARG linker), SC2 (LEU, ILE), C6 (MET) |
| Polar side chains | TP1 (SER), SP1 (THR), SP5 (ASN), P5 (GLN) |
| Charged side chains | SQ5n (ASP), Q5n (GLU), SQ4p (LYS), SQ3p (ARG) |
| Ring beads | TC4, TN6d, TN5a (HIS); SC4, TC5 (PHE); TC4, TC5, TN6 (TYR); TC4, TN6d, TC5 (TRP) |
| Solvent and ions | W (water), TQ5 (Na⁺ and Cl⁻) |

Pairwise parameters are **not** derived from combining rules. Martini 3 defines nonbonded interaction strengths as an explicit per-type-pair matrix — the `[nonbond_params]` section of `martini_v3.0.0.itp` [1] — rather than reconstructing $\sigma_{ij}, \epsilon_{ij}$ from single-bead values. Accordingly, both the LJ force in the OpenMM simulation and the post-hoc bead-level energy maps look $\sigma_{ij}$ and $\epsilon_{ij}$ up directly from a symmetric pair table indexed by bead type:

$$\sigma_{ij} = \Sigma[\text{type}_i, \text{type}_j], \qquad \epsilon_{ij} = \mathrm{E}[\text{type}_i, \text{type}_j]$$

where $\Sigma$ (`MARTINI_PAIR_SIGMA_NM`) and $\mathrm{E}$ (`MARTINI_PAIR_EPS_KJ`) are the 24×24 tables in `proteogram/common/constants.py`, generated from the ITP by `scripts/v2/extract_martini3_pair_table.py`. In OpenMM these are supplied as `Discrete2DFunction` tabulated functions; in the numpy energy calculation the same tables are indexed by each bead's integer type. This guarantees the residue-level energy maps are scored under the *identical* potential that produced the trajectory.

Some self-interaction values, for reference (the diagonal of the tables):

| Type | Role | σ (nm) | ε (kJ/mol) | Mass (Da) |
|---|---|---|---|---|
| P2 | Backbone | 0.47 | 4.06 | 72 |
| SC2 | LEU/ILE side chain | 0.41 | 2.35 | 54 |
| TP1 | SER side chain | 0.34 | 2.28 | 36 |
| Q5n | GLU side chain | 0.47 | 5.70 | 72 |
| W | CG water (~4 H₂O per bead) | 0.47 | 4.65 | 72 |
| TQ5 | Na⁺ / Cl⁻ | 0.354 | 1.18 | 36 / 35.453 |

**Masses** follow Martini 3 bead size: regular beads 72 Da, small (S) beads 54 Da, tiny (T) beads 36 Da. Na⁺ uses the TQ5 default mass (36 Da) and Cl⁻ the explicit 35.453 Da of `martini_v3.0.0_ions_v1.itp`. The TRP SC3 virtual site is massless.

> **Note.** Solvent and ion beads drive the dynamics but are excluded from the residue-level energy maps. The W self-σ also sets the water grid spacing (see [Water Bead Placement](#water-bead-placement)).

---

### Bead Charges

Only ionised sidechains carry charge. All backbone beads have charge 0 (termini are not charged in this model). The charge assignments follow martini3001:

| Residue | Charged bead | Charge (e) | Basis |
|---|---|---|---|
| ASP | SC1 (SQ5n) | −1.0 | Deprotonated at pH 7 |
| GLU | SC1 (Q5n) | −1.0 | Deprotonated at pH 7 |
| LYS | SC2 (SQ4p) | +1.0 | Fully protonated at pH 7 |
| ARG | SC2 (SQ3p) | +1.0 | Fully protonated at pH 7 |
| HIS | — | 0.0 | Neutral tautomer (martini3001 default HIS) |
| All others | All beads | 0.0 | Neutral at pH 7 |

---

### Explicit Solvent and Ions

The Martini simulation runs in an explicit solvent box:

- **W beads** representing ~4 H₂O each are placed on a cubic grid with 1.2 nm padding on each face of the protein bounding box.
- **Na⁺ and Cl⁻** ions are placed by randomly replacing W beads — first to neutralise the net protein charge, then to reach 0.15 M physiological NaCl.
- Periodic boundary conditions (PBC) are applied to all forces.

The solvent participates fully in the dynamics (driving realistic thermal fluctuations and dielectric screening) but is **excluded from the residue-level energy maps**: the numpy pairwise energy calculation slices only the first $B_{prot}$ bead positions, so water-protein, water-water, and ion-protein interactions do not appear in the output matrices.

---

## Force Field

### Bonded Interactions

All bonded parameters come from martinize2's martini3001 force field [4]: side-chain terms from `05-aminoacids.ff`, backbone terms from `15-links_M3.ff`. The per-residue values are in `MARTINI_RESIDUES` in `proteogram/common/constants.py`.

#### Secondary structure

Backbone terms depend on each residue's secondary structure, assigned by DSSP (`Bio.PDB.DSSP`, which needs the `mkdssp` binary) and mapped to Martini classes as martinize2 does: H/G/I → helix (H), E/B → extended (E), T → turn, S → bend, anything else → coil. If DSSP is unavailable, every residue is treated as coil and a warning is printed. Both Docker images install `mkdssp` (Debian package `dssp`); outside Docker, install it yourself (e.g. `apt install dssp` or `conda install -c conda-forge dssp`). DSSP 4.0.x rejects PDB files without a `CRYST1` record, which ASTRAL `.ent` files lack; the model then retries on a temporary copy with a placeholder P 1 unit cell, which does not change the assignment (DSSP uses only the coordinates). If DSSP still fails, the warning includes mkdssp's own error message.

#### Side-chain bonds and constraints

$$U_{\text{bond}}(r) = \frac{1}{2} k_b (r - r_0)^2$$

BB–SC and SC–SC bonds have residue-specific lengths (0.27–0.47 nm) and force constants (2500–7500 kJ/(mol·nm²)), for example LEU BB–SC1 0.363 nm / 7500, GLN 0.400 nm / 5000, MET 0.40 nm / 2500. Stiff bonds are **constraints**, as in the default (non-`FLEXIBLE`) martini3001 topology: BB–SC1 of ALA, VAL, ILE and THR, and every ring bond of HIS, PHE, TYR and TRP.

#### Backbone bonds (BB–BB)

| Residues | Term | $r_0$ (nm) | $k_b$ (kJ/(mol·nm²)) |
|---|---|---|---|
| Neither helical | Harmonic bond | 0.350 | 4000 |
| Both helical | Harmonic bond | 0.310 | 30,000 |
| One helical | Harmonic bond | 0.330 | 30,000 |

martini3001 makes the helical bonds constraints. Here they are stiff bonds, because the constraints would form chains that branch at ALA, VAL, ILE and THR, whose BB–SC1 is also a constraint. OpenMM solves coupled constraints iteratively and does not report when the iteration diverges, which happens when the backbone straightens at such a branch. The run then fails with "Particle coordinate is NaN". At k = 30,000 the bond length varies by about 0.009 nm. Outside the aromatic rings, no two constraints share a bead.

Extended regions get short elastic bonds inside every run of four consecutive E residues: BB(i)–BB(i+2) and BB(i+1)–BB(i+3) at 0.640 nm, and BB(i)–BB(i+3) at 0.970 nm, all with k = 2500 kJ/(mol·nm²).

#### Angles

Two angle forms are used [5]:

$$U_{\text{ReB}}(\theta) = \frac{1}{2} k_\theta \frac{(\cos\theta - \cos\theta_0)^2}{\sin^2\theta} \qquad U_{\cos}(\theta) = \frac{1}{2} k_\theta (\cos\theta - \cos\theta_0)^2$$

Restricted bending (ReB, GROMACS angle type 10) keeps backbone angles away from 180°. Cosine-harmonic (GROMACS type 2) is used for helical backbone angles and all side-chain angles.

| BB–BB–BB class | Form | $\theta_0$ | $k_\theta$ (kJ/mol), non-PRO / PRO |
|---|---|---|---|
| Coil | ReB | 127° | 20 / 25 |
| Bend | ReB | 130° | 20 / 25 |
| Turn | ReB | 100° | 20 / 25 |
| Extended | ReB | 134° | 25 / 25 |
| Helix | cos (non-PRO), ReB 98° (PRO) | 96° | 700 / 100 |

Each of the three residues of an angle proposes its class's parameters; the lowest force constant wins, then the lowest angle. A helical PRO at the middle of an angle always takes the helical-PRO parameters. In effect, the stiff helix angle applies only where all three residues are helical.

Side-chain angles: BB–SC1–SC2 at 180°, k = 25 for LYS and ARG; BB–SC1–ring angles at 120° (TRP BB–SC1–SC4 at 130°), k = 50 (HIS, PHE) or 60 (TYR, TRP).

#### Dihedrals and virtual site

- **Helix dihedrals**: BB–BB–BB–BB proper dihedrals where all four residues are helical, $U = k(1 + \cos(\phi - \phi_0))$ with $\phi_0 = -120°$, k = 400 kJ/mol, multiplicity 1. The dihedral is left out where the input structure is not helical there (its dihedral is more than 90° from the 60° minimum). This happens where DSSP labels two helices that meet at a kink, usually a glycine, as one. Keeping it forces the backbone through a straight angle, which stalls minimization and ends in NaN.
- **Ring impropers**: one harmonic improper each for TYR (k = 50) and TRP (k = 100), at 180°, which stops the four-bead rings folding along their diagonal.
- **TRP virtual site**: SC3 sits at the centre of mass of SC1, SC2, SC4 and SC5 (an OpenMM `LocalCoordinatesSite`); it is massless but interacts through LJ like any other bead.

#### Chain gaps

Many structures have missing residues. Consecutive residues whose Cα atoms are more than 0.45 nm apart are treated as a chain break: no backbone bond, angle or dihedral crosses it. The two ends are held at their input distance, by the elastic network if they are within its cutoff, or otherwise by one extra bond with the same force constant (700 kJ/(mol·nm²)).

The test uses distance, not residue numbers, because numbering often jumps where the chain is continuous. In a sample of 5,151 SCOPe domains, 30% had a jump in numbering, and 18% of those jumps had no missing residues.

Before December 30, 2026, every jump in numbering was bridged with dummy GLY beads on a straight line between the two ends. Straight lines start with 180° angles, where the coil angle potential is singular, and the beads overlapped each other or the protein. In a sample of domains with jumps, 21 of 60 failed in minimization or NVT; all 60 ran with chain breaks. `MartiniNonBondedForceModel(..., fill_gaps=True)` or `MARTINI_FILL_GAPS` restores the old behaviour.

#### Elastic network and disulfide bridges

Both follow martinize2's defaults and are on by default; turn them off with `MartiniNonBondedForceModel(..., elastic_network=False, disulfides=False)` or with `MARTINI_USE_ELASTIC_NETWORK` / `MARTINI_USE_DISULFIDES` in `constants.py`. For proteogram generation, `create_v2_proteograms.py --no_elastic_network` (or `EN=0` with `create_proteograms_batch.sh`) leaves out the elastic network; `ProteogramV2(..., elastic_network=False)` does the same from Python.

- **Elastic network** (martinize2 `-elastic`, `-ef 700 -el 0 -eu 0.9 -ea 0`): a harmonic bond, k = 700 kJ/(mol·nm²), between every pair of BB beads within 0.9 nm of each other in the input structure, with $r_0$ set to that input distance. Residues up to 3 apart in the residue graph (sequence neighbours plus disulfide links) get no elastic bond (martini3001 `res_min_dist 3`), bonds stay within one connected molecule (`-eunit molecule`), and dummy gap beads get none. The network holds the tertiary structure near the input fold for the whole run.
- **Disulfide bridges** (martinize2 `-cys auto`): two CYS are bridged when their SG atoms are within 0.216 nm, martinize2's distance-based S–S bond guess (1.2 × the 0.18 nm S van der Waals radius). Each bridge is a 0.24 nm constraint between the two CYS SC1 beads (`15-links_M3.ff`).

> **Exclusions differ by design.** martini3001 writes both as GROMACS bond/constraint type 1, which with `nrexcl = 1` also removes the bonded pair from LJ and Coulomb. This model follows that for disulfides: at 0.24 nm the TC6–TC6 LJ repulsion is about 400 kJ/mol and would dominate the repulsive map. For elastic bonds the BB–BB pair is **kept** in the nonbonded forces and the energy maps, because these are exactly the native backbone contacts the maps should show; set `MARTINI_EN_EXCLUDE_PAIRS = True` to follow martini3001 exactly.

---

### Van der Waals (Lennard-Jones) Interactions

$$U_{LJ}(r) = 4\epsilon_{ij} \left[ \left(\frac{\sigma_{ij}}{r}\right)^{12} - \left(\frac{\sigma_{ij}}{r}\right)^{6} \right] - U_{\text{shift},ij}, \qquad U_{\text{shift},ij} = 4\epsilon_{ij} \left[ \left(\frac{\sigma_{ij}}{r_c}\right)^{12} - \left(\frac{\sigma_{ij}}{r_c}\right)^{6} \right]$$

Applied as `CutoffPeriodic` with a 1.1 nm cutoff and potential-shifted to zero at the cutoff, matching the standard Martini 3 settings (GROMACS `vdw-modifier = Potential-shift`) [1]. The cutoff is applied to both protein–protein and protein–solvent pairs; the latter drives realistic solvation dynamics. The per-pair shifts are precomputed as `MARTINI_PAIR_LJ_REP_SHIFT_KJ` and `MARTINI_PAIR_LJ_ATT_SHIFT_KJ`.

#### Separated energy terms

The r⁻¹² and r⁻⁶ terms are shifted separately, so each goes to zero at the cutoff and their sum is the shifted LJ energy:

| Component | Formula | Sign | Physical meaning |
|---|---|---|---|
| **Repulsive** | $4\epsilon_{ij}[(\sigma_{ij}/r)^{12} - (\sigma_{ij}/r_c)^{12}]$ | + | Excluded volume / steric clash |
| **Attractive** | $-4\epsilon_{ij}[(\sigma_{ij}/r)^{6} - (\sigma_{ij}/r_c)^{6}]$ | − | Dispersion / hydrophobic contact |

---

### Electrostatic Interactions: Reaction-Field Coulomb

Standard Martini 3 uses **reaction-field (RF) electrostatics** [2] rather than bare Coulomb or PME. The RF formula models the medium beyond the cutoff $r_c$ as a dielectric continuum with permittivity $\varepsilon_{rf}$; Martini 3 uses $\varepsilon_{rf} = \infty$ (GROMACS `epsilon_rf = 0`):

$$U_{\text{RF}}(r) = \frac{k_e^* \cdot q_i q_j}{\varepsilon_r} \left( \frac{1}{r} + k_{\text{rf}} r^2 - c_{\text{rf}} \right), \quad r < r_c$$

Where:
- $k_e^* = 138.935456$ kJ·nm/(mol·e²) — vacuum Coulomb constant
- $\varepsilon_r = 15$ — Martini's uniform relative permittivity, which screens every charge in the system
- $k_{\text{rf}} = \frac{1}{2 r_c^3}$ — RF curvature term (the $\varepsilon_{rf} \to \infty$ limit of $\frac{\varepsilon_{rf} - \varepsilon_r}{(2\varepsilon_{rf} + \varepsilon_r) r_c^3}$)
- $c_{\text{rf}} = \frac{3}{2 r_c}$ — RF constant, which makes $U_{\text{RF}}(r_c) = 0$

#### Parameter values

| Parameter | Value | Description |
|---|---|---|
| $r_c$ | 1.1 nm | LJ and RF cutoff |
| $\varepsilon_r$ | 15 | Martini relative permittivity |
| $\varepsilon_{rf}$ | ∞ | Reaction-field permittivity |
| $k_{\text{rf}}$ | 0.3757 nm⁻³ | RF curvature coefficient |
| $c_{\text{rf}}$ | 1.3636 nm⁻¹ | RF constant |
| Effective $k_e$ | 138.935456 / 15 = 9.262 kJ·nm/(mol·e²) | Pre-screened Coulomb prefactor |

The full expression used in the `CustomNonbondedForce` and in the numpy energy calculation is:

$$U_{\text{RF}}(r) = 9.262 \cdot q_i q_j \left( \frac{1}{r} + 0.3757 \cdot r^2 - 1.3636 \right), \quad r < 1.1 \text{ nm}$$

The $k_{\text{rf}} r^2$ term grows without bound beyond the cutoff, so the 1.1 nm cutoff is applied strictly in both the OpenMM `CutoffPeriodic` force and in the numpy pairwise energy calculation during production snapshots.

#### Energy classification

| Condition | Energy | Type |
|---|---|---|
| $q_i q_j > 0$ (like charges) | Positive | **Repulsive** |
| $q_i q_j < 0$ (opposite charges) | Negative | **Attractive** |

---

### Exclusions and Cutoff

**Exclusions**: bead pairs separated by one or two bonds or constraints (1-2 and 1-3 pairs, within and between residues) are excluded from both LJ and Coulomb forces. For the ring residues HIS, PHE, TYR and TRP, every intra-residue pair is excluded, as in the martini3001 `[exclusions]` sections. The two ends of each sheet elastic bond and each disulfide bridge are also excluded from each other. Elastic-network pairs are not excluded (see [Elastic network and disulfide bridges](#elastic-network-and-disulfide-bridges)).

**Cutoff**: `CutoffPeriodic` at 1.1 nm for both LJ and Coulomb. This is the standard Martini 3 non-bonded cutoff.

---

### Barostat

A `MonteCarloBarostat` is added to the system during `setup_system()` at 1 bar / 25-step update frequency. Its frequency is managed across pipeline stages:

| Stage | Barostat frequency |
|---|---|
| NVT equilibration | **0** (disabled — constant volume) |
| NPT equilibration | 25 (active — box volume adjusts) |
| Production | 25 (active — maintains pressure during sampling) |

Disabling the barostat during NVT is essential: the solvation box starts slightly under-dense (grid spacing at the LJ minimum rather than liquid density). Allowing volume rescaling before the system is thermally equilibrated causes extreme local forces that drive coordinates to NaN.

---

## Solvation Protocol

### Water Bead Placement

W beads are placed on a **cubic grid** with spacing set to the W–W LJ minimum distance:

$$d_{\text{grid}} = 2^{1/6} \cdot \sigma_W = 2^{1/6} \times 0.47 \approx 0.527 \text{ nm}$$

This spacing ensures adjacent W beads start at zero force — placing them at $\sigma_W$ (0.47 nm, the LJ zero-crossing) would put them in the repulsive region, launching beads during minimisation.

The box extends 1.2 nm beyond the protein bounding box on each face:

$$L_x = x_{\max} - x_{\min} + 2 \times 1.2 \text{ nm}, \quad \text{etc.}$$

W beads within **0.53 nm** of any protein bead are removed to prevent high-energy initial contacts. The resulting grid density is ~6.8 W beads/nm³, slightly below the Martini liquid-water target of ~8.4 W/nm³ — NPT equilibration shrinks the box to the correct density.

### Ion Placement

Ions are placed by randomly sampling W bead slots (fixed seed 42 for reproducibility):

1. **Neutralisation**: if the protein has net charge $q_{\text{net}}$ (rounded to nearest integer), add $|q_{\text{net}}|$ counterions (Na⁺ for negative protein, Cl⁻ for positive).
2. **Physiological salt**: add NaCl pairs to reach 0.15 M. The number of pairs is:

$$n_{\text{pairs}} = \text{round}\left( 0.15 \text{ mol/L} \times V_{\text{box}} \text{ (L)} \times N_A \right)$$

The selected W beads are replaced by ion particles; the remaining W beads stay in place.

---

## Simulation Pipeline

### Default Parameters

| Parameter | Value | Description |
|---|---|---|
| Temperature | 310.15 K (37 °C) | Physiological temperature |
| Equilibration timestep | 10 fs | Conservative while system settles (NVT + NPT) |
| Production timestep | 20 fs | Standard Martini 3 W-model timestep |
| Integrator | Langevin Middle | 1 ps⁻¹ friction coefficient |
| Protein bead mass | 72 / 54 / 36 Da | Martini 3 regular / small / tiny beads |
| W bead mass | 72 Da | ~4 × 18 Da |
| Box padding | 1.2 nm | Solvent buffer on each face |
| Position restraints | BB beads, 1000 kJ/(mol·nm²) | Minimization and equilibration only |

> **State continuity**: bead positions are propagated between all pipeline stages. After each stage, `getState(enforcePeriodicBox=True)` is called to wrap positions back into the primary box before creating the next simulation object. After NPT equilibration, the equilibrated box vectors are explicitly propagated back to the topology, system defaults, and `_box_lengths` so that the production simulation starts with the correct box geometry.

---

### Position Restraints

**Purpose**: Keep the protein at its input structure while the solvent and box relax around it.

Each backbone bead is tied to its position in the input structure by a harmonic restraint:

$$E = \tfrac{1}{2} k \, |\mathbf{r} - \mathbf{r}_0|^2, \qquad k = 1000 \text{ kJ/(mol·nm²)}$$

| Stage | Restraints |
|---|---|
| Minimization | on |
| NVT equilibration | on |
| NPT equilibration | on for the first 150 ps, off for the last 100 ps |
| Production | removed from the system |

- **Release**: the unrestrained end of equilibration lets the protein relax before energies are collected. In a stage shorter than 200 ps, the release takes half of it.
- **Reference**: the input structure, not the minimized one. Unrestrained minimization alone moved the backbone 2.6 Å (ubiquitin) and 1.8 Å (T4 lysozyme) RMSD from the input, against 0.5 and 0.4 Å with restraints.
- **Box relaxation**: the reference positions stay fixed while the barostat changes the box. In the same two proteins the volume shrank slightly more slowly but reached the same value within the 250 ps of NPT.
- **Beads left out**: the TRP virtual site, and dummy gap beads if `fill_gaps` is on. Side-chain beads are restrained only with `restrain_sidechains=True`.
- **Logged energies**: potential energies reported while the restraints are on include the restraint energy.

Restraints are on by default. Turn them off with `create_v2_proteograms.py --no_position_restraints`, `POSRES=0` with `create_proteograms_batch.sh`, or `position_restraints=False` in `ProteogramV2` or `MartiniNonBondedForceModel`. The force constant is the `restraint_k` argument of `MartiniNonBondedForceModel`. The defaults are the `MARTINI_POSRES_*` and `MARTINI_USE_POSITION_RESTRAINTS` constants in `constants.py`.

> Images made before December 30, 2026 were made without restraints. Whether restraints change the final maps or retrieval has not been established, so do not mix the two in one corpus. When querying a corpus made without them, use `query_similar_proteins.py --no_position_restraints`.

---

### 1. Energy Minimization

**Purpose**: Relax any strained initial bead geometry and high-energy water–protein contacts.

| Parameter | Value |
|---|---|
| Algorithm | L-BFGS (OpenMM default) |
| Max iterations | 2,000 |

---

### 2. NVT Equilibration

**Purpose**: Thermalise the system to 310 K at constant volume before allowing box relaxation.

| Parameter | Value |
|---|---|
| Ensemble | NVT (barostat disabled) |
| Steps | 25,000 (250 ps at 10 fs/step) |
| Temperature | 310.15 K |
| Reporting interval | 2,500 steps (25 ps) |

Velocities are initialised from a Maxwell-Boltzmann distribution at 310 K. The barostat is disabled (frequency = 0) throughout this stage. Allowing box rescaling before thermalisation is complete causes the minimiser to produce NaN coordinates — the slightly under-dense initial grid generates large inter-bead forces that NPT would amplify before Langevin friction has damped them.

---

### 3. NPT Equilibration

**Purpose**: Allow the simulation box volume to relax to the correct liquid-water density under barostat control.

| Parameter | Value |
|---|---|
| Ensemble | NPT (barostat frequency = 25) |
| Steps | 25,000 (250 ps at 10 fs/step) |
| Pressure | 1.0 bar |
| Temperature | 310.15 K |
| Reporting interval | 2,500 steps (25 ps) with volume output |

NPT runs for proteins of every size. Until December 30, 2026 it was skipped for proteins under 50 residues, whose box then shrank to its equilibrium volume (by about 15–30%) at the start of production instead.

After NPT equilibration, the converged box vectors are **propagated back** to the OpenMM topology, system defaults, and the internal `_box_lengths` array. Without this propagation, the subsequent production simulation is created with the original (over-large) box while bead positions correspond to the compressed NPT box — this creates extreme local density at one corner and immediately produces NaN.

---

### 4. Production MD

**Purpose**: Generate a thermally and mechanically equilibrated trajectory for residue-level energy sampling.

| Parameter | Value |
|---|---|
| Ensemble | NPT (barostat frequency = 25) |
| Steps | 100,000 (2 ns at 20 fs/step) by default |
| Energy snapshot interval | 5,000 steps (100 ps) |
| Frames collected | 20 |

The production length is set with `ProteogramV2(..., production_ns=...)`, `create_v2_proteograms.py --production_ns` or `PROD_NS=` in `create_proteograms_batch.sh`; it must be a multiple of 0.1 ns. The default was 5 ns (250,000 steps) until December 2026. In a convergence test on three domains (56–160 residues, two independent replicates each), the van der Waals image channels of a 2 ns run agreed with an independent 5 ns run as well as two 5 ns runs agree with each other (≈99% of that agreement; ≈97% at 1 ns), while the sparse electrostatic channels showed no consistent gain from longer runs. Use `--production_ns 5` to reproduce images made with the old default.

At each snapshot, all bead positions are extracted and protein-only pairwise energies are computed in numpy (see [Energy Calculations](#energy-calculations)). Solvent and ion beads drive the dynamics but do not contribute to the output energy maps.

---

## Energy Calculations

### Bead-Level Pairwise Energies

At each production snapshot, bead-level $B_{prot} \times B_{prot}$ interaction matrices are computed in vectorised numpy, **consistent with the OpenMM force expressions**:

#### LJ energy (protein beads only, upper triangle)

$$U_{LJ,b_1 b_2} = \begin{cases}
4\epsilon_{b_1 b_2}\left[\left(\frac{\sigma_{b_1 b_2}}{r_{b_1 b_2}}\right)^{12} - \left(\frac{\sigma_{b_1 b_2}}{r_{b_1 b_2}}\right)^{6}\right] - U_{\text{shift},b_1 b_2} & r < 1.1 \text{ nm, non-excluded} \\
0 & \text{otherwise}
\end{cases}$$

Split into repulsive (positive $r^{-12}$ term) and attractive (negative $r^{-6}$ term) components, each shifted to zero at the cutoff as in the simulation (see [Van der Waals Interactions](#van-der-waals-lennard-jones-interactions)). The per-pair parameters $\sigma_{b_1 b_2}$ and $\epsilon_{b_1 b_2}$ are read from the same explicit Martini 3 pair tables used by the OpenMM LJ force (see [Bead Types and LJ Parameters](#bead-types-and-lj-parameters)) — not recombined via Lorentz-Berthelot — so the map matches the sampled dynamics exactly.

#### Reaction-field Coulomb (protein beads only, upper triangle)

$$U_{\text{RF},b_1 b_2} = \begin{cases}
9.262 \cdot q_{b_1} q_{b_2} \left(\frac{1}{r} + 0.3757 r^2 - 1.3636\right) & r < 1.1 \text{ nm, non-excluded} \\
0 & \text{otherwise}
\end{cases}$$

Split into attractive ($U < 0$) and repulsive ($U > 0$) components.

#### Minimum image convention

Bead-pair distances use the minimum image convention (MIC) for periodic boundary conditions:

$$\Delta\vec{r}_{ij} \leftarrow \Delta\vec{r}_{ij} - \text{round}\!\left(\frac{\Delta\vec{r}_{ij}}{L}\right) \cdot L$$

where $L$ is the box edge length vector. This matches OpenMM's `CutoffPeriodic` treatment.

---

### Aggregation to Residue Level

Bead-level $B_{prot} \times B_{prot}$ matrices are collapsed to residue-level $N \times N$ matrices via the **indicator matrix** $\mathbf{I} \in \{0,1\}^{N \times B_{prot}}$, where $I_{ib} = 1$ iff bead $b$ belongs to residue $i$:

$$E^{\text{residue}}[i,j] = \sum_{b_1 \in i,\; b_2 \in j} E^{\text{bead}}[b_1, b_2] = \left(\mathbf{I} \cdot E^{\text{bead}} \cdot \mathbf{I}^T\right)_{ij}$$

This matrix multiply aggregates all bead-pair contributions (BB–BB, BB–SC, SC–SC) between residue $i$ and residue $j$ into a single residue-pair energy.

> **Contrast with atomistic**: the atomistic model iterates over all atom pairs within each residue pair and normalises by the number of atom pairs. The Martini model sums bead-pair energies without normalisation — each bead already represents multiple heavy atoms, so the energies are inherently coarser.

---

### Distance Matrix

The distance map uses **BB bead positions only**, providing a residue-level backbone distance matrix analogous to the Cα distance matrix in `ProteogramV2`. It is returned by the pipeline but is no longer a channel of the Proteogram image (the upper blue channel is now the hydrophobicity difference, computed from crystal-structure Cα distances):

$$d_{ij}^{\text{BB}} = \|\vec{r}_{BB,i} - \vec{r}_{BB,j}\| \times 10 \quad \text{(Å)}$$

Upper triangle only ($j \geq i + 3$); lower triangle is zero.

### Accumulation and averaging

All five matrices are accumulated over all production frames and averaged:

$$\bar{E}_{ij} = \frac{1}{N_{\text{frames}}} \sum_{f=1}^{N_{\text{frames}}} E_{ij}^{(f)}$$

---

## Output Matrices

The pipeline produces **5 N×N matrices** (where N = number of protein residues), identical in format to `AtomisticNonBondedForceModel`:

| Matrix | Formula | Units |
|---|---|---|
| `vdw_energy_attractive` | $-4\epsilon_{ij}[(\sigma_{ij}/r)^6 - (\sigma_{ij}/r_c)^6]$, summed over bead pairs | kJ/mol |
| `vdw_energy_repulsive` | $4\epsilon_{ij}[(\sigma_{ij}/r)^{12} - (\sigma_{ij}/r_c)^{12}]$, summed over bead pairs | kJ/mol |
| `es_energy_attractive` | $U_{\text{RF}}$ when $q_{b_1}q_{b_2} < 0$, summed over bead pairs | kJ/mol |
| `es_energy_repulsive` | $U_{\text{RF}}$ when $q_{b_1}q_{b_2} > 0$, summed over bead pairs | kJ/mol |
| `dist_avg` | BB–BB bead distance | Å |

### Matrix properties

- **Dimensions**: N × N (protein residues only; solvent excluded)
- **Storage**: Upper triangle only
- **Averaging**: Frame-averaged over all production snapshots
- **Normalisation**: None — bead-pair energies are summed, not averaged per pair

### Normalisation convention in ProteogramV2

`ProteogramV2.normalize_map()` rescales each matrix independently to [0–255]. Attractive energy channels (`vdw_att`, `es_att`) have values ≤ 0; their absolute value is taken first so that zero (no interaction) maps to 0 (dark) and large-magnitude interactions map to 255 (bright). Repulsive and distance channels are already ≥ 0 and normalise correctly without transformation.

---

## Comparison with Atomistic Model

| Property | Atomistic | Martini |
|---|---|---|
| Class | `AtomisticNonBondedForceModel` | `MartiniNonBondedForceModel` |
| Particles | All heavy + H + TIP3P water | 1–6 CG beads/residue + W + ions |
| Solvent | Explicit TIP3P | Explicit W beads (CG) |
| Electrostatics | PME, long-range | Reaction-field, 1.1 nm cutoff |
| Dielectric | RESP partial charges | ε_r=15 uniform, ε_rf=∞ RF boundary |
| Charges | RESP (all atoms) | Ionised sidechains only (on SC bead) |
| Timestep | 2 fs | 10 fs (eq) / 20 fs (prod) |
| Equilibration | NVT (100 ps) + NPT (100 ps) | NVT (250 ps) + NPT (250 ps) |
| Production | 1 ns (500,000 steps) | 2 ns (100,000 steps) |
| Energy interval | 20 ps (50 frames) | 100 ps (20 frames) |
| Typical speedup | 1× baseline | 10–30× |
| API / output | `run_full_pipeline()` → 5 matrices | identical |

---

## Usage Example

### Minimal API usage

```python
from proteogram.v2 import MartiniNonBondedForceModel

model = MartiniNonBondedForceModel(
    pdb_path='protein.pdb',
    output_dir='output',
    temperature=310.15,  # Kelvin
    use_gpu=False,
)

vdw_att, vdw_rep, es_att, es_rep, dist_avg = model.run_full_pipeline(
    nvt_steps=25000,           # 250 ps NVT equilibration
    npt_steps=25000,           # 250 ps NPT equilibration
    production_steps=100000,   # 2 ns production (at 20 fs/step)
    energy_calc_interval=5000, # snapshot every 100 ps (20 frames)
    debug=False,
)

model.cleanup_all_resources(final_run=True)
```

### Via ProteogramV2 (recommended)

```python
from proteogram.v2 import ProteogramV2

# Set cg_method at construction time — all calls use Martini CG
pg = ProteogramV2(
    pdb_path='protein.pdb',
    output_dir='output',
    chain_id='A',
    cg_method='martini',
)
proteogram_array, errors = pg.calculate_proteogram()

# Or override per-call to compare models on the same protein
pg = ProteogramV2('protein.pdb', 'output', 'A')
array_atomistic, _ = pg.calculate_proteogram(cg_method=None)
array_martini, _   = pg.calculate_proteogram(cg_method='martini')
```

---

## Appendix

### Appendix A: Energy Monitoring

#### Expected energy ranges (Martini)

| Stage | Expectation |
|---|---|
| After minimization | Large negative; W bead repulsions resolved |
| NVT equilibration | Energy decreases and stabilises; temperature converges to 310 K |
| NPT equilibration | Volume decreases from initial grid density (~6.8 W/nm³) to Martini water density (~8.4 W/nm³) |
| Production | Fluctuates around a stable mean; no systematic drift |

#### Per-bead energy reference

| System size | Approximate system particles | Typical potential energy |
|---|---|---|
| Small protein (50 residues) | ~150 protein + ~2,000 W + ions | −10,000 to −25,000 kJ/mol |
| Medium protein (100 residues) | ~300 protein + ~4,000 W + ions | −20,000 to −50,000 kJ/mol |
| Large protein (200 residues) | ~600 protein + ~8,000 W + ions | −40,000 to −100,000 kJ/mol |

Martini energies are larger in absolute magnitude than atomistic energies on a per-residue basis due to the coarser force field, but smaller in total because the system has fewer particles. Track stability and trends rather than specific values.

#### Setup summary printed by `setup_system()`

```
  Chain breaks: <n> (missing residues)
  Secondary structure: <n> helix, <n> extended, <n> coil/turn/bend residues
  Solvation box: 5.90 × 6.49 × 5.75 nm  (220.2 nm³)
  Placed 1172 W beads (280 removed for clashes with protein)
  Net protein charge = -5  →  neutralization: 5 Na⁺, 0 Cl⁻
  NaCl (0.15 M, 20 pairs): 25 Na⁺ total, 20 Cl⁻ total  [system net charge = +0]
  Position restraints: <n> BB beads, k = 1000 kJ/(mol·nm²)
Martini CG system: 168 residues, 378 protein beads + 1127 W + 25 Na⁺ + 20 Cl⁻ = 1550 total; ...
```

If DSSP cannot run, a `WARNING: DSSP unavailable (...)` line replaces the secondary-structure line and every residue is treated as coil.

Sanity checks:
- System net charge should be 0
- Box volume should grow with protein size
- W bead count should be several times the protein bead count

---

### Appendix B: Residue Bead Definitions

Full bead assignment table, from martini3001 (`05-aminoacids.ff` and the `*.charmm36.map` mapping files). Format: Martini 3 type / charge (e) / centroid atom names. `×w` marks an atom shared between beads with weight w.

| Residue | BB | SC1 | SC2 | SC3 | SC4 | SC5 |
|---|---|---|---|---|---|---|
| GLY | SP1/0/N,CA,C,O | — | — | — | — | — |
| ALA | SP2/0/N,CA,C,O | TC3/0/CB | — | — | — | — |
| CYS | P2/0/N,CA,C,O | TC6/0/CB,SG | — | — | — | — |
| VAL | SP2/0/N,CA,C,O | SC3/0/CB,CG1,CG2 | — | — | — | — |
| LEU | P2/0/N,CA,C,O | SC2/0/CB,CG,CD1,CD2 | — | — | — | — |
| ILE | P2/0/N,CA,C,O | SC2/0/CB,CG1,CG2,CD1 | — | — | — | — |
| MET | P2/0/N,CA,C,O | C6/0/CB,CG,SD,CE | — | — | — | — |
| PRO | SP2a/0/N,CA,C,O | SC3/0/CB,CG,CD | — | — | — | — |
| ASN | P2/0/N,CA,C,O | SP5/0/CB,CG,OD1,ND2 | — | — | — | — |
| GLN | P2/0/N,CA,C,O | P5/0/CB,CG,CD,OE1,NE2 | — | — | — | — |
| ASP | P2/0/N,CA,C,O | SQ5n/−1/CB,CG,OD1,OD2 | — | — | — | — |
| GLU | P2/0/N,CA,C,O | Q5n/−1/CB,CG,CD,OE1,OE2 | — | — | — | — |
| THR | P2/0/N,CA,C,O | SP1/0/CB,OG1,CG2 | — | — | — | — |
| SER | P2/0/N,CA,C,O | TP1/0/CB,OG | — | — | — | — |
| LYS | P2/0/N,CA,C,O | SC3/0/CB,CG,CD | SQ4p/+1/CE,NZ | — | — | — |
| ARG | P2/0/N,CA,C,O | SC3/0/CB,CG,CD | SQ3p/+1/NE,CZ,NH1,NH2 | — | — | — |
| HIS | P2/0/N,CA,C,O | TC4/0/CB,CG | TN6d/0/CD2,NE2 | TN5a/0/ND1,CE1 | — | — |
| PHE | P2/0/N,CA,C,O | SC4/0/CB,CG,CD1×1/3,CD2×1/3 | TC5/0/CD1×2/3,CE1,CZ×1/2 | TC5/0/CZ×1/2,CD2×2/3,CE2 | — | — |
| TYR | P2/0/N,CA,C,O | TC4/0/CB,CG | TC5/0/CD1,CE1 | TC5/0/CD2,CE2 | TN6/0/CZ,OH | — |
| TRP | P2/0/N,CA,C,O | TC4/0/CB,CG | TN6d/0/CD1,NE1 | TC5/0/virtual site (centre of SC1, SC2, SC4, SC5) | TC5/0/CE3,CZ3 | TC5/0/CZ2,CH2 |

---

### Appendix C: Reaction-Field Parameter Derivation

The general RF parameters of Tironi et al. [2] are

$$k_{\text{rf}} = \frac{\varepsilon_{rf} - \varepsilon_r}{2\varepsilon_{rf} + \varepsilon_r} \cdot \frac{1}{r_c^3}, \qquad c_{\text{rf}} = \frac{1}{r_c} + k_{\text{rf}} r_c^2$$

Martini 3 uses $\varepsilon_{rf} = \infty$, for which

$$k_{\text{rf}} = \frac{1}{2 r_c^3} = \frac{1}{2 \times 1.1^3} \approx 0.3757 \text{ nm}^{-3}, \qquad c_{\text{rf}} = \frac{3}{2 r_c} = \frac{3}{2 \times 1.1} \approx 1.3636 \text{ nm}^{-1}$$

These terms ensure that:
1. The electrostatic potential is zero at $r = r_c$ ($c_{\text{rf}}$ shifts it there)
2. The electrostatic force is also zero at $r = r_c$, since $\varepsilon_{rf} = \infty$ makes the reaction-field term exactly cancel the Coulomb force at the cutoff
3. Long-range interactions ($r > r_c$) are approximated by the response of a conducting continuum

`MARTINI_EPS_RF` in `constants.py` can be set to a finite value; the general formulas above are then used.

---

### Appendix D: Scientific Basis and Limitations

#### What the Martini CG model captures

- **Sidechain chemical identity**: each bead has its Martini 3 particle type, so apolar, polar, charged and aromatic character, and bead size, come from the same interaction matrix the force field was parameterised with.
- **Salt bridges and electrostatic interactions**: charges placed on the correct sidechain bead give geometrically meaningful electrostatic interactions between charged pairs.
- **Solvent screening via explicit water**: W beads provide realistic dielectric boundary conditions and drive protein conformational sampling through collisions, analogously to TIP3P in the atomistic model.
- **Ring geometry**: HIS, PHE, TYR and TRP are rigid multi-bead rings held by constraints, impropers and (TRP) a virtual site.
- **Local secondary structure**: DSSP-dependent backbone bonds, angles, helix dihedrals and sheet elastic bonds keep helices and strands close to their input geometry.
- **Tertiary structure**: the BB elastic network and disulfide constraints hold the fold near the input structure.

#### What the Martini CG model does not capture

The model follows martinize2's default martini3001 topology, with these differences:

- **Uncharged termini**: martinize2 charges the N- and C-terminal backbone beads by default; here they stay neutral P2/SP1/SP2 beads.
- **No helix dihedral at kinks**: martini3001 adds the helix dihedral to any four consecutive helical residues. Here it is skipped where the input structure does not twist like a helix.
- **No Gō model or side-chain "scFix" corrections**: the elastic network is used instead of GoMartini, and the optional martinize2 `-scfix` side-chain angle/dihedral corrections are not added.
- **Helical BB–BB bonds are stiff bonds**, not constraints, to keep the constraint solver stable (see [Backbone bonds](#backbone-bonds-bbbb)).
- **Elastic-network pairs keep their nonbonded interactions**: martini3001 would exclude them (see above).
- **Exclusions**: martini3001 proteins use `nrexcl = 1` (only directly bonded pairs). This model also excludes 1-3 pairs, which removes BB(i)–BB(i+2) and similar pairs from the nonbonded forces and the energy maps.
- **Secondary structure needs DSSP**: without `mkdssp` installed, every residue is treated as coil.
- **Specific hydrogen bonding**: no explicit H-bond terms. Polar interactions are represented only through the LJ parameters of the polar bead types.
- **Side-chain conformational detail**: SC bead centroids cannot represent rotamer diversity; packing interactions are averaged into a single centroid position per bead.

#### Why these limitations are acceptable for proteograms

`ProteogramV2.normalize_map()` rescales each energy channel independently to [0–255] (attractive channels via `abs()` first). The **relative spatial pattern** of residue-residue interactions — which pairs are strongly interacting relative to others — is what the downstream model uses for structure comparison. The Martini model captures this pattern while running significantly faster than the atomistic model.

---

## Future Work

### Equilibration protocol refinements

- **Less aggressive equilibration timestep.** Equilibration currently runs at 10 fs. More conservative protocols start at a smaller step (e.g. 2–5 fs) while the system is still settling, then ramp up to the 20 fs production timestep. In a first check on ubiquitin (76 residues) and T4 lysozyme (164 residues), 5 fs gave the same equilibrated volume and backbone drift as 10 fs, and neither failed. It still needs testing on difficult inputs (large, highly charged or poorly packed). Stage lengths are set in steps, so the step counts must be raised along with a smaller timestep to keep the same simulated time.

---

## References

1. Souza, P. C. T., et al. (2021). "Martini 3: a general purpose force field for coarse-grained molecular dynamics". *Nature Methods*. 18(4): 382–388.
2. Tironi, I. G., et al. (1995). "A generalized reaction field method for molecular dynamics simulations". *The Journal of Chemical Physics*. 102(13): 5451–5459.
3. Eastman, P., et al. (2023). "OpenMM 8: Molecular Dynamics Simulation with Machine Learning Potentials". *Journal of Physical Chemistry B*. 128(1): 109-116.
4. Kroon, P. C., et al. "Martinize2 and Vermouth: Unified Framework for Topology Generation". *eLife*. 12: RP90627. Force-field files: https://github.com/marrink-lab/vermouth-martinize/tree/master/vermouth/data/force_fields/martini3001
5. Bulacu, M., et al. (2013). "Improved Angle Potentials for Coarse-Grained Molecular Dynamics Simulations". *Journal of Chemical Theory and Computation*. 9(8): 3282–3292.
