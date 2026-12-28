"""Print the Martini 3 LJ pair tables used in proteogram/common/constants.py.

Reads the [atomtypes] and [nonbond_params] sections of martini_v3.0.0.itp and
prints MARTINI_BEAD_TYPES, _M3_SIGMA, _M3_EPS and the type masses for the bead
types listed below, ready to paste into constants.py. Use it to regenerate or
audit the tables.

The ITP is at
https://github.com/maccallumlab/martini_openmm/blob/master/tutorial/martini/martini_v3.0.0.itp
(the same file as the cgmartini.nl Martini 3.0.0 release).

Usage:
    python scripts/v2/extract_martini3_pair_table.py path/to/martini_v3.0.0.itp
"""

import argparse

# Every Martini 3 particle type the CG model uses, in table order. Protein
# types follow martinize2's martini3001 force field (05-aminoacids.ff); W is
# water and TQ5 is the Na+/Cl- type (martini_v3.0.0_ions_v1.itp).
BEAD_TYPES = (
    # backbone
    'P2', 'SP1', 'SP2', 'SP2a',
    # side chains
    'TC3', 'TC6', 'SC3', 'SC2', 'C6', 'SP5', 'P5', 'SQ5n', 'Q5n', 'TP1',
    'SQ4p', 'SQ3p', 'TC4', 'TN6d', 'TN5a', 'SC4', 'TC5', 'TN6',
    # solvent and ions
    'W', 'TQ5',
)


def read_itp(path):
    masses, pairs = {}, {}
    section = None
    with open(path) as fh:
        for line in fh:
            s = line.split(';')[0].strip()
            if not s:
                continue
            if s.startswith('['):
                section = s.strip('[] ')
                continue
            cols = s.split()
            if section == 'atomtypes':
                masses[cols[0]] = float(cols[1])
            elif section == 'nonbond_params':
                a, b = cols[0], cols[1]
                pairs[(a, b)] = pairs[(b, a)] = (float(cols[3]), float(cols[4]))
    return masses, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('itp', help='path to martini_v3.0.0.itp')
    args = ap.parse_args()
    masses, pairs = read_itp(args.itp)

    missing = [t for t in BEAD_TYPES if t not in masses]
    if missing:
        raise SystemExit(f'types not in ITP: {missing}')

    width = max(len(t) for t in BEAD_TYPES)
    print('MARTINI_BEAD_TYPES = (')
    print('    ' + ', '.join(repr(t) for t in BEAD_TYPES) + ',')
    print(')')
    print('MARTINI_TYPE_MASS_DA = {')
    for t in BEAD_TYPES:
        print(f'    {t!r:{width + 2}}: {masses[t]},')
    print('}')
    # Values are printed exactly as written in the ITP (repr of the float).
    for name, col in (('_M3_SIGMA', 0), ('_M3_EPS', 1)):
        print(f'{name} = [')
        print('    # ' + ' '.join(f'{t:>6}' for t in BEAD_TYPES))
        for a in BEAD_TYPES:
            row = ','.join(f'{pairs[(a, b)][col]!r:>6}' for b in BEAD_TYPES)
            print(f'    [{row}],  # {a}')
        print(']')


if __name__ == '__main__':
    main()
