"""Rewrite the two blue channels of existing Proteograms with the current
hydrophobicity encoding, copying the four MD energy channels unchanged.

create_v2_proteograms.py now writes the hydrophobicity difference (upper B) and
mean (lower B) itself. This script brings images made before that change (blue
channels = MD distance and the old |h| difference) up to date without rerunning
the MD simulations: it computes the blue channels with the same function the
package uses (proteogram.v2.proteogram.hydrophobicity_pair_maps, via
ProteogramV2.calc_hydrophobicity_maps), so a patched image is identical to one
generated from scratch.

Every image is matched to its structure file (same basename) in --pdb_dir.
Images whose size doesn't match the structure's residue count are skipped and
listed in patch_hydro_skipped.tsv; settings and counts go to
patch_hydro_info.json (both next to --out_dir).

Run from scripts/v2, e.g.:
    python patch_hydro_channels.py --src_dir <archive>/proteograms_v2 --limit 20
    python patch_hydro_channels.py --src_dir <archive>/proteograms_v2 --workers 8
"""

import argparse
import glob
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from Bio.PDB.PDBParser import PDBConstructionWarning
from PIL import Image

from proteogram.v2.proteogram import CONTACT_FLOOR, HYDRO_MAX, HYDRO_MIN, ProteogramV2

warnings.filterwarnings('ignore', category=PDBConstructionWarning)

DATA = '../data/cdhits_protein_lists/scope2.08_all_40_pdb_filtered_cg'
PDB_EXTS = ('.ent', '.pdb', '.cif', '.mmcif')


def patch_one(task):
    png, pdb_file, out_png = task
    name = os.path.basename(png)
    try:
        if pdb_file is None:
            return name, 'skip', 'no structure file'
        p = ProteogramV2(pdb_file, output_dir=None, chain_id=None)
        im = Image.open(png)
        img = np.array(im.convert('RGBA') if im.mode != 'RGBA' else im)
        n = img.shape[0]
        if not (len(p.sequence) == n == img.shape[1]):
            return name, 'skip', f'size mismatch: image {img.shape[:2]}, sequence {len(p.sequence)}'
        diff, mean = p.calc_hydrophobicity_maps()
        out = img.copy()
        # Same placement as calculate_proteogram: upper triangle as is, lower
        # triangle rotated 180 degrees. Both maps are 0 on and below the diagonal.
        out[:, :, 2] = diff + np.rot90(mean, 2)
        Image.fromarray(out, 'RGBA').save(out_png)
        return name, 'ok', ''
    except Exception as e:  # noqa: BLE001 - report and keep going
        return name, 'skip', f'{type(e).__name__}: {e}'


def index_structures(pdb_dir):
    idx = {}
    for f in glob.glob(os.path.join(pdb_dir, '**', '*'), recursive=True):
        if os.path.isfile(f):
            b = os.path.basename(f)
            for ext in PDB_EXTS:
                if b.endswith(ext):
                    idx.setdefault(b[:-len(ext)], f)
                    break
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src_dir', required=True, help='existing Proteograms (MD channels are copied from these)')
    ap.add_argument('--out_dir', default=f'{DATA}/proteograms_v2', help='default: %(default)s')
    ap.add_argument('--pdb_dir', default='../data/pdbstyle-2.08', help='default: %(default)s')
    ap.add_argument('--ids', help='optional list file of ids (one per line) to patch')
    ap.add_argument('--limit', type=int, default=0, help='patch only the first N images (testing)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--overwrite', action='store_true', help='redo images already in --out_dir')
    args = ap.parse_args()

    if os.path.abspath(args.out_dir) == os.path.abspath(args.src_dir):
        sys.exit('--out_dir must differ from --src_dir; the originals are never overwritten.')
    pngs = sorted(f for f in glob.glob(os.path.join(args.src_dir, '*.png'))
                  if not f.endswith('_energy.png'))
    if args.ids:
        want = {l.strip().split('.')[0] for l in open(args.ids) if l.strip()}
        pngs = [f for f in pngs if os.path.basename(f)[:-4] in want]
    if args.limit:
        pngs = pngs[:args.limit]
    if not pngs:
        sys.exit(f'No PNGs found in {args.src_dir}.')
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    print(f'Indexing structures in {args.pdb_dir} ...', flush=True)
    idx = index_structures(args.pdb_dir)
    print(f'  {len(idx)} structure files ({time.time() - t0:.0f}s)', flush=True)

    tasks, n_exist = [], 0
    for f in pngs:
        name = os.path.basename(f)
        out_png = os.path.join(args.out_dir, name)
        if not args.overwrite and os.path.exists(out_png):
            n_exist += 1
            continue
        tasks.append((f, idx.get(name[:-4]), out_png))
    print(f'{len(tasks)} images to patch'
          + (f', {n_exist} already done (use --overwrite to redo)' if n_exist else ''), flush=True)

    results = []
    if args.workers > 1:
        with Pool(args.workers) as pool:
            it = pool.imap_unordered(patch_one, tasks, chunksize=16)
            for i, r in enumerate(it, 1):
                results.append(r)
                if i % 500 == 0 or i == len(tasks):
                    print(f'  {i}/{len(tasks)}', flush=True)
    else:
        results = [patch_one(t) for t in tasks]

    skipped = sorted((n, m) for n, s, m in results if s == 'skip')
    n_ok = sum(1 for _, s, _ in results if s == 'ok')
    root = os.path.dirname(os.path.normpath(args.out_dir))
    with open(os.path.join(root, 'patch_hydro_skipped.tsv'), 'w') as fh:
        fh.write('image\treason\n')
        fh.writelines(f'{n}\t{m}\n' for n, m in skipped)
    info = dict(vars(args), n_patched=n_ok, n_skipped=len(skipped), n_already_done=n_exist,
                h_min=HYDRO_MIN, h_max=HYDRO_MAX, floor=CONTACT_FLOOR,
                seconds=round(time.time() - t0, 1))
    with open(os.path.join(root, 'patch_hydro_info.json'), 'w') as fh:
        json.dump(info, fh, indent=2)
    print(f'\nPatched {n_ok}, skipped {len(skipped)} (see {root}/patch_hydro_skipped.tsv). '
          f'Images in {args.out_dir}')


if __name__ == '__main__':
    main()
