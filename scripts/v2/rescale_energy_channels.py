"""Rewrite the four energy channels of existing Proteograms from their raw
energy matrices, with a chosen energy scaling, without rerunning MD.

Needs the .npz files written by create_v2_proteograms.py --save_raw_energies
(one <name>.npz per <name>.png). The red and green channels (the energies) are
rebuilt with proteogram.v2.proteogram.scale_energy_maps and stack_proteogram's
layout; the blue channels (hydrophobicity) and alpha are copied unchanged. So
--scheme p99 reproduces the images of the MD run exactly, which makes it the
control for the other schemes.

Every scheme works on the magnitude m = |E| of each residue pair's energy
(attractive energies are <= 0) and maps it to a pixel value 0-255, with 0 = no
interaction. They differ in what a pixel value means:

    p99     Per image (the current images). Each map is clipped at the 99th
            percentile of its own non-zero values and min-max scaled, so 255 =
            "among this protein's strongest pairs". The same energy gets
            different pixel values in different proteins.
    fixed   One linear scale for all proteins: pixel = 255 * min(m, clip) / clip.
            The same energy gets the same pixel value in every protein. Being
            linear, it leaves weak contacts dark (the typical vdW-attractive
            pair is far below clip), and pairs weaker than clip / 510 round to 0,
            the same as no interaction.
    asinh   One scale for all proteins, compressed:
            pixel = 255 * asinh(min(m, clip) / scale) / asinh(clip / scale).
            asinh(x) is about x for x < 1 and about ln(2x) for x > 1, so
            magnitudes below `scale` (the typical pair) are spread linearly over
            more pixel values and stronger ones are compressed logarithmically.
            Weak contacts stay visible and still comparable across proteins.

Per channel, clip is the magnitude drawn at 255 (anything stronger is cut) and
scale is where asinh turns from linear to logarithmic. 'fixed' and 'asinh' need
these constants: fit them on the training proteins with --fit_list (clip = the
--clip_pct (99.9) percentile and scale = the --scale_pct (50, the median)
percentile of the non-zero magnitudes pooled over those proteins), or reuse a
file with --constants. The
constants are written to <out_dir>/energy_scaling.json; the trainer copies that
file into the checkpoint meta, and query_similar_proteins.py scales new query
Proteograms with it.

Run from scripts/v2, e.g.:
    python rescale_energy_channels.py --src_dir $DATA/proteograms_v2 \\
        --out_dir $DATA/proteograms_v2_asinh --scheme asinh \\
        --fit_list $TRAIN_LIST --workers 8
    python rescale_energy_channels.py --src_dir $DATA/proteograms_v2 \\
        --out_dir $DATA/proteograms_v2_p99 --scheme p99 --workers 8
"""

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

from proteogram.v2.proteogram import (ENERGY_SCALING_FILE, ENERGY_SCHEMES, PER_IMAGE_SCHEMES,
                                      fit_energy_scaling, load_raw_energies, scale_energy_maps)

_SCALING = None  # set in each worker by _init


def _init(scaling):
    global _SCALING
    _SCALING = scaling


def rescale_one(task):
    png, npz, out_png = task
    name = os.path.basename(png)
    try:
        if not os.path.isfile(npz):
            return name, 'skip', 'no .npz'
        raw, seq, method = load_raw_energies(npz)
        im = Image.open(png)
        img = np.array(im.convert('RGBA') if im.mode != 'RGBA' else im)
        n = img.shape[0]
        if not (raw['vdw_att'].shape == (n, n) == img.shape[:2] and len(seq) == n):
            return name, 'skip', (f'size mismatch: image {img.shape[:2]}, '
                                  f'energies {raw["vdw_att"].shape}, sequence {len(seq)}')
        maps, errors = scale_energy_maps(raw, _SCALING, cg_method=method)
        if errors:
            return name, 'skip', f'scaling failed: {errors}'
        out = img.copy()
        # Same placement as stack_proteogram: upper triangle as is, lower
        # triangle rotated 180 degrees.
        out[:, :, 0] = maps['vdw_att'] + np.rot90(maps['es_att'], 2)
        out[:, :, 1] = maps['vdw_rep'] + np.rot90(maps['es_rep'], 2)
        Image.fromarray(out, 'RGBA').save(out_png)
        return name, 'ok', ''
    except Exception as e:  # noqa: BLE001 - report and keep going
        return name, 'skip', f'{type(e).__name__}: {e}'


def read_ids(path):
    return {os.path.splitext(l.strip())[0] for l in open(path) if l.strip()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src_dir', required=True, help='Proteograms (PNG) from the MD run')
    ap.add_argument('--npz_dir', default=None, help='raw energy .npz files (default: --src_dir)')
    ap.add_argument('--out_dir', required=True, help='rescaled Proteograms (must differ from --src_dir)')
    ap.add_argument('--scheme', choices=ENERGY_SCHEMES, required=True)
    ap.add_argument('--fit_list', help="'fixed'/'asinh': ids (one per line) to fit the constants on; "
                                       'use the training list only')
    ap.add_argument('--constants', help="'fixed'/'asinh': reuse an energy_scaling.json instead of fitting")
    ap.add_argument('--clip_pct', type=float, default=99.9,
                    help='percentile of pooled non-zero magnitudes mapped to 255 (default: %(default)s)')
    ap.add_argument('--scale_pct', type=float, default=50.0,
                    help="'asinh': percentile used as the linear-to-log scale (default: %(default)s)")
    ap.add_argument('--max_values_per_protein', type=int, default=20000,
                    help='values drawn per protein when fitting (default: %(default)s)')
    ap.add_argument('--ids', help='optional list file of ids to rescale (default: all images)')
    ap.add_argument('--limit', type=int, default=0, help='rescale only the first N images (testing)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--overwrite', action='store_true', help='redo images already in --out_dir')
    args = ap.parse_args()

    npz_dir = args.npz_dir or args.src_dir
    if os.path.abspath(args.out_dir) == os.path.abspath(args.src_dir):
        sys.exit('--out_dir must differ from --src_dir; the originals are never overwritten.')
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    # ---- Constants ----
    scaling_path = os.path.join(args.out_dir, ENERGY_SCALING_FILE)
    if args.scheme in PER_IMAGE_SCHEMES:
        if args.fit_list or args.constants:
            sys.exit(f'--scheme {args.scheme} is per image; it takes no --fit_list/--constants.')
        scaling = {'scheme': args.scheme}
    elif args.constants:
        with open(args.constants) as fh:
            scaling = json.load(fh)
        if scaling.get('scheme') != args.scheme:
            sys.exit(f"{args.constants} is for scheme {scaling.get('scheme')!r}, not {args.scheme!r}.")
    elif args.fit_list:
        fit_ids = sorted(read_ids(args.fit_list))
        files = [os.path.join(npz_dir, f'{i}.npz') for i in fit_ids]
        missing = [f for f in files if not os.path.isfile(f)]
        files = [f for f in files if os.path.isfile(f)]
        print(f'Fitting {args.scheme} constants on {len(files)} proteins from {args.fit_list}'
              + (f' ({len(missing)} without .npz, ignored)' if missing else ''), flush=True)
        scaling = fit_energy_scaling(files, args.scheme, clip_pct=args.clip_pct,
                                     scale_pct=args.scale_pct,
                                     max_values_per_protein=args.max_values_per_protein)
        scaling['fit']['fit_list'] = os.path.abspath(args.fit_list)
        scaling['fit']['n_missing'] = len(missing)
    else:
        sys.exit(f'--scheme {args.scheme} needs --fit_list (training ids) or --constants.')
    if os.path.isfile(scaling_path) and not args.overwrite:
        with open(scaling_path) as fh:
            if json.load(fh) != scaling:
                sys.exit(f'{scaling_path} exists with different constants; use --overwrite '
                         f'(redoes every image) or a new --out_dir.')
    with open(scaling_path, 'w') as fh:
        json.dump(scaling, fh, indent=2)
    for k, c in scaling.get('channels', {}).items():
        print(f'  {k:8s} clip {c["clip"]:.4g}' + (f'  scale {c["scale"]:.4g}' if 'scale' in c else ''))
    print(f'Constants written to {scaling_path}', flush=True)

    # ---- Images ----
    pngs = sorted(f for f in glob.glob(os.path.join(args.src_dir, '*.png'))
                  if not f.endswith('_energy.png'))
    if args.ids:
        want = read_ids(args.ids)
        pngs = [f for f in pngs if os.path.basename(f)[:-4] in want]
    if args.limit:
        pngs = pngs[:args.limit]
    if not pngs:
        sys.exit(f'No PNGs found in {args.src_dir}.')
    tasks, n_exist = [], 0
    for f in pngs:
        name = os.path.basename(f)
        out_png = os.path.join(args.out_dir, name)
        if not args.overwrite and os.path.exists(out_png):
            n_exist += 1
            continue
        tasks.append((f, os.path.join(npz_dir, name[:-4] + '.npz'), out_png))
    print(f'{len(tasks)} images to rescale'
          + (f', {n_exist} already done (use --overwrite to redo)' if n_exist else ''), flush=True)

    if args.workers > 1:
        results = []
        with Pool(args.workers, initializer=_init, initargs=(scaling,)) as pool:
            for i, r in enumerate(pool.imap_unordered(rescale_one, tasks, chunksize=16), 1):
                results.append(r)
                if i % 500 == 0 or i == len(tasks):
                    print(f'  {i}/{len(tasks)}', flush=True)
    else:
        _init(scaling)
        results = [rescale_one(t) for t in tasks]

    skipped = sorted((n, m) for n, s, m in results if s == 'skip')
    n_ok = sum(1 for _, s, _ in results if s == 'ok')
    root = os.path.dirname(os.path.normpath(args.out_dir))
    tag = os.path.basename(os.path.normpath(args.out_dir))
    with open(os.path.join(root, f'rescale_energy_{tag}_skipped.tsv'), 'w') as fh:
        fh.write('image\treason\n')
        fh.writelines(f'{n}\t{m}\n' for n, m in skipped)
    info = dict(vars(args), n_rescaled=n_ok, n_skipped=len(skipped), n_already_done=n_exist,
                seconds=round(time.time() - t0, 1))
    with open(os.path.join(root, f'rescale_energy_{tag}_info.json'), 'w') as fh:
        json.dump(info, fh, indent=2)
    print(f'\nRescaled {n_ok}, skipped {len(skipped)} '
          f'(see {root}/rescale_energy_{tag}_skipped.tsv). Images in {args.out_dir}')


if __name__ == '__main__':
    main()
