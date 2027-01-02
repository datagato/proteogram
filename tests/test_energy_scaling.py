"""Energy-channel scaling: the per-image default is unchanged, the fixed
schemes put every image on one scale, and a Proteogram rebuilt from its raw
energies (rescale_energy_channels.py) is identical to the one from the MD run."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from proteogram.v2.proteogram import (ENERGY_CHANNELS, ENERGY_SCALING_FILE, ProteogramV2,
                                      fit_energy_scaling, load_raw_energies, read_energy_scaling,
                                      save_raw_energies, scale_energy_map, scale_energy_maps,
                                      stack_proteogram)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fake_raw(n, seed):
    """Upper-triangle energies like the Martini model's: sparse, heavy-tailed,
    attractive <= 0, repulsive >= 0."""
    rng = np.random.default_rng(seed)
    raw = {}
    for k in ENERGY_CHANNELS:
        m = rng.lognormal(0, 1.5, (n, n)) * (rng.random((n, n)) < 0.3)
        m = np.triu(m, 1)
        raw[k] = -m if k.endswith('_att') else m
    return raw


def hydro(n, seed):
    rng = np.random.default_rng(seed)
    d = np.triu(rng.integers(64, 256, (n, n)), 1).astype(np.uint8)
    m = np.triu(rng.integers(64, 256, (n, n)), 1).astype(np.uint8)
    return d, m


def test_default_matches_old_per_image_scaling():
    raw = fake_raw(40, 0)
    maps, errors = scale_energy_maps(raw, None, cg_method='martini')
    assert not errors
    for k in ENERGY_CHANNELS:
        a = np.asarray(raw[k], dtype=np.float32).astype(np.float64)
        old, _ = ProteogramV2.normalize_map(np.abs(a) if k.endswith('_att') else a, percentile=99)
        assert np.array_equal(maps[k], old)


def test_fixed_scale_is_shared_across_images():
    # The same energy gets the same pixel value in a protein whose strongest
    # contact is 10x larger; per-image scaling would not do that.
    a = np.array([[0, 1.0, 2.0], [0, 0, 0], [0, 0, 0]])
    b = a.copy()
    b[0, 2] = 20.0
    for scheme, kw in [('fixed', dict(clip=4.0)), ('asinh', dict(clip=4.0, scale=0.5))]:
        ma, _ = scale_energy_map(a, scheme, **kw)
        mb, _ = scale_energy_map(b, scheme, **kw)
        assert ma[0, 1] == mb[0, 1] > 0
        assert mb[0, 2] == 255 and ma[0, 0] == 0
    pa, _ = scale_energy_map(a, 'p99')
    pb, _ = scale_energy_map(b, 'p99')
    assert pa[0, 1] != pb[0, 1]


def test_asinh_lifts_weak_contacts():
    v = np.array([[0, 0.1, 1.0, 100.0]])
    lin, _ = scale_energy_map(v, 'fixed', clip=100.0)
    ash, _ = scale_energy_map(v, 'asinh', clip=100.0, scale=1.0)
    assert ash[0, 1] > lin[0, 1] and ash[0, 2] > lin[0, 2]
    assert ash[0, 3] == lin[0, 3] == 255 and ash[0, 0] == 0


def test_bad_constants_are_reported_not_raised():
    m, err = scale_energy_map(np.ones((3, 3)), 'asinh', clip=1.0, scale=None)
    assert err and not m.any()
    with pytest.raises(ValueError):
        scale_energy_maps(fake_raw(5, 0), {'scheme': 'asinh', 'channels': {}})


def test_fit_uses_percentiles(tmp_path):
    files = []
    for i in range(3):
        f = tmp_path / f'p{i}.npz'
        save_raw_energies(f, fake_raw(30, i), 'A' * 30, 'martini')
        files.append(f)
    s = fit_energy_scaling(files, 'asinh', clip_pct=99.0, scale_pct=50.0)
    assert s['scheme'] == 'asinh' and s['fit']['n_proteins'] == 3
    for k in ENERGY_CHANNELS:
        c = s['channels'][k]
        assert 0 < c['scale'] < c['clip']
    json.dumps(s)  # serializable for energy_scaling.json and the checkpoint meta


def test_rescale_script_reproduces_md_image(tmp_path):
    """p99 from the .npz equals the image calculate_proteogram would write, and
    asinh changes only the energy channels."""
    src, n = tmp_path / 'src', 35
    src.mkdir()
    raw = fake_raw(n, 7)
    d, m = hydro(n, 7)
    maps, _ = scale_energy_maps(raw, None, cg_method='martini')
    img = stack_proteogram(maps, d, m)
    import matplotlib
    matplotlib.use('agg')
    import matplotlib.pyplot as plt
    plt.imsave(src / 'd1abca_.png', img)  # as create_v2_proteograms.py does
    save_raw_energies(src / 'd1abca_.npz', raw, 'A' * n, 'martini')
    raw2, seq, method = load_raw_energies(src / 'd1abca_.npz')
    assert method == 'martini' and seq == 'A' * n
    (tmp_path / 'train.lst').write_text('d1abca_\n')

    script = os.path.join(REPO, 'scripts', 'v2', 'rescale_energy_channels.py')
    env = dict(os.environ, PYTHONPATH=REPO)
    for scheme, extra in [('p99', []), ('asinh', ['--fit_list', str(tmp_path / 'train.lst')])]:
        out = tmp_path / scheme
        subprocess.run([sys.executable, script, '--src_dir', str(src), '--out_dir', str(out),
                        '--scheme', scheme, *extra], check=True, env=env, capture_output=True)
        new = np.array(Image.open(out / 'd1abca_.png'))
        orig = np.array(Image.open(src / 'd1abca_.png'))
        assert np.array_equal(new[..., 2:], orig[..., 2:])  # hydrophobicity + alpha copied
        if scheme == 'p99':
            assert np.array_equal(new, orig)
        else:
            assert not np.array_equal(new[..., :2], orig[..., :2])
        assert read_energy_scaling(str(out))['scheme'] == scheme
        assert os.path.isfile(out / ENERGY_SCALING_FILE)
