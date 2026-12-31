"""Unit tests for the similarity-attribution tools (no trained model needed).

These pin down the properties the docs rely on:
- masking replaces regions with the neutral sentinel 128, never 0
- a residue owns row/col r of the upper triangle AND row/col N-1-r of the
  180-degree-rotated lower triangle, under pad, crop and resize preprocessing
- exact Shapley satisfies efficiency, symmetry and the null-player axiom
- permutation Shapley converges to the exact values
- channel_shapley's efficiency_residual is ~0 on a real (tiny) network
- baseline-corrected Grad x Input gives ~zero attribution to neutral pixels
- Grad-CAM weights the QUERY's activations, not the target's
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from proteogram.v2 import gradcam
from proteogram.v2.gradcam import (
    NEUTRAL_PIXEL_VALUE,
    GradCAM,
    ResidueGrid,
    _pad_to_size,
    configure_preprocessing,
)
from proteogram.v2.masking import (
    _TO_TENSOR,
    mask_channels,
    mask_pixels,
    mask_residues,
    residue_scores,
)
from proteogram.v2.shapley import (
    channel_shapley,
    exact_shapley,
    permutation_shapley,
    residue_shapley,
    residue_shapley_map,
)
from PIL import Image


N = 16        # model input grid (S) for fast tests
N_RES = 10    # residues in the synthetic protein; centre-padded to N


@pytest.fixture(autouse=True)
def pad_mode_grid():
    """Run every test on a pad-to-N grid and restore the global setting."""
    saved = dict(gradcam._PREPROCESS)
    configure_preprocessing(N, resize=False)
    yield
    gradcam._PREPROCESS.update(saved)


def _pair_labels(n):
    """Residue pair encoded at every pixel of an n x n proteogram.

    Built the way ProteogramV2.calculate_proteogram lays out the triangles:
    the upper triangle as computed, the lower one rotated by 180 degrees.
    Returns (a, b): two (n, n) int arrays of the residues at each pixel.
    """
    i, j = np.indices((n, n))
    upper = j >= i
    a = np.where(upper, i, np.rot90(np.where(upper, i, 0), 2))
    b = np.where(upper, j, np.rot90(np.where(upper, j, 0), 2))
    return a, b


def _owned_truth(n, residues):
    a, b = _pair_labels(n)
    r = np.asarray(list(residues))
    return np.isin(a, r) | np.isin(b, r)


def _synthetic_proteogram(n, seed=0):
    rng = np.random.default_rng(seed)
    real = rng.integers(0, 256, size=(n, n, 3), dtype=np.uint8)
    real[real == NEUTRAL_PIXEL_VALUE] = 0  # keep "real" pixels non-neutral
    return real


@pytest.fixture
def grid():
    return ResidueGrid.for_length(N_RES)


@pytest.fixture
def arr():
    """A model-input proteogram: N_RES real residues centre-padded to N."""
    return _pad_to_size(Image.fromarray(_synthetic_proteogram(N_RES)), N,
                        fill=NEUTRAL_PIXEL_VALUE)


@pytest.fixture
def net():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(4),
        nn.Flatten(),
        nn.Linear(64, 8),
    )
    return model.eval()


def _embed_tensor(a):
    return _TO_TENSOR(Image.fromarray(a)).unsqueeze(0).float()


# ---------------------------------------------------------------------------
# masking
# ---------------------------------------------------------------------------

def test_grid_pad_mode_geometry(grid):
    assert (grid.n_residues, grid.size, grid.offset, grid.scale) == (N_RES, N, 3, 1.0)
    assert grid.visible_residues().tolist() == list(range(N_RES))
    assert grid.line_residues().tolist() == [-1] * 3 + list(range(N_RES)) + [-1] * 3


def test_grid_for_image_reads_size(tmp_path):
    path = tmp_path / 'p.png'
    Image.fromarray(_synthetic_proteogram(N_RES)).save(path)
    assert ResidueGrid.for_image(str(path)) == ResidueGrid.for_length(N_RES)


@pytest.mark.parametrize('residues', [[0], [4], [N_RES - 1], [1, 7], []])
def test_pixel_mask_matches_triangle_layout_pad(grid, residues):
    """Residue r owns every pixel whose encoded pair contains r — including
    row/col N-1-r of the rotated lower triangle, not row/col r."""
    expected = np.zeros((N, N), dtype=bool)
    o = grid.offset
    expected[o:o + N_RES, o:o + N_RES] = _owned_truth(N_RES, residues)
    np.testing.assert_array_equal(grid.pixel_mask(residues), expected)


def test_pixel_mask_matches_triangle_layout_crop():
    """N > S: pad mode keeps the top-left S x S; the lower triangle still
    maps through N-1-i of the *full* chain."""
    n = N + 6
    g = ResidueGrid.for_length(n)
    assert g.offset == 0
    for r in (0, 3, n - 1, n - 4):
        np.testing.assert_array_equal(g.pixel_mask([r]),
                                      _owned_truth(n, [r])[:N, :N])
    # Residue n-1 is cropped from the upper triangle but visible in the lower.
    assert n - 1 in g.visible_residues()


def test_pixel_mask_matches_triangle_layout_resize():
    configure_preprocessing(N, resize=True)
    g = ResidueGrid.for_length(N // 2)              # 2 px per residue
    assert g.scale == 2.0
    for r in (0, 2, N // 2 - 1):
        truth = np.kron(_owned_truth(N // 2, [r]), np.ones((2, 2), dtype=bool))
        np.testing.assert_array_equal(g.pixel_mask([r]), truth.astype(bool))


def test_mask_residues_uses_neutral_and_copies(arr, grid):
    orig = arr.copy()
    out = mask_residues(arr, [2], grid)
    owned = grid.pixel_mask([2])
    assert (out[owned] == NEUTRAL_PIXEL_VALUE).all()
    np.testing.assert_array_equal(out[~owned], arr[~owned])
    np.testing.assert_array_equal(arr, orig)  # input untouched


def test_mask_residues_keep_is_complement(arr, grid):
    out = mask_residues(arr, [2], grid, keep=True)
    owned = grid.pixel_mask([2])
    np.testing.assert_array_equal(out[owned], arr[owned])
    assert (out[~owned] == NEUTRAL_PIXEL_VALUE).all()


def test_mask_residues_rejects_mismatched_grid(arr):
    configure_preprocessing(2 * N)
    with pytest.raises(ValueError):
        mask_residues(arr, [0], ResidueGrid.for_length(N_RES))


def test_mask_pixels(arr):
    out = mask_pixels(arr, [1 * N + 3])
    assert (out[1, 3] == NEUTRAL_PIXEL_VALUE).all()
    assert (out[3, 1] == arr[3, 1]).all()  # (j, i) not touched
    kept = mask_pixels(arr, [1 * N + 3], keep=True)
    np.testing.assert_array_equal(kept[1, 3], arr[1, 3])
    assert (kept[0, 0] == NEUTRAL_PIXEL_VALUE).all()


def test_mask_channels(arr):
    out = mask_channels(arr, [1])
    assert (out[:, :, 1] == NEUTRAL_PIXEL_VALUE).all()
    np.testing.assert_array_equal(out[:, :, 0], arr[:, :, 0])
    kept = mask_channels(arr, [1], keep=True)
    np.testing.assert_array_equal(kept[:, :, 1], arr[:, :, 1])
    assert (kept[:, :, [0, 2]] == NEUTRAL_PIXEL_VALUE).all()


@pytest.mark.parametrize('n_res,resize', [(N_RES, False), (N + 6, False),
                                           (N // 2, True), (N + 3, True)])
def test_residue_scores_is_mean_over_owned_pixels(n_res, resize):
    """The prefix-sum implementation equals the brute-force mask mean."""
    configure_preprocessing(N, resize=resize)
    g = ResidueGrid.for_length(n_res)
    attr = np.random.default_rng(3).normal(size=(N, N))
    expected = [attr[g.pixel_mask([r])].mean() if g.pixel_mask([r]).any() else 0.0
                for r in range(n_res)]
    np.testing.assert_allclose(residue_scores(attr, g), expected, atol=1e-12)


def test_residue_scores_sees_lower_triangle(grid):
    """A lower-triangle pixel is credited to the residues it encodes, not to
    its own row/column index (which the 180-degree rotation reverses)."""
    o, r, s = grid.offset, 1, 5
    attr = np.zeros((N, N))
    attr[o + N_RES - 1 - r, o + N_RES - 1 - s] = 1.0   # encodes pair (r, s)
    scores = residue_scores(attr, grid)
    assert np.flatnonzero(scores).tolist() == [r, s]


# ---------------------------------------------------------------------------
# Shapley estimators on games with known answers
# ---------------------------------------------------------------------------

def _additive_game(weights):
    return lambda S: float(sum(weights[i] for i in S))


def test_exact_shapley_additive_game():
    w = [0.3, -0.2, 0.9]
    np.testing.assert_allclose(exact_shapley(_additive_game(w), 3), w)


def test_exact_shapley_axioms_on_interaction_game():
    # v(S) = 1 if {0,1} subset of S; player 2 is a null player
    v = lambda S: 1.0 if {0, 1} <= S else 0.0
    phi = exact_shapley(v, 3)
    np.testing.assert_allclose(phi, [0.5, 0.5, 0.0])        # symmetry + null
    assert phi.sum() == pytest.approx(v(frozenset({0, 1, 2})) - v(frozenset()))


def test_permutation_shapley_converges_to_exact():
    v = lambda S: float(len(S) ** 2 + (2 in S))
    exact = exact_shapley(v, 4)
    approx = permutation_shapley(v, 4, n_permutations=4000,
                                 rng=np.random.default_rng(0))
    np.testing.assert_allclose(approx, exact, atol=0.1)


def test_permutation_shapley_efficiency_holds_per_sample():
    v = lambda S: float(np.sin(len(S)) + 0.1 * sum(S))
    phi = permutation_shapley(v, 5, n_permutations=3,
                              rng=np.random.default_rng(1))
    assert phi.sum() == pytest.approx(v(frozenset(range(5))) - v(frozenset()))


# ---------------------------------------------------------------------------
# Shapley on a real (tiny) network
# ---------------------------------------------------------------------------

def test_channel_shapley_efficiency(net, arr):
    target = np.roll(arr, 1, axis=0)
    with torch.no_grad():
        t_emb = net(_embed_tensor(target))
    res = channel_shapley(net, torch.device('cpu'), arr, t_emb)
    assert abs(res['efficiency_residual']) < 1e-6
    assert res['shap_sum'] == pytest.approx(res['explained_delta'], abs=1e-6)


def test_residue_shapley_one_value_per_residue_and_efficient(net, arr, grid):
    with torch.no_grad():
        t_emb = net(_embed_tensor(np.roll(arr, 1, axis=0)))
        f_full = torch.nn.functional.cosine_similarity(
            net(_embed_tensor(arr)), t_emb).item()
        f_none = torch.nn.functional.cosine_similarity(
            net(_embed_tensor(mask_residues(arr, [], grid, keep=True))),
            t_emb).item()
    phi = residue_shapley(net, torch.device('cpu'), arr, t_emb, grid,
                          n_permutations=2, rng=np.random.default_rng(0))
    assert phi.shape == (N_RES,)
    assert np.abs(phi).sum() > 0
    assert phi.sum() == pytest.approx(f_full - f_none, abs=1e-5)


def test_residue_shapley_map_follows_triangles(grid):
    phi = np.arange(N_RES, dtype=float)
    m = residue_shapley_map(phi, grid)
    a, b = _pair_labels(N_RES)
    o = grid.offset
    np.testing.assert_allclose(m[o:o + N_RES, o:o + N_RES], (phi[a] + phi[b]) / 2)
    assert (m[:o] == 0).all() and (m[:, :o] == 0).all()


# ---------------------------------------------------------------------------
# Grad x Input baseline correction
# ---------------------------------------------------------------------------

def test_decomposed_attribution_zero_on_neutral_pixels(net, arr):
    gc = GradCAM(net, device='cpu')
    q = _embed_tensor(arr)
    t = _embed_tensor(np.roll(arr, 1, axis=1))
    attr_display, attr_raw, cos = gc.compute_decomposed(q, t)

    assert attr_raw.shape == (3, N, N)
    assert -1.0 <= cos <= 1.0
    neutral = (arr == NEUTRAL_PIXEL_VALUE).transpose(2, 0, 1)
    assert attr_raw[neutral].max() < 1e-6
    assert attr_raw[~neutral].max() > 1e-4
    # display copy is per-channel min-max scaled to [0, 1]
    for k in range(3):
        assert attr_display[k].min() == pytest.approx(0.0)
        assert attr_display[k].max() == pytest.approx(1.0)


def test_gradcam_compute_shape_and_range(net, arr):
    gc = GradCAM(net, device='cpu')
    cam = gc.compute(_embed_tensor(arr), _embed_tensor(arr[::-1].copy()))
    assert cam.shape == (N, N)
    assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6


def test_gradcam_uses_query_activations_not_target(arr):
    """Regression: embedding the target must not overwrite the query's
    activations captured by the forward hook."""
    torch.manual_seed(0)
    block = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    model = nn.Sequential(block, head).eval()
    q = _embed_tensor(arr)
    t = _embed_tensor(np.roll(arr, 3, axis=0))

    # Reference Grad-CAM built by hand from the query's own activations.
    acts = block(q)
    acts.retain_grad()
    with torch.no_grad():
        t_feat = model(t)
    ref_cos = (F.normalize(head(acts), dim=1) * F.normalize(t_feat, dim=1)).sum()
    ref_cos.backward()
    cam = F.relu((acts.grad.mean(dim=(2, 3), keepdim=True)
                  * acts.detach()).sum(dim=1))
    expected = ((cam - cam.min()) / (cam.max() - cam.min())).squeeze().numpy()

    heatmap, cos = GradCAM(model, device='cpu')._compute(q, t)
    np.testing.assert_allclose(heatmap, expected, atol=1e-5)
    assert cos == pytest.approx(float(ref_cos), abs=1e-6)
    np.testing.assert_array_equal(GradCAM(model, device='cpu').compute(q, t),
                                  heatmap)


# ---------------------------------------------------------------------------
# Faithfulness script: region ordering
# ---------------------------------------------------------------------------

def test_ordered_regions_cover_protein_only(grid):
    from validate_attribution_faithfulness import ordered_regions
    rng = np.random.default_rng(0)

    rand_res = ordered_regions(None, 'residue', rng, grid)
    assert sorted(rand_res) == list(range(N_RES))

    rand_px = ordered_regions(None, 'pixel', rng, grid)
    assert sorted(rand_px) == np.flatnonzero(grid.region).tolist()

    attr = np.random.default_rng(1).normal(size=(N, N))
    by_res = ordered_regions(attr, 'residue', rng, grid)
    scores = residue_scores(attr, grid)
    assert by_res == list(np.argsort(-scores, kind='stable'))

    by_px = ordered_regions(attr, 'pixel', rng, grid)
    assert attr.ravel()[by_px[0]] == attr[grid.region].max()
    assert len(by_px) == N_RES * N_RES


# ---------------------------------------------------------------------------
# Explain scripts: proteogram lookup and config defaults
# ---------------------------------------------------------------------------

def test_find_proteogram_png_and_jpg(tmp_path):
    from explain_energy_channels import find_proteogram
    from proteogram.common import index_proteogram_images
    for name in ('d1abca_.png', 'D2BCDA_.jpg', 'd3cdea_.jpg', 'd3cdea_.png'):
        (tmp_path / name).write_bytes(b'')
    idx = index_proteogram_images(str(tmp_path))
    assert find_proteogram('d1abca_', idx).endswith('d1abca_.png')
    assert find_proteogram('d2bcda_', idx).endswith('D2BCDA_.jpg')
    assert find_proteogram('d3cdea_', idx).endswith('d3cdea_.png')   # png wins
    with pytest.raises(FileNotFoundError):
        find_proteogram('missing', idx)


def test_fill_from_config_cli_overrides(tmp_path):
    import argparse
    from explain_energy_channels import CONFIG_DEFAULTS, fill_from_config
    cfg = tmp_path / 'config.yml'
    cfg.write_text("model_file: from_config.pt\n"
                   "proteograms_for_sim_dir: /cfg/proteograms\n")
    parser = argparse.ArgumentParser()
    args = argparse.Namespace(config=str(cfg), model_file='cli.pt',
                              proteograms_dir=None, usalign_results=None)
    fill_from_config(args, parser, CONFIG_DEFAULTS)
    assert args.model_file == 'cli.pt'
    assert args.proteograms_dir == '/cfg/proteograms'
    assert args.usalign_results is None


def test_load_embeddings_remaps_device(tmp_path):
    """Plain-pickled embeddings are restored on map_location, not on the
    device they were saved from (GPU-made embeddings on a CPU machine)."""
    import pickle
    from proteogram.common import load_embeddings
    data = {'d1abca_.png': torch.arange(4.0).view(1, 4)}
    path = tmp_path / 'emb.pkl'
    with open(path, 'wb') as fh:
        pickle.dump(data, fh)

    loaded = load_embeddings(str(path), map_location='cpu')
    torch.testing.assert_close(loaded['d1abca_.png'], data['d1abca_.png'])
    # 'meta' stands in for "a device other than the one it was saved on".
    meta = load_embeddings(str(path), map_location='meta')
    assert meta['d1abca_.png'].device.type == 'meta'
