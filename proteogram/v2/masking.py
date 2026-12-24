"""Neutral-value masking helpers shared by the attribution tools.

Several explainability methods in this package work by removing information
from a proteogram and measuring what happens to the similarity score:

- ``shapley.py``   forms coalitions by masking everything outside the coalition
- ``scripts/v2/validate_attribution_faithfulness.py`` builds deletion and
  insertion curves by masking progressively larger region sets

They all need the same notion of "remove this region", so it lives here once.

What "removed" means
--------------------
Regions are replaced with :data:`~proteogram.v2.gradcam.NEUTRAL_PIXEL_VALUE`
(128), the same sentinel used as the pad fill in ``gradcam._pad_to_size`` and
written for structural zeros by ``normalisation.ZERO_FILL_VALUE``.  Using the
sentinel rather than 0 matters: 0 is a meaningful (very low) energy, whereas
128 is what the pipeline already writes where there is genuinely nothing.

Which pixels belong to a residue
--------------------------------
A proteogram pixel encodes the interaction of two residues, but the two
triangles are laid out differently: the upper triangle holds residue pair
(i, j) at pixel (i, j), while the lower triangle is rotated by 180° and holds
pair (N−1−i, N−1−j) there.  "Masking residue r" therefore means row/column r
of the upper triangle *and* row/column N−1−r of the lower triangle, shifted
and scaled by the pad/resize preprocessing.  :class:`ResidueGrid` owns that
geometry, so every residue-level helper here takes one.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from .gradcam import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NEUTRAL_PIXEL_VALUE,
    ResidueGrid,
    _pad_to_size,
    load_model_input_array,
)


_TO_TENSOR = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
])


# ---------------------------------------------------------------------------
# Loading and embedding
# ---------------------------------------------------------------------------

def load_padded_array(path: str, size: Optional[int] = None) -> np.ndarray:
    """Load a proteogram as the ``uint8`` array the model sees.

    Args:
        path: Path to the proteogram image.
        size: Force pad-to-``size``.  ``None`` (default) uses the active
              preprocessing from ``gradcam.configure_preprocessing``, so this
              stays identical to what the gradient methods are computed on.

    Returns:
        ``uint8`` array of shape ``(S, S, 3)``.
    """
    if size is not None:
        return _pad_to_size(Image.open(path), target=size)
    return load_model_input_array(path)


def embed_array(embed_net, arr: np.ndarray, device) -> torch.Tensor:
    """Embed a ``uint8`` ``(H, W, 3)`` proteogram array.

    Args:
        embed_net: Embedding network (classification head removed), in eval mode.
        arr:       ``uint8`` proteogram array.
        device:    Torch device.

    Returns:
        Embedding tensor of shape ``(1, d)``.
    """
    tensor = _TO_TENSOR(Image.fromarray(arr)).unsqueeze(0).to(device).float()
    with torch.no_grad():
        return embed_net(tensor)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two ``(1, d)`` embedding tensors."""
    return float(torch.nn.functional.cosine_similarity(a, b, dim=1).item())


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------

def neutral_like(arr: np.ndarray) -> np.ndarray:
    """Return an all-neutral array with the same shape/dtype as ``arr``."""
    return np.full_like(arr, NEUTRAL_PIXEL_VALUE)


def mask_residues(arr: np.ndarray, residues: Iterable[int], grid: ResidueGrid,
                  keep: bool = False) -> np.ndarray:
    """Mask (or keep only) whole residues — every pixel they own.

    Residue r owns row/column r of the upper triangle and row/column N−1−r of
    the lower triangle (see :class:`ResidueGrid`).

    Args:
        arr:      ``uint8`` proteogram ``(S, S, 3)`` as the model sees it.
        residues: Residue indices (0 … N−1) to act on.
        grid:     Geometry of ``arr``, e.g. ``ResidueGrid.for_image(path)``.
        keep:     If ``False`` (deletion), the listed residues are set to the
                  neutral value.  If ``True`` (insertion), everything *except*
                  the listed residues is neutral.

    Returns:
        A new ``uint8`` array; ``arr`` is not modified.
    """
    if arr.shape[:2] != (grid.size, grid.size):
        raise ValueError(f'array is {arr.shape[:2]} but grid is '
                         f'{grid.size}x{grid.size}')
    owned = grid.pixel_mask(residues)
    if keep:
        out = neutral_like(arr)
        out[owned] = arr[owned]
        return out
    out = arr.copy()
    out[owned] = NEUTRAL_PIXEL_VALUE
    return out


def mask_pixels(arr: np.ndarray, flat_indices: Sequence[int],
                keep: bool = False) -> np.ndarray:
    """Mask (or keep only) individual pixels, given flat ``i * W + j`` indices."""
    n = arr.shape[0]
    idx = np.asarray(list(flat_indices), dtype=np.int64)
    if keep:
        out = neutral_like(arr)
        if idx.size:
            out[idx // n, idx % n, :] = arr[idx // n, idx % n, :]
        return out

    out = arr.copy()
    if idx.size:
        out[idx // n, idx % n, :] = NEUTRAL_PIXEL_VALUE
    return out


def mask_channels(arr: np.ndarray, channels: Iterable[int],
                  keep: bool = False) -> np.ndarray:
    """Mask (or keep only) whole colour channels.

    Args:
        arr:      ``uint8`` proteogram ``(H, W, 3)``.
        channels: Channel indices to act on.
        keep:     If ``False``, the listed channels become neutral.  If
                  ``True``, every channel *except* those listed becomes neutral.

    Returns:
        A new ``uint8`` array.
    """
    channels = set(int(c) for c in channels)
    out = arr.copy()
    for k in range(arr.shape[2]):
        drop = (k not in channels) if keep else (k in channels)
        if drop:
            out[:, :, k] = NEUTRAL_PIXEL_VALUE
    return out


def apply_mask(arr: np.ndarray, regions, granularity: str,
               keep: bool = False,
               grid: Optional[ResidueGrid] = None) -> np.ndarray:
    """Dispatch to :func:`mask_residues` or :func:`mask_pixels`.

    Args:
        arr:         ``uint8`` proteogram ``(H, W, 3)``.
        regions:     Residue indices or flat pixel indices.
        granularity: ``"residue"`` or ``"pixel"``.
        keep:        Deletion (``False``) or insertion (``True``) semantics.
        grid:        Required for ``"residue"`` granularity.
    """
    if granularity == 'residue':
        if grid is None:
            raise ValueError('residue granularity needs the ResidueGrid')
        return mask_residues(arr, regions, grid, keep=keep)
    return mask_pixels(arr, regions, keep=keep)


def residue_scores(attr_map: np.ndarray, grid: ResidueGrid) -> np.ndarray:
    """Collapse an ``(S, S)`` pixel attribution map to one score per residue.

    A residue's score is the mean attribution over the pixels it owns
    (:meth:`ResidueGrid.pixel_mask`): row/column r of the upper triangle plus
    row/column N−1−r of the lower triangle, padding excluded.

    Computed for all residues at once from 2-D prefix sums, by
    inclusion–exclusion on each triangle (row ∪ column = row + column − the
    span×span block where they cross), so cost is O(S²) rather than one
    O(S²) mask per residue.

    Returns:
        Float array of shape ``(n_residues,)``; 0 for residues out of view.
    """
    attr = np.asarray(attr_map, dtype=np.float64)
    if attr.shape != (grid.size, grid.size):
        raise ValueError(f'attribution map is {attr.shape} but grid is '
                         f'{grid.size}x{grid.size}')
    upper = grid.upper & grid.region
    lower = ~grid.upper & grid.region

    r = np.arange(grid.n_residues)
    up_span = grid.spans(r)
    lo_span = grid.spans(grid.n_residues - 1 - r)

    def owned_total(values: np.ndarray, tri: np.ndarray, span) -> np.ndarray:
        """Sum of ``values`` over (rows ∪ cols in span) ∩ tri, per residue."""
        v = np.where(tri, values, 0.0)
        line = np.concatenate(([0.0], np.cumsum(v.sum(axis=1) + v.sum(axis=0))))
        integral = np.zeros((grid.size + 1, grid.size + 1))
        integral[1:, 1:] = v.cumsum(axis=0).cumsum(axis=1)
        a, b = span
        block = integral[b, b] - integral[a, b] - integral[b, a] + integral[a, a]
        return line[b] - line[a] - block

    ones = np.ones_like(attr)
    total = owned_total(attr, upper, up_span) + owned_total(attr, lower, lo_span)
    count = owned_total(ones, upper, up_span) + owned_total(ones, lower, lo_span)
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)
