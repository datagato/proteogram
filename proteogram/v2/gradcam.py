"""Grad-CAM residue-pair importance maps for proteogram similarity search.

This module is fully self-contained and has no dependency on Img2Vec internals.
It accepts a plain ``nn.Module`` embedding network, two preprocessed image
tensors, and produces a spatial heatmap whose (i, j) value reflects how much
the interaction between residues i and j influenced the cosine similarity
between query and target.

Because proteogram pixels directly encode pairwise residue interactions
(row i, column j → residue-i vs. residue-j), the Grad-CAM output is directly
interpretable as a residue-pair attribution map — a property unique to the
proteogram representation.

Typical usage
-------------
>>> from proteogram.v2.gradcam import GradCAM
>>> gcam = GradCAM(embed_net)               # stripped embedding network
>>> heatmap = gcam.compute(query_tensor, target_tensor)   # (H, W) float [0,1]
>>> gcam.save_figure(heatmap, query_img_np, cos_sim, "query", "target", "/out")
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# Preprocessing constants
# ---------------------------------------------------------------------------

#: ImageNet normalisation applied by the training pipeline (and mirrored here).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

#: Neutral pixel value used both as the pad fill in ``_pad_to_size`` and as the
#: structural-zero sentinel written by ``normalisation.ZERO_FILL_VALUE``.
#: Attribution is measured relative to this value — see ``_input_baseline``.
NEUTRAL_PIXEL_VALUE = 128


def _input_baseline(device: torch.device) -> torch.Tensor:
    """Return the ImageNet-normalised value of the neutral pixel, per channel.

    Grad × Input attribution multiplies the gradient by the *input value*, so
    what counts as "no signal" must be the neutral sentinel (128), not 0.
    After ImageNet normalisation 128 maps to a different number in each
    channel (+0.074 R, +0.205 G, +0.426 B — a ~6x spread), so using the raw
    normalised tensor gives every channel a different attribution floor purely
    from preprocessing constants, and makes padding / structural-zero regions
    accrue non-zero attribution.

    Subtracting this baseline makes the multiplier ``(pixel - 128) / std_k``.
    The three ``std`` values differ by under 2%, so channels become directly
    comparable and genuinely empty regions contribute exactly zero.

    Returns:
        Float tensor of shape ``(1, 3, 1, 1)`` on ``device``.
    """
    v = NEUTRAL_PIXEL_VALUE / 255.0
    vals = [(v - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
    return torch.tensor(vals, dtype=torch.float32, device=device).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_last_conv_sequential(net: nn.Module) -> Optional[nn.Module]:
    """Return the last ``nn.Sequential`` submodule containing a ``Conv2d``.

    This heuristic correctly identifies:
    - ``layer4`` for ResNet18 (last residual block, 512 output channels).
    - ``block4`` for the custom 4-block ConvNet (256 output channels).

    If no such block is found, falls back to the last ``Conv2d`` layer itself.

    Args:
        net: The embedding network (fc / classifier head already stripped).

    Returns:
        The target layer module, or ``None`` if the network has no Conv2d.
    """
    target = None

    # Walk direct children looking for Sequential blocks that contain Conv2d
    for child in net.children():
        if isinstance(child, nn.Sequential):
            has_conv = any(isinstance(m, nn.Conv2d) for m in child.modules())
            if has_conv:
                target = child

    if target is not None:
        return target

    # Fallback: last Conv2d anywhere in the network
    last_conv = None
    for module in net.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def _pad_to_size(img: Image.Image, target: int = 200, fill: int = 128) -> np.ndarray:
    """Pad/crop a PIL image to ``target × target`` with ``fill`` colour.

    Matches the preprocessing applied in ``train_multiple_models.py`` and
    ``measure_similarity_v2.py`` so GradCAM inputs are on the same distribution
    as training inputs.

    Args:
        img:    Input PIL image (any mode; converted to RGB internally).
        target: Target side length in pixels.
        fill:   Constant fill value for padding (default 128 = mid-grey).

    Returns:
        ``uint8`` numpy array of shape ``(target, target, 3)``.
    """
    arr = np.array(img.convert("RGB"))
    H, W = arr.shape[:2]

    def _pad(curr: int, tgt: int):
        d = tgt - curr
        if d <= 0:
            return (0, 0)
        p1 = d // 2
        return (p1, d - p1)

    padding = (_pad(H, target), _pad(W, target), (0, 0))
    arr = np.pad(arr, padding, constant_values=fill)
    return arr[:target, :target, :]


#: Grid size and pad-vs-resize mode the attribution tools feed the model.
#: Must match how the model was trained, or attributions explain inputs the
#: model never saw.  Defaults reproduce the legacy pad-to-200 behaviour; call
#: :func:`configure_preprocessing_from_meta` with a checkpoint's ``meta`` (as
#: ``measure_similarity_v2.py`` does for search) to follow the checkpoint.
_PREPROCESS = {"size": 200, "resize": False}


def configure_preprocessing(size: int = 200, resize: bool = False) -> None:
    """Set the grid size and pad (default) vs. resize mode used for attribution."""
    _PREPROCESS["size"] = int(size)
    _PREPROCESS["resize"] = bool(resize)


def configure_preprocessing_from_meta(meta: Optional[dict]) -> dict:
    """Follow a self-describing checkpoint's ``meta`` (``input_size``/``resize``).

    Mirrors the resolution in ``measure_similarity_v2.py``.  Legacy checkpoints
    without meta leave the current setting unchanged.

    Returns:
        The active preprocessing setting.
    """
    if meta:
        size = meta.get("input_size") or meta.get("max_image_size")
        if size:
            configure_preprocessing(size, bool(meta.get("resize", False)))
    return dict(_PREPROCESS)


def load_model_input_array(image_path: str) -> np.ndarray:
    """Load a proteogram as the ``uint8`` ``(S, S, 3)`` array the model sees.

    Resize mode squashes the image to ``S × S`` exactly as training did
    (``PIL.Image.resize``); pad mode centre-pads with the neutral value and
    crops oversized images.
    """
    img = Image.open(image_path)
    size = _PREPROCESS["size"]
    if _PREPROCESS["resize"]:
        return np.array(img.convert("RGB").resize((size, size)))
    return _pad_to_size(img, target=size, fill=NEUTRAL_PIXEL_VALUE)


def _preprocess_image(image_path: str) -> torch.Tensor:
    """Load a proteogram and return a normalised ``(1, 3, S, S)`` tensor.

    Uses the active preprocessing (see :func:`configure_preprocessing`) plus
    ImageNet normalisation, matching the training pipeline.

    Args:
        image_path: Absolute or relative path to a proteogram image.

    Returns:
        Float tensor of shape ``(1, 3, S, S)`` ready for model inference.
    """
    from torchvision import transforms as T

    arr = load_model_input_array(image_path)
    pil = Image.fromarray(arr)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
    ])
    return transform(pil).unsqueeze(0)          # (1, 3, H, W)


# ---------------------------------------------------------------------------
# GradCAM
# ---------------------------------------------------------------------------

class GradCAM:
    """Cosine-similarity Grad-CAM for proteogram embedding networks.

    Differentiates the cosine similarity between a query and target embedding
    with respect to the activations of the last convolutional block.  The
    resulting heatmap identifies which spatial regions of the *query* proteogram
    most influenced the similarity score.

    Args:
        embed_net: The embedding sub-network (classification head removed).
                   Must be in eval mode and on the correct device.
        device:    Torch device string or object.  Defaults to ``"cpu"``.
    """

    def __init__(self, embed_net: nn.Module, device: str = "cpu") -> None:
        self.embed_net = embed_net
        self.device = torch.device(device)
        self._target_layer = _find_last_conv_sequential(embed_net)
        if self._target_layer is None:
            raise RuntimeError(
                "GradCAM: could not find a convolutional layer in embed_net.  "
                "Ensure the network contains at least one nn.Conv2d."
            )

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def compute(
        self,
        query_tensor: torch.Tensor,
        target_tensor: torch.Tensor,
    ) -> np.ndarray:
        """Compute a Grad-CAM heatmap for one query→target pair.

        Args:
            query_tensor:  Preprocessed query image, shape ``(1, 3, H, W)``.
            target_tensor: Preprocessed target image, shape ``(1, 3, H, W)``.

        Returns:
            Float32 numpy array of shape ``(H, W)``, values in ``[0, 1]``.
            High values indicate residue pairs that most increased the cosine
            similarity between query and target.
        """
        return self._compute(query_tensor, target_tensor)[0]

    def _compute(
        self,
        query_tensor: torch.Tensor,
        target_tensor: torch.Tensor,
    ) -> tuple[np.ndarray, float]:
        """:meth:`compute`, also returning the cosine similarity it differentiates."""
        activations: dict = {}
        gradients: dict = {}

        self.embed_net.eval()

        # Embed the target BEFORE registering the hooks.  The forward hook
        # records whatever passes through the target layer, so a target pass
        # made while it is registered overwrites the query's activations and
        # the map silently becomes query-gradients x target-activations.
        with torch.no_grad():
            t_feat = self.embed_net(target_tensor.to(self.device).float())  # (1, d)

        fwd_hook = self._target_layer.register_forward_hook(
            lambda m, inp, out: activations.update({"value": out.detach()})
        )
        bwd_hook = self._target_layer.register_full_backward_hook(
            lambda m, grad_inp, grad_out: gradients.update({"value": grad_out[0].detach()})
        )

        try:
            query = query_tensor.to(self.device).float().requires_grad_(True)

            # Query forward pass — the only pass the hooks observe.
            q_feat = self.embed_net(query)                       # (1, d)

            # Cosine similarity as a scalar (not through nn.CosineSimilarity
            # so we can call .backward() directly)
            q_norm  = F.normalize(q_feat, dim=1)
            t_norm  = F.normalize(t_feat, dim=1)
            cos_sim = (q_norm * t_norm).sum()                    # scalar

            self.embed_net.zero_grad()
            cos_sim.backward()                                   # gradients hook fires here

        finally:
            fwd_hook.remove()
            bwd_hook.remove()

        # Grad-CAM: global-average-pool gradients → weight activation maps
        grads   = gradients["value"]                             # (1, C, h, w)
        acts    = activations["value"]                           # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)           # (1, C, 1, 1)

        cam = (weights * acts).sum(dim=1, keepdim=True)          # (1, 1, h, w)
        cam = F.relu(cam)                                        # keep positive

        # Normalise to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)

        # Upsample to query input size
        H, W = query_tensor.shape[2], query_tensor.shape[3]
        cam_up = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)

        heatmap = cam_up.squeeze().cpu().detach().numpy().astype(np.float32)
        return heatmap, float(cos_sim.item())

    def compute_from_paths(
        self,
        query_path: str,
        target_path: str,
    ) -> tuple[np.ndarray, float]:
        """Convenience wrapper: load images from disk, compute heatmap.

        Args:
            query_path:  Path to query proteogram JPG.
            target_path: Path to target proteogram JPG.

        Returns:
            Tuple of:
            - heatmap array (H, W), float32, values in [0, 1].
            - cosine similarity score (float).
        """
        return self._compute(_preprocess_image(query_path),
                             _preprocess_image(target_path))

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def save_figure(
        self,
        heatmap: np.ndarray,
        query_img: np.ndarray,
        cos_sim: float,
        query_name: str,
        target_name: str,
        output_dir: str,
        query_sequence: Optional[str] = None,
    ) -> str:
        """Save a 3-panel Grad-CAM figure (original | heatmap | overlay).

        Args:
            heatmap:        Float32 array (H, W), values in [0, 1].
            query_img:      ``uint8`` RGB array of the query proteogram.
            cos_sim:        Cosine similarity score to display in the title.
            query_name:     Protein ID of the query (used in file name & title).
            target_name:    Protein ID of the target.
            output_dir:     Directory where the PNG is written.
            query_sequence: Optional 1-letter amino acid sequence.  When
                            provided and ≤ 200 residues, residue tick labels are
                            added to the axes.

        Returns:
            Absolute path of the saved PNG file.
        """
        import matplotlib.pyplot as plt

        os.makedirs(output_dir, exist_ok=True)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(
            f"Grad-CAM:  {query_name}  →  {target_name}"
            f"   (cosine similarity = {cos_sim:.4f})",
            fontsize=13,
            y=1.01,
        )

        # Panel 1 — original query proteogram
        axes[0].imshow(query_img)
        axes[0].set_title("Query proteogram", fontsize=11)
        axes[0].axis("off")

        # Panel 2 — Grad-CAM heatmap
        im = axes[1].imshow(heatmap, cmap="hot", vmin=0, vmax=1)
        axes[1].set_title(
            "Grad-CAM heatmap\n(high = important residue pairs)", fontsize=11
        )
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        # Panel 3 — semi-transparent overlay
        axes[2].imshow(query_img)
        overlay = axes[2].imshow(heatmap, cmap="hot", alpha=0.55, vmin=0, vmax=1)
        axes[2].set_title("Overlay", fontsize=11)
        axes[2].axis("off")
        plt.colorbar(overlay, ax=axes[2], fraction=0.046, pad=0.04)

        # Optional residue-index tick labels
        if query_sequence and 0 < len(query_sequence) <= 200:
            step = max(1, len(query_sequence) // 20)
            ticks = list(range(0, len(query_sequence), step))
            labels = [f"{i}\n{query_sequence[i]}" for i in ticks]
            for ax in axes:
                ax.set_xticks(ticks)
                ax.set_xticklabels(labels, fontsize=6)
                ax.set_yticks(ticks)
                ax.set_yticklabels(labels, fontsize=6)
                ax.tick_params(axis="both", length=2)

        plt.tight_layout()
        stem = f"{query_name}_vs_{target_name}"
        out_path = os.path.join(output_dir, f"{stem}_gradcam.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def save_npy(
        self,
        heatmap: np.ndarray,
        query_name: str,
        target_name: str,
        output_dir: str,
    ) -> str:
        """Save the raw heatmap array as a ``.npy`` file.

        Args:
            heatmap:     Float32 array (H, W).
            query_name:  Protein ID of the query.
            target_name: Protein ID of the target.
            output_dir:  Destination directory.

        Returns:
            Absolute path of the saved ``.npy`` file.
        """
        os.makedirs(output_dir, exist_ok=True)
        stem = f"{query_name}_vs_{target_name}"
        out_path = os.path.join(output_dir, f"{stem}_gradcam.npy")
        np.save(out_path, heatmap)
        return out_path

    # ------------------------------------------------------------------
    # Energy decomposition
    # ------------------------------------------------------------------

    # Channel semantics for proteogram v2 images (upper/lower triangle):
    #   Ch 0 (R): VdW attractive  / electrostatic attractive
    #   Ch 1 (G): VdW repulsive   / electrostatic repulsive
    #   Ch 2 (B): Cα distance     / hydrophobicity Δ
    CHANNEL_LABELS = [
        "VdW (R channel)",
        "Electrostatic (G channel)",
        "Distance/Hydrophobicity (B channel)",
    ]
    CHANNEL_CMAPS = ["Reds", "Greens", "Blues"]

    def compute_decomposed(
        self,
        query_tensor: torch.Tensor,
        target_tensor: torch.Tensor,
    ) -> tuple:
        """Compute per-channel (energy-decomposed) attribution maps.

        Uses Gradient × Input saliency on the raw input channels rather than
        the convolutional feature maps.  This produces three spatially aligned
        heatmaps — one per proteogram channel — that directly answer: "at each
        residue pair (i, j), how much does the VdW / electrostatic / distance
        channel contribute to the cosine similarity?"

        This is complementary to ``compute()``:
        - ``compute()``           → WHERE similarity comes from (spatial)
        - ``compute_decomposed()`` → WHICH FORCE drives similarity (per channel)

        Args:
            query_tensor:  Preprocessed query image, shape ``(1, 3, H, W)``.
            target_tensor: Preprocessed target image, shape ``(1, 3, H, W)``.

        Returns:
            Tuple of:
            - attr_display: Float32 array ``(3, H, W)``, each channel
              independently min-max scaled to ``[0, 1]``.  **For plotting
              only** — that per-channel rescaling destroys cross-channel
              magnitude comparability, so never aggregate across channels
              with it (this is what silently broke the Energy/Distance ratio).
            - attr_raw: Float32 array ``(3, H, W)`` of unnormalised
              baseline-corrected Grad × Input magnitudes.  Directly comparable
              across channels — use this for any statistic that combines or
              compares channels.
            - cos_sim: Scalar cosine similarity (float).
        """
        query  = query_tensor.to(self.device).float().requires_grad_(True)
        target = target_tensor.to(self.device).float()

        self.embed_net.eval()
        self.embed_net.zero_grad()

        q_feat = self.embed_net(query)
        with torch.no_grad():
            t_feat = self.embed_net(target)

        q_norm = F.normalize(q_feat, dim=1)
        t_norm = F.normalize(t_feat.detach(), dim=1)
        cos_sim_val = float((q_norm * t_norm).sum().item())

        # Backward from cosine similarity to input
        cos_sim_scalar = (q_norm * t_norm).sum()
        self.embed_net.zero_grad()
        cos_sim_scalar.backward()

        # Gradient w.r.t. input: (1, 3, H, W)
        grad = query.grad.detach()                       # (1, 3, H, W)
        # .detach() is required: on CPU ``.to(device).float()`` returns the
        # very tensor that had requires_grad_(True) set on it in-place above,
        # so without this the product carries a grad_fn and .numpy() raises.
        inp  = query_tensor.to(self.device).float().detach()   # (1, 3, H, W)

        # Baseline-corrected Gradient × Input attribution per channel.
        # The baseline is the neutral sentinel (128) rather than 0 so that the
        # per-channel offsets introduced by ImageNet normalisation cancel and
        # empty regions score zero — see _input_baseline() for why.
        # abs() keeps both excitatory and inhibitory contributions.
        baseline = _input_baseline(self.device)          # (1, 3, 1, 1)
        attr = (grad * (inp - baseline)).abs()           # (1, 3, H, W)
        attr_raw = attr.squeeze(0).cpu().numpy().astype(np.float32)   # (3, H, W)

        # Display copy: each channel independently min-max scaled to [0, 1] so
        # every panel of the figure uses its full colourmap.  This is a
        # presentation transform ONLY — it makes channels mutually
        # incomparable, so cross-channel statistics must use attr_raw.
        attr_display = np.zeros_like(attr_raw, dtype=np.float32)
        for k in range(3):
            ch = attr_raw[k]
            mn, mx = ch.min(), ch.max()
            if mx > mn:
                attr_display[k] = (ch - mn) / (mx - mn)
            else:
                attr_display[k] = ch

        return attr_display, attr_raw, cos_sim_val

    def compute_decomposed_from_paths(
        self,
        query_path: str,
        target_path: str,
    ) -> tuple:
        """Convenience wrapper: load from disk, compute decomposed attributions.

        Args:
            query_path:  Path to query proteogram JPG.
            target_path: Path to target proteogram JPG.

        Returns:
            Tuple of ``(attr_display, attr_raw, cos_sim)`` — see
            :meth:`compute_decomposed` for the distinction between the two
            attribution arrays.
        """
        q_tensor = _preprocess_image(query_path)
        t_tensor = _preprocess_image(target_path)
        return self.compute_decomposed(q_tensor, t_tensor)

    def save_decomposed_figure(
        self,
        attributions: np.ndarray,
        combined_heatmap: np.ndarray,
        query_img: np.ndarray,
        cos_sim: float,
        query_name: str,
        target_name: str,
        output_dir: str,
        query_sequence: Optional[str] = None,
    ) -> str:
        """Save a 5-panel energy-decomposed Grad-CAM figure.

        Panels: original proteogram | combined Grad-CAM | VdW attribution |
                electrostatic attribution | distance/hydrophobicity attribution.

        Args:
            attributions:    Float32 array ``(3, H, W)`` from ``compute_decomposed()``.
            combined_heatmap: Float32 array ``(H, W)`` from ``compute()``.
            query_img:       ``uint8`` RGB array of the query proteogram.
            cos_sim:         Cosine similarity score.
            query_name:      SCOPe ID of the query.
            target_name:     SCOPe ID of the target.
            output_dir:      Directory where the PNG is written.
            query_sequence:  Optional 1-letter amino acid sequence for tick labels.

        Returns:
            Absolute path of the saved PNG.
        """
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        os.makedirs(output_dir, exist_ok=True)

        fig = plt.figure(figsize=(25, 6), layout="constrained")
        gs  = gridspec.GridSpec(1, 5, figure=fig, wspace=0.35)

        fig.suptitle(
            f"Energy-decomposed Grad-CAM:  {query_name}  →  {target_name}"
            f"   (cosine similarity = {cos_sim:.4f})",
            fontsize=13, y=1.02,
        )

        axes = [fig.add_subplot(gs[0, k]) for k in range(5)]

        # Panel 0 — original proteogram
        axes[0].imshow(query_img)
        axes[0].set_title("Query proteogram", fontsize=10)
        axes[0].axis("off")

        # Panel 1 — combined Grad-CAM
        im0 = axes[1].imshow(combined_heatmap, cmap="hot", vmin=0, vmax=1)
        axes[1].set_title("Combined Grad-CAM\n(spatial importance)", fontsize=10)
        axes[1].axis("off")
        plt.colorbar(im0, ax=axes[1], fraction=0.046, pad=0.04)

        # Panels 2–4 — per-channel attributions
        for k in range(3):
            ax = axes[k + 2]
            im = ax.imshow(attributions[k], cmap=self.CHANNEL_CMAPS[k],
                           vmin=0, vmax=1)
            ax.set_title(
                f"Attribution: {self.CHANNEL_LABELS[k]}", fontsize=10
            )
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Optional residue-index tick labels
        if query_sequence and 0 < len(query_sequence) <= 200:
            step = max(1, len(query_sequence) // 20)
            ticks = list(range(0, len(query_sequence), step))
            labels = [f"{i}\n{query_sequence[i]}" for i in ticks]
            for ax in axes:
                ax.set_xticks(ticks)
                ax.set_xticklabels(labels, fontsize=6)
                ax.set_yticks(ticks)
                ax.set_yticklabels(labels, fontsize=6)
                ax.tick_params(axis="both", length=2)

        stem = f"{query_name}_vs_{target_name}"
        out_path = os.path.join(output_dir, f"{stem}_gradcam_decomposed.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def save_decomposed_npy(
        self,
        attributions: np.ndarray,
        query_name: str,
        target_name: str,
        output_dir: str,
        suffix: str = "",
    ) -> str:
        """Save per-channel attributions as a ``.npy`` file.

        Args:
            attributions: Float32 array ``(3, H, W)``.
            query_name:   SCOPe ID of query.
            target_name:  SCOPe ID of target.
            output_dir:   Destination directory.
            suffix:       Optional filename suffix, e.g. ``"_raw"``, used to
                          keep the unnormalised and display arrays apart.

        Returns:
            Absolute path of the saved ``.npy`` file.
        """
        os.makedirs(output_dir, exist_ok=True)
        stem = f"{query_name}_vs_{target_name}"
        out_path = os.path.join(
            output_dir, f"{stem}_gradcam_decomposed{suffix}.npy")
        np.save(out_path, attributions)
        return out_path
