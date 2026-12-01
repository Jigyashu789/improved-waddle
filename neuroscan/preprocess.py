"""Image preprocessing used by the app (and mirrored by the training pipeline).

The model has EfficientNetV2's preprocessing built in, so it takes raw RGB
pixels in [0, 255]. Keeping that inside the model means the app and training
can't drift apart on normalization.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .config import IMG_SIZE


def load_rgb(source) -> Image.Image:
    """Open a path, file-like object or PIL image and return it as RGB."""
    img = source if isinstance(source, Image.Image) else Image.open(source)
    return img.convert("RGB")  # MRIs are often grayscale or RGBA


def to_batch(img: Image.Image, size: int = IMG_SIZE) -> np.ndarray:
    """Resize to the model input and return a (1, size, size, 3) float32 batch in [0, 255]."""
    resized = load_rgb(img).resize((size, size), Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32)[None, ...]


def overlay_heatmap(img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0, 1] heatmap (any resolution) onto the image as a red-yellow overlay."""
    base = load_rgb(img)
    hm = np.clip(np.nan_to_num(heatmap), 0, 1)
    hm_img = Image.fromarray(np.uint8(hm * 255)).resize(base.size, Image.BILINEAR)
    h = np.asarray(hm_img, dtype=np.float32) / 255.0
    color = np.stack([np.ones_like(h), h, np.zeros_like(h)], axis=-1) * 255  # red -> yellow
    weight = (alpha * h)[..., None]
    out = np.asarray(base, dtype=np.float32) * (1 - weight) + color * weight
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))
