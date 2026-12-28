"""Procedural synthetic phantom patches for zero-friction pipeline smoke testing.

These are purely synthetic geometric images (NOT real microscopy and NOT derived from
HuSHeM or SMIDS). They allow reviewers without local dataset files to exercise upload,
SGR thresholding, conformal sets, Grad-CAM blending, and HuSHeM uncertified behavior.
"""

from __future__ import annotations

import numpy as np

PHANTOM_PRESETS: dict[str, dict[str, str]] = {
    "oval": {
        "filename": "synthetic_phantom_oval.png",
        "title": "Synthetic Oval Head Phantom",
        "description": (
            "Procedural brightfield-like oval geometry (pipeline test only, not real microscopy)."
        ),
    },
    "tapered": {
        "filename": "synthetic_phantom_tapered.png",
        "title": "Synthetic Tapered Head Phantom",
        "description": (
            "Procedural elongated high-aspect-ratio geometry "
            "(pipeline test only, not real microscopy)."
        ),
    },
    "debris": {
        "filename": "synthetic_phantom_debris.png",
        "title": "Synthetic Low-Contrast Debris Phantom",
        "description": (
            "Procedural irregular low-contrast texture (pipeline test only, not real microscopy)."
        ),
    },
}


def generate_phantom(preset: str, size: int = 224) -> np.ndarray:
    """Return a deterministic HxWx3 uint8 synthetic test patch for the requested preset."""
    if preset not in PHANTOM_PRESETS:
        raise ValueError(f"Unknown phantom preset '{preset}'. Choose from {list(PHANTOM_PRESETS)}")

    rng = np.random.default_rng({"oval": 101, "tapered": 202, "debris": 303}[preset])
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy, cx = size / 2.0, size / 2.0
    dy, dx = yy - cy, xx - cx

    # Subtle brightfield illumination gradient + sensor noise
    bg = 216.0 - 12.0 * ((dx / size) ** 2 + (dy / size) ** 2)
    img = np.stack([bg * 0.99, bg * 0.97, bg * 1.01], axis=-1)

    if preset == "oval":
        # Smooth oval head + delicate midpiece/tail cue
        angle = np.deg2rad(-24.0)
        rx = dx * np.cos(angle) + dy * np.sin(angle)
        ry = -dx * np.sin(angle) + dy * np.cos(angle)
        head = (rx / (size * 0.16)) ** 2 + (ry / (size * 0.105)) ** 2
        acrosome = ((rx - size * 0.055) / (size * 0.10)) ** 2 + (ry / (size * 0.085)) ** 2
        tail = (rx < -size * 0.14) & (np.abs(ry - 6.0 * np.sin(rx * 0.09)) < 2.2)
        mask_head = np.clip(1.0 - head, 0.0, 1.0) ** 0.55
        mask_acro = np.clip(1.0 - acrosome, 0.0, 1.0) ** 0.7
        # Stained purple-slate optical contrast
        img[..., 0] -= 98.0 * mask_head - 22.0 * mask_acro
        img[..., 1] -= 114.0 * mask_head - 18.0 * mask_acro
        img[..., 2] -= 66.0 * mask_head - 10.0 * mask_acro
        img[tail] -= np.array([55.0, 62.0, 40.0])
    elif preset == "tapered":
        angle = np.deg2rad(18.0)
        rx = dx * np.cos(angle) + dy * np.sin(angle)
        ry = -dx * np.sin(angle) + dy * np.cos(angle)
        head = (rx / (size * 0.25)) ** 2 + (ry / (size * 0.068)) ** 2
        mask_head = np.clip(1.0 - head, 0.0, 1.0) ** 0.5
        img[..., 0] -= 105.0 * mask_head
        img[..., 1] -= 120.0 * mask_head
        img[..., 2] -= 78.0 * mask_head
        tail = (rx < -size * 0.22) & (np.abs(ry) < 1.8)
        img[tail] -= np.array([48.0, 54.0, 38.0])
    else:
        # Irregular low-contrast amorphous / non-sperm texture
        blobs = np.zeros((size, size), dtype=np.float32)
        for _ in range(7):
            bx = rng.uniform(-size * 0.22, size * 0.22)
            by = rng.uniform(-size * 0.22, size * 0.22)
            br = rng.uniform(size * 0.04, size * 0.12)
            dist = ((dx - bx) ** 2 + (dy - by) ** 2) / (br**2)
            blobs += np.exp(-dist * 1.4)
        blobs = np.clip(blobs / (blobs.max() + 1e-6), 0.0, 1.0)
        img[..., 0] -= 68.0 * blobs
        img[..., 1] -= 72.0 * blobs
        img[..., 2] -= 60.0 * blobs

    noise = rng.normal(0.0, 4.0, size=img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 255.0).astype(np.uint8)
