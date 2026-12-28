"""Extended invariant shape mathematics for the head contour (experiment H2).

All descriptors are invariant to rotation, reflection and translation of the input (and,
where stated, to scale), so they can be stacked with the frame-averaged deep features:

* **Elliptic Fourier amplitudes** (Kuhl & Giardina, 1982): for harmonic n the contour is the
  sum of ellipses; the semi-axis lengths of each harmonic ellipse, divided by the first
  harmonic's major semi-axis, are invariant to rotation, reflection, scale and start point.
* **Zernike moment magnitudes** |Z_nm| of the mask on the unit disc around the centroid
  (orders n ≤ 8). Rotation changes only the phase of Z_nm; reflection conjugates it.
* **Hu moments** (log-scaled, absolute value of the 7th for reflection invariance).
* **Curvature statistics** of the Gaussian-smoothed contour at three scales: mean |κ|,
  max κ, min κ and the number of sign changes (curvature-scale-space summary).
* **Canonical contour signature**: 64 radial distances sampled in the moment frame, starting
  at the heavier pole (sign rule of ``shape.py``), normalised by their mean. Its PCA, the
  tangent-space analogue, is fitted inside the training fold by the learner, not here.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from spermtriage.method.canonical import moment_frame
from spermtriage.method.shape import FEATURE_NAMES as BASE_NAMES
from spermtriage.method.shape import shape_features

N_EFD = 12
ZERNIKE_ORDER = 8
N_SIGNATURE = 64
SCALES = (2.0, 4.0, 8.0)


def _zernike_indices(order: int) -> list[tuple[int, int]]:
    return [(n, m) for n in range(order + 1) for m in range(n + 1) if (n - m) % 2 == 0]


EXTRA_NAMES: list[str] = (
    [f"efd_{k}_{n}" for n in range(1, N_EFD + 1) for k in ("major", "minor")]
    + [f"zernike_{n}_{m}" for n, m in _zernike_indices(ZERNIKE_ORDER)]
    + [f"hu_{i}" for i in range(7)]
    + [f"curv_{s:g}_{q}" for s in SCALES for q in ("mean_abs", "max", "min", "sign_changes")]
    + [f"signature_{i}" for i in range(N_SIGNATURE)]
)
FEATURE_NAMES: list[str] = BASE_NAMES + EXTRA_NAMES


def ordered_contour(mask: np.ndarray, n_points: int = 256) -> np.ndarray:
    """Boundary as an ordered, closed polyline (x, y), resampled to ``n_points`` by arc length.

    Boundary pixels are ordered by angle around the centroid, which is exact for star-shaped
    heads (the common case) and a close approximation otherwise.
    """
    boundary = mask & ~ndimage.binary_erosion(mask)
    ys, xs = np.nonzero(boundary)
    if len(xs) < 8:
        return np.zeros((n_points, 2))
    cy, cx = np.nonzero(mask)[0].mean(), np.nonzero(mask)[1].mean()
    order = np.argsort(np.arctan2(ys - cy, xs - cx))
    pts = np.stack([xs[order], ys[order]], axis=1).astype(float)
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n_points, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)


def efd_amplitudes(contour: np.ndarray, n_harmonics: int = N_EFD) -> np.ndarray:
    """Normalised semi-axes of the harmonic ellipses (Kuhl & Giardina, 1982)."""
    d = np.diff(np.vstack([contour, contour[:1]]), axis=0)
    dt = np.hypot(d[:, 0], d[:, 1])
    dt[dt == 0] = 1e-9
    t = np.concatenate([[0.0], np.cumsum(dt)])
    T = t[-1]
    out = []
    for n in range(1, n_harmonics + 1):
        c = T / (2 * n**2 * np.pi**2)
        phi = 2 * n * np.pi * t / T
        dcos, dsin = np.cos(phi[1:]) - np.cos(phi[:-1]), np.sin(phi[1:]) - np.sin(phi[:-1])
        a = c * np.sum(d[:, 0] / dt * dcos)
        b = c * np.sum(d[:, 0] / dt * dsin)
        cc = c * np.sum(d[:, 1] / dt * dcos)
        dd = c * np.sum(d[:, 1] / dt * dsin)
        # Semi-axes of the ellipse traced by [[a, b], [c, d]] @ [cos, sin]: singular values.
        sv = np.linalg.svd(np.array([[a, b], [cc, dd]]), compute_uv=False)
        out.append(sv)
    amp = np.array(out)
    scale = amp[0, 0] if amp[0, 0] > 0 else 1.0
    return (amp / scale).ravel()


def zernike_magnitudes(mask: np.ndarray, order: int = ZERNIKE_ORDER) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    radius = max(np.hypot(xs - cx, ys - cy).max(), 1.0)
    rho = np.hypot(xs - cx, ys - cy) / radius
    theta = np.arctan2(ys - cy, xs - cx)
    out = []
    for n, m in _zernike_indices(order):
        radial = np.zeros_like(rho)
        for k in range((n - m) // 2 + 1):
            denom = math.factorial((n + m) // 2 - k) * math.factorial((n - m) // 2 - k)
            coef = (-1) ** k * math.factorial(n - k) / (math.factorial(k) * denom)
            radial += coef * rho ** (n - 2 * k)
        z = (n + 1) / np.pi * np.sum(radial * np.exp(-1j * m * theta)) / len(xs)
        out.append(abs(z))
    return np.array(out)


def hu_moments(mask: np.ndarray) -> np.ndarray:
    ys_i, xs_i = np.nonzero(mask)
    ys, xs = ys_i.astype(float), xs_i.astype(float)
    cx, cy = xs.mean(), ys.mean()
    x, y = xs - cx, ys - cy
    m00 = len(xs)

    def eta(p: int, q: int) -> float:
        return float(np.sum(x**p * y**q) / m00 ** (1 + (p + q) / 2))

    n20, n02, n11 = eta(2, 0), eta(0, 2), eta(1, 1)
    n30, n03, n21, n12 = eta(3, 0), eta(0, 3), eta(2, 1), eta(1, 2)
    h = [
        n20 + n02,
        (n20 - n02) ** 2 + 4 * n11**2,
        (n30 - 3 * n12) ** 2 + (3 * n21 - n03) ** 2,
        (n30 + n12) ** 2 + (n21 + n03) ** 2,
        (n30 - 3 * n12) * (n30 + n12) * ((n30 + n12) ** 2 - 3 * (n21 + n03) ** 2)
        + (3 * n21 - n03) * (n21 + n03) * (3 * (n30 + n12) ** 2 - (n21 + n03) ** 2),
        (n20 - n02) * ((n30 + n12) ** 2 - (n21 + n03) ** 2) + 4 * n11 * (n30 + n12) * (n21 + n03),
        abs(
            (3 * n21 - n03) * (n30 + n12) * ((n30 + n12) ** 2 - 3 * (n21 + n03) ** 2)
            - (n30 - 3 * n12) * (n21 + n03) * (3 * (n30 + n12) ** 2 - (n21 + n03) ** 2)
        ),
    ]
    return np.array([-np.sign(v) * np.log10(abs(v) + 1e-30) for v in h])


def curvature_stats(contour: np.ndarray) -> np.ndarray:
    out = []
    for s in SCALES:
        x = ndimage.gaussian_filter1d(contour[:, 0], s, mode="wrap")
        y = ndimage.gaussian_filter1d(contour[:, 1], s, mode="wrap")
        dx, dy = np.gradient(x), np.gradient(y)
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        kappa = (dx * ddy - dy * ddx) / np.maximum((dx**2 + dy**2) ** 1.5, 1e-9)
        # The traversal direction is arbitrary: make the mean curvature positive.
        kappa = kappa if kappa.mean() >= 0 else -kappa
        signs = np.sign(kappa)
        changes = float(np.sum(signs != np.roll(signs, 1)))
        out += [np.abs(kappa).mean(), kappa.max(), kappa.min(), changes]
    return np.array(out)


def canonical_signature(mask: np.ndarray, n: int = N_SIGNATURE) -> np.ndarray:
    frame = moment_frame(mask)
    ys, xs = np.nonzero(mask)
    cx, cy = frame.centroid
    v1 = np.array([-np.sin(frame.phi0), np.cos(frame.phi0)])
    v2 = np.array([v1[1], -v1[0]])
    rel = np.stack([xs - cx, ys - cy], axis=1)
    t, s = rel @ v1, rel @ v2
    if (t > 0).sum() < (t < 0).sum():
        t = -t
    s = np.abs(s)  # reflection across the major axis
    ang = np.arctan2(s, t)  # 0..pi from the heavier pole, symmetric half-contour
    rad = np.hypot(t, s)
    idx = np.clip((ang / np.pi * n).astype(int), 0, n - 1)
    r = np.zeros(n)
    np.maximum.at(r, idx, rad)
    if np.any(r == 0):
        known = np.flatnonzero(r > 0)
        r = np.interp(np.arange(n), known, r[known])
    return r / max(r.mean(), 1e-9)


def extended_shape_features(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    base = shape_features(img, mask)
    if mask.sum() < 20:
        return np.concatenate([base, np.zeros(len(EXTRA_NAMES))])
    contour = ordered_contour(mask)
    extra = np.concatenate(
        [
            efd_amplitudes(contour),
            zernike_magnitudes(mask),
            hu_moments(mask),
            curvature_stats(contour),
            canonical_signature(mask),
        ]
    )
    return np.concatenate([base, np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0)])
