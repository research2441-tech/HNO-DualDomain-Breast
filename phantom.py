"""Random two-dimensional numerical breast phantoms with four tissue classes."""
import numpy as np
from scipy.ndimage import gaussian_filter
from config import (ADIPOSE, NORMAL, FIBRO, SUSPICIOUS, EPS_R, SIGMA, K_TH, RHO,
                    ALPHA)


def grid(cfg):
    c = (np.arange(cfg.n) - (cfg.n - 1) / 2) * cfg.dx
    return np.meshgrid(c, c, indexing="ij")


def _blob(X, Y, x0, y0, a, b, ang):
    u = (X - x0) * np.cos(ang) + (Y - y0) * np.sin(ang)
    v = -(X - x0) * np.sin(ang) + (Y - y0) * np.cos(ang)
    return (u / a) ** 2 + (v / b) ** 2 <= 1


def make_phantom(cfg, rng, malignant=None):
    """Return (labels, reference_labels, lesion_mask).

    `reference_labels` is the same breast without the lesion.
    """
    X, Y = grid(cfg)
    a, b = rng.uniform(0.050, 0.062, 2)
    ang = rng.uniform(0, np.pi)
    lab = np.zeros((cfg.n, cfg.n), np.int64)
    lab[_blob(X, Y, 0, 0, a, b, ang)] = ADIPOSE
    gx, gy = rng.uniform(-0.008, 0.008, 2)
    gland = _blob(X, Y, gx, gy, 0.72 * a, 0.72 * b, ang)
    lab[gland] = NORMAL
    for _ in range(rng.integers(2, 6)):
        r, t = 0.032 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        m = _blob(X, Y, gx + r * np.cos(t), gy + r * np.sin(t),
                  rng.uniform(0.005, 0.014), rng.uniform(0.004, 0.010),
                  rng.uniform(0, np.pi))
        lab[m & gland] = FIBRO
    ref = lab.copy()
    lesion = np.zeros_like(lab, bool)
    if malignant is None:
        malignant = rng.uniform() < cfg.p_malignant
    if malignant:
        r, t = 0.036 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(*cfg.tumour_radius)
        lesion = _blob(X, Y, r * np.cos(t), r * np.sin(t), rad,
                       rad * rng.uniform(0.75, 1.0), rng.uniform(0, np.pi))
        lab[lesion] = SUSPICIOUS
    return lab, ref, lesion


def texture(cfg, rng):
    """Smooth zero-mean field with unit standard deviation."""
    f = gaussian_filter(rng.standard_normal((cfg.n, cfg.n)), 2.0)
    return (f - f.mean()) / f.std()


def dielectric(cfg, lab, var=None):
    """Permittivity and conductivity maps; `var` adds heterogeneity in tissue."""
    eps, sig = np.take(EPS_R, lab), np.take(SIGMA, lab)
    if var is not None:
        s = 1 + cfg.prop_var * var * (lab > 0)
        eps, sig = eps * s, sig * s
    return eps, sig


def thermal_properties(cfg, lab, var):
    """k, rho*c and alpha = k / (rho c) (Eq. 4)."""
    s = 1 + cfg.prop_var * var * (lab > 0)
    alpha = np.take(ALPHA, lab) * s
    k = np.take(K_TH, lab) * s
    rho_c = np.take(K_TH, lab) / np.take(ALPHA, lab)
    return k, rho_c, alpha
