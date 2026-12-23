"""Pennes bioheat model (Eq. 3) for the imaged plane.

The thermogram sequence is the temperature of the imaged plane at equally
spaced times.  Perfusion is an effective value: it is chosen for every tissue
so that the rise without lateral conduction equals Table 1 of the article, and it
therefore already contains the net surface heat loss (Q_ext = 0).
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from config import T_INIT, T_FINAL, Q_MET, RHO_B, C_B, T_B, K_TH, ALPHA


def effective_perfusion(cfg):
    ti, tf = np.array(T_INIT), np.array(T_FINAL)
    rho_c = np.array(K_TH) / np.array(ALPHA)
    need = rho_c * (tf - ti) / cfg.t_total - np.array(Q_MET)
    return np.maximum(need, 0) / (RHO_B * C_B * (T_B - (ti + tf) / 2))


def _flux_div(T, k, dx):
    P, K = np.pad(T, 1, mode="edge"), np.pad(k, 1, mode="edge")
    c, kc, out = P[1:-1, 1:-1], K[1:-1, 1:-1], 0
    for sl in [(slice(2, None), slice(1, -1)), (slice(0, -2), slice(1, -1)),
               (slice(1, -1), slice(2, None)), (slice(1, -1), slice(0, -2))]:
        out = out + 2 * kc * K[sl] / (kc + K[sl]) * (P[sl] - c)
    return out / dx ** 2


def simulate(cfg, lab, k, rho_c, var, q_ext=0.0):
    """Explicit time stepping; returns noise-free frames (n_frames, n, n)."""
    if cfg.dt > cfg.dx ** 2 / (4 * np.max(k / rho_c)):
        raise ValueError("time step violates the explicit stability limit")
    wb = effective_perfusion(cfg)[lab] * (1 + cfg.prop_var * var * (lab > 0))
    qm = np.take(Q_MET, lab)
    T = gaussian_filter(np.take(T_INIT, lab), 1.0)
    steps = int(round(cfg.t_total / cfg.dt))
    keep = set(np.linspace(0, steps, cfg.n_frames).round().astype(int))
    frames = [T.copy()]
    for s in range(1, steps + 1):
        rhs = _flux_div(T, k, cfg.dx) + RHO_B * C_B * wb * (T_B - T) + qm + q_ext
        T = T + cfg.dt * rhs / rho_c
        if s in keep:
            frames.append(T.copy())
    return np.stack(frames)
