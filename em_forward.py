"""Frequency-domain microwave model (Eq. 1) and phase anomaly (Eq. 2).

For a two-dimensional, non-magnetic medium and an electric field normal to the
imaging plane, Eq. (1) reduces to the scalar equation
    lap(E) + k0^2 eps_r* E = -source ,
which is solved with second-order finite differences and stretched-coordinate
absorbing layers.  The time convention is exp(+j w t).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from skimage.restoration import unwrap_phase

EPS0, MU0 = 8.8541878128e-12, 4e-7 * np.pi


class MicrowaveModel:
    def __init__(self, cfg):
        self.cfg = cfg
        n, dx = cfg.n, cfg.dx
        self.w = 2 * np.pi * cfg.freq
        self.k0 = self.w * np.sqrt(EPS0 * MU0)
        d = self._second_difference(n, dx, cfg.pml)
        self.lap = (sp.kron(d, sp.eye(n)) + sp.kron(sp.eye(n), d)).tocsc()
        self.tx = self._ring(cfg.n_tx, 0.0)
        self.rx = self._ring(cfg.n_rx, np.pi / cfg.n_rx)

    def _second_difference(self, n, dx, m):
        def stretch(p):
            depth = np.maximum(np.maximum(m - p, p - (n - 1 - m)), 0) / m
            return 1 - 1j * 3.0 * depth ** 2
        i = np.arange(n)
        s0, sp_, sm = stretch(i), stretch(i + 0.5), stretch(i - 0.5)
        up, dn = 1 / (s0 * sp_ * dx ** 2), 1 / (s0 * sm * dx ** 2)
        return sp.diags([dn[1:], -(up + dn), up[:-1]], [-1, 0, 1])

    def _ring(self, count, offset):
        t = 2 * np.pi * np.arange(count) / count + offset
        c = (self.cfg.n - 1) / 2
        ix = np.rint(c + self.cfg.ring * np.cos(t) / self.cfg.dx).astype(int)
        iy = np.rint(c + self.cfg.ring * np.sin(t) / self.cfg.dx).astype(int)
        return ix * self.cfg.n + iy

    def solve(self, eps, sig, nodes=None):
        """Total field for each source node, shape (n_src, n, n)."""
        nodes = self.tx if nodes is None else nodes
        eps_c = eps - 1j * sig / (self.w * EPS0)
        A = self.lap + sp.diags(self.k0 ** 2 * eps_c.ravel())
        rhs = np.zeros((self.cfg.n ** 2, len(nodes)), complex)
        rhs[nodes, np.arange(len(nodes))] = -1 / self.cfg.dx ** 2
        return splu(A.tocsc()).solve(rhs).T.reshape(len(nodes), self.cfg.n, -1)

    def scattering(self, field):
        """Complex transmission data, shape (n_tx, n_rx)."""
        return field.reshape(len(field), -1)[:, self.rx]

    def green_products(self, eps, sig):
        """E_tx(r) E_rx(r): Born sensitivity in a homogeneous breast."""
        et = self.solve(eps, sig, self.tx)
        er = self.solve(eps, sig, self.rx)
        return et[:, None] * er[None]


def phase_anomaly(e_abn, e_ref):
    """Eq. (2) in degrees.

    The transmitters are combined coherently, so that isolated field nulls of a
    single illumination do not create phase singularities.
    """
    z = np.sum(e_abn * np.conj(e_ref), axis=0)
    return np.degrees(unwrap_phase(np.angle(z)))


def add_noise(s, snr_db, rng):
    p = np.mean(np.abs(s) ** 2) * 10 ** (-snr_db / 10)
    g = rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)
    return s + np.sqrt(p / 2) * g


def differential(s_abn, s_ref):
    """Relative scattering change used as the microwave input."""
    return (s_abn - s_ref) / np.sqrt(np.mean(np.abs(s_ref) ** 2))
