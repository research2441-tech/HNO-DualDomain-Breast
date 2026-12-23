"""Conventional regularized reconstructions, Eqs. (5) and (6)."""
import numpy as np
import torch
import torch.nn.functional as F


def lap(T, dx):
    P = F.pad(T[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    return (P[:, 2:, 1:-1] + P[:, :-2, 1:-1] + P[:, 1:-1, 2:] + P[:, 1:-1, :-2] - 4 * T) / dx ** 2


def grad_energy(a, mask):
    gx, gy = (a[:, 1:] - a[:, :-1]) ** 2, (a[:, :, 1:] - a[:, :, :-1]) ** 2
    return (gx * mask[:, 1:] * mask[:, :-1]).mean() + (gy * mask[:, :, 1:] * mask[:, :, :-1]).mean()


def thermal_inverse(cfg, frames, mask, a0=1.42):
    """Eq. (5): alpha* = argmin ||T_obs - T_pred(alpha)||^2 + lam ||grad alpha||^2.

    frames (B, n_frames, n, n) in deg C; result in 1e-7 m^2/s.  Heat sources are
    unknown in practice, so a source-rate map is fitted together with alpha.
    Returns alpha and the predicted frames.
    """
    a = torch.full_like(frames[:, 0], a0).requires_grad_()
    rise = (frames[:, -1] - frames[:, 0]) / cfg.t_total * 1e3
    q = F.avg_pool2d(rise[:, None], 5, 1, 2, count_include_pad=False)[:, 0].requires_grad_()
    T0 = F.avg_pool2d(frames[:, :1], 3, 1, 1, count_include_pad=False)[:, 0]
    steps = int(round(cfg.t_total / cfg.dt))
    keep = set(np.linspace(0, steps, cfg.n_frames).round().astype(int))
    opt = torch.optim.Adam([a, q], lr=0.03)

    def forward():
        T, out = T0, [T0]
        al = a.clamp(0.3, 4.0) * 1e-7
        for s in range(1, steps + 1):
            T = T + cfg.dt * (al * lap(T, cfg.dx) + q * 1e-3)
            if s in keep:
                out.append(T)
        return torch.stack(out, 1)

    for _ in range(cfg.inv_iters):
        opt.zero_grad()
        m = mask[:, None]
        loss = (((forward() - frames) * m) ** 2).mean() \
            + cfg.lam * (grad_energy(a, mask) + grad_energy(q, mask))
        loss.backward()
        opt.step()
    with torch.no_grad():
        return a.clamp(0.3, 4.0).detach(), forward()


class PhaseOperator:
    """Linearized forward operator F_EM of Eq. (6).

    The map from a phase distribution to the differential scattering data has
    no closed form, so its linearization is calibrated by ridge regression on
    the training samples (phase map at half resolution -> data).
    """

    def __init__(self, cfg, phase, d, ridge=1e-2):
        self.cfg, self.m = cfg, cfg.n // 2
        X, Y = self._down(phase), self._real(d)
        K = X @ X.T
        K += ridge * np.trace(K) / len(K) * np.eye(len(K))
        self.A = (X.T @ np.linalg.solve(K, Y)).T                     # (2M, m*m)
        D = np.eye(self.m, k=1)[:-1] - np.eye(self.m)[:-1]
        I = np.eye(self.m)
        G = np.vstack([np.kron(D, I), np.kron(I, D)])
        AtA = self.A.T @ self.A
        L = G.T @ G + 1e-3 * np.eye(self.m ** 2)
        scale = np.linalg.eigvalsh(AtA)[-1] / L.diagonal().mean()    # beta is relative
        self.R = np.linalg.solve(AtA + cfg.beta * scale * L, self.A.T)

    def _down(self, p):
        m = self.m
        return p.reshape(len(p), m, 2, m, 2).mean((2, 4)).reshape(len(p), -1).astype(float)

    @staticmethod
    def _real(d):
        d = d.reshape(len(d), -1)
        return np.concatenate([d.real, d.imag], 1).astype(float)

    def reconstruct(self, d):
        """Closed-form minimizer of Eq. (6) on the full grid."""
        p = (self._real(d) @ self.R.T).reshape(len(d), self.m, self.m)
        return p.repeat(2, 1).repeat(2, 2)

    def torch_operator(self):
        return torch.tensor(self.A, dtype=torch.float32)
