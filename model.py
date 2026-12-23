"""Dual-domain hierarchical neural operator (Eqs. 7-10)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralKernel(nn.Module):
    """Operator term K(H) of Eq. (8), parameterized by low Fourier modes."""

    def __init__(self, ch, modes):
        super().__init__()
        self.m = modes
        self.w = nn.Parameter(torch.randn(2, ch, ch, modes, modes, 2) / ch ** 1.5)

    def forward(self, x):
        h, w = x.shape[-2:]
        m = min(self.m, h // 2)
        X = torch.fft.rfft2(x, norm="ortho")
        W = torch.view_as_complex(self.w)[..., :m, :m]
        Y = torch.zeros_like(X)
        Y[..., :m, :m] = torch.einsum("bixy,ioxy->boxy", X[..., :m, :m], W[0])
        Y[..., -m:, :m] = torch.einsum("bixy,ioxy->boxy", X[..., -m:, :m], W[1])
        return torch.fft.irfft2(Y, s=(h, w), norm="ortho")


class Level(nn.Module):
    """H(l) = sigma( W H(l-1) + b + K(H(l-1)) ), Eq. (8), at one resolution.

    With operator=False the kernel K is replaced by a 3x3 convolution, which
    gives the plain CNN used for comparison.
    """

    def __init__(self, ch, modes, scale, operator=True):
        super().__init__()
        self.scale = scale
        self.W = nn.Conv2d(ch, ch, 1)
        self.K = SpectralKernel(ch, modes) if operator else nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(4, ch)
        self.mix = nn.Conv2d(2 * ch, ch, 3, padding=1)

    def forward(self, h):
        x = F.avg_pool2d(h, self.scale) if self.scale > 1 else h
        x = F.gelu(self.norm(self.W(x) + self.K(x)))
        if self.scale > 1:
            x = F.interpolate(x, size=h.shape[-2:], mode="bilinear", align_corners=False)
        return h + self.mix(torch.cat([h, x], 1))


class Branch(nn.Module):
    """Lifting, hierarchical levels and one physical read-out per level."""

    def __init__(self, c_in, cfg, operator=True):
        super().__init__()
        self.lift = nn.Conv2d(c_in, cfg.width, 3, padding=1)
        self.levels = nn.ModuleList(
            Level(cfg.width, cfg.modes[i], 2 ** i, operator) for i in range(cfg.levels))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(cfg.width, cfg.width, 1), nn.GELU(),
                          nn.Conv2d(cfg.width, 1, 1)) for _ in range(cfg.levels))

    def forward(self, x):
        h, outs = self.lift(x), []
        for lev, head in zip(self.levels, self.heads):
            h = lev(h)
            outs.append(head(h)[:, 0])
        return h, outs


class MicrowaveInput(nn.Module):
    """Maps (n_tx, n_rx) complex data to the image grid.

    Two channels hold the Born adjoint sum_ij conj(E_i E_j) d_ij; the others are
    a learned linear projection on a coarse grid.
    """

    def __init__(self, sens, n, learned=4, coarse=8):
        super().__init__()
        self.register_buffer("sens", torch.as_tensor(sens).flatten(0, 1))
        self.n, self.learned, self.coarse = n, learned, coarse
        self.lin = nn.Linear(2 * self.sens.shape[0], learned * coarse ** 2)

    def forward(self, d):
        d = d.flatten(1)
        bp = torch.einsum("bm,mxy->bxy", d, self.sens.conj()) / math.sqrt(d.shape[1])
        l = self.lin(torch.cat([d.real, d.imag], 1)).view(-1, self.learned, self.coarse, self.coarse)
        l = F.interpolate(l, size=(self.n, self.n), mode="bilinear", align_corners=False)
        return torch.cat([bp.real[:, None], bp.imag[:, None], l], 1)


class DualDomainHNO(nn.Module):
    """G_theta(S_mw, T_IR) -> (phase, alpha) with lesion probability.

    mode: "dual", "microwave" (gamma = 1) or "thermal" (gamma = 0).
    """

    def __init__(self, cfg, sens, mode="dual", operator=True):
        super().__init__()
        self.mode = mode
        self.inp = MicrowaveInput(sens, cfg.n)
        self.mw = Branch(6 + 3, cfg, operator)
        self.th = Branch(cfg.n_frames + 3, cfg, operator)
        self.norm_mw = nn.GroupNorm(1, cfg.width)
        self.norm_th = nn.GroupNorm(1, cfg.width)
        self.g = nn.Parameter(torch.tensor(math.log(cfg.gamma0 / (1 - cfg.gamma0))))
        self.cls = nn.Sequential(nn.Conv2d(cfg.width, cfg.width, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(cfg.width, 1, 1))
        nn.init.constant_(self.cls[-1].bias, -4.0)      # lesions are rare pixels
        c = torch.linspace(-1, 1, cfg.n)
        self.register_buffer("xy", torch.stack(torch.meshgrid(c, c, indexing="ij")))

    @property
    def gamma(self):
        if self.mode == "dual":
            return torch.sigmoid(self.g)
        return torch.ones_like(self.g) if self.mode == "microwave" else torch.zeros_like(self.g)

    def forward(self, d, frames, mask):
        aux = torch.cat([self.xy.expand(len(d), -1, -1, -1), mask[:, None]], 1)
        f_mw, phase = self.mw(torch.cat([self.inp(d), aux], 1))
        f_th, alpha = self.th(torch.cat([frames, aux], 1))
        g = self.gamma
        fused = g * self.norm_mw(f_mw) + (1 - g) * self.norm_th(f_th)      # Eq. (9)
        z = self.cls(fused)[:, 0]
        return dict(phase=phase, alpha=alpha, logit=z)                     # P = sigmoid(z), Eq. (10)
