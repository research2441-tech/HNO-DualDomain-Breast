"""Quick checks: python test_smoke.py"""
import numpy as np
import torch
from scipy.special import hankel2
from config import Config
from data import Splits
from em_forward import MicrowaveModel
from evaluate import evaluate_inverse, evaluate_model
from make_dataset import generate
from metrics import localization
from thermal import simulate
from train import train


def test_field_against_analytic():
    """Line source in a homogeneous medium: E = -(j/4) H0^(2)(k r)."""
    cfg = Config()
    em = MicrowaveModel(cfg)
    one = np.ones((cfg.n, cfg.n))
    c = cfg.n // 2 * cfg.n + cfg.n // 2
    e = em.solve(10 * one, 0.1 * one, [c])[0].ravel()
    i = np.arange(cfg.n ** 2)
    r = np.hypot(i // cfg.n - cfg.n // 2, i % cfg.n - cfg.n // 2) * cfg.dx
    ok = (r > 0.01) & (r < 0.07)
    k = em.k0 * np.sqrt(10 - 1j * 0.1 / (em.w * 8.8541878128e-12))
    ref = -0.25j * hankel2(0, k * r[ok])
    err = np.linalg.norm(e[ok] - ref) / np.linalg.norm(ref)
    assert err < 0.10, err
    return err


def test_heat_uniform():
    """A uniform adipose plane must follow the Table 1 rise (0.4 deg C)."""
    cfg = Config()
    lab = np.ones((cfg.n, cfg.n), int)
    k = np.full(lab.shape, 0.21)
    f = simulate(cfg, lab, k, k / 0.99e-7, np.zeros(lab.shape))
    rise = float((f[-1] - f[0]).mean())
    assert abs(rise - 0.4) < 0.02, rise
    return rise


def test_metrics():
    cfg = Config()
    m = np.zeros((2, cfg.n, cfg.n))
    m[0, 20:25, 20:25] = 1
    r = localization(m.copy(), m, cfg)
    assert r["accuracy"] == r["dice"] == 1 and r["error_mm"] < 1e-9
    return r["accuracy"]


def test_pipeline():
    cfg = Config(n_samples=40, n_train=28, n_val=6, epochs=2, batch=7, inv_iters=3)
    sp = Splits(cfg, generate(cfg, verbose=False))
    for mode, op in [("dual", True), ("microwave", True), ("thermal", True), ("dual", False)]:
        net, _ = train(cfg, sp, mode, op, verbose=False)
        evaluate_model(cfg, sp, net.eval(), sweep=False)
    evaluate_inverse(cfg, sp, 3)
    return "ok"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"{name}: {fn()}")
