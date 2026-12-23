"""Generate the paired microwave / thermal simulation set.

    python make_dataset.py --out data.npz
"""
import argparse
import time
import numpy as np
from config import Config, NORMAL
import phantom as ph
from em_forward import MicrowaveModel, phase_anomaly
from thermal import simulate


def generate(cfg, verbose=True):
    rng = np.random.default_rng(cfg.seed)
    em = MicrowaveModel(cfg)
    keys = ["labels", "lesion", "mask", "s_abn", "s_ref", "phase", "alpha", "frames"]
    out = {k: [] for k in keys}
    t0 = time.time()
    for i in range(cfg.n_samples):
        lab, ref, lesion = ph.make_phantom(cfg, rng)
        var = ph.texture(cfg, rng)
        e_ref = em.solve(*ph.dielectric(cfg, ref))
        e_abn = em.solve(*ph.dielectric(cfg, lab, var))
        mask = lab > 0
        k, rho_c, alpha = ph.thermal_properties(cfg, lab, var)
        row = dict(labels=lab.astype(np.uint8), lesion=lesion, mask=mask,
                   s_abn=em.scattering(e_abn).astype(np.complex64),
                   s_ref=em.scattering(e_ref).astype(np.complex64),
                   phase=(phase_anomaly(e_abn, e_ref) * mask).astype(np.float32),
                   alpha=(alpha * 1e7).astype(np.float32),
                   frames=simulate(cfg, lab, k, rho_c, var).astype(np.float32))
        for key in keys:
            out[key].append(row[key])
        if verbose and (i + 1) % 100 == 0:
            print(f"{i + 1}/{cfg.n_samples} samples, {time.time() - t0:.0f} s", flush=True)
    data = {k: np.stack(v) for k, v in out.items()}
    # Born sensitivity of a homogeneous breast, used by the adjoint input layer
    disc = np.hypot(*ph.grid(cfg)) < 0.056
    g = em.green_products(*ph.dielectric(cfg, disc * NORMAL))
    data["sens"] = (g / np.abs(g[..., disc]).mean()).astype(np.complex64)
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data.npz")
    ap.add_argument("--samples", type=int, default=Config.n_samples)
    a = ap.parse_args()
    d = generate(Config(n_samples=a.samples))
    np.savez_compressed(a.out, **d)
    print("saved", a.out, {k: v.shape for k, v in d.items()})
