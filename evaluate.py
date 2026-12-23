"""Evaluate trained models on the test split and write results.json.

    python evaluate.py --data data.npz hno_dual.pt hno_microwave.pt hno_thermal.pt cnn_dual.pt
"""
import argparse
import json
import time
import numpy as np
import torch
from config import Config, TISSUES
from data import Splits
from inverse import PhaseOperator, thermal_inverse
from metrics import recon, localization
from model import DualDomainHNO


def predict(net, sp, snr_db=None, seed=2 * 10 ** 6):
    t = sp.tensors("test", snr_db, seed)
    ph, al, pr = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for j in range(0, len(t["mask"]), 25):
            o = net(*[t[k][j:j + 25] for k in ("d", "frames", "mask")])
            ph.append(torch.stack(o["phase"], 1))
            al.append(torch.stack(o["alpha"], 1))
            pr.append(torch.sigmoid(o["logit"]) * t["mask"][j:j + 25])
    sec = (time.time() - t0) / len(t["mask"])
    return (torch.cat(ph).numpy() * sp.phase_scale,
            torch.cat(al).numpy() * sp.alpha_scale + sp.alpha_mean, torch.cat(pr).numpy(), sec)


def evaluate_model(cfg, sp, net, sweep=True):
    i, r = sp.idx["test"], sp.raw
    m, lab = r["mask"][i], r["labels"][i]
    phase, alpha, prob, sec = predict(net, sp)
    res = dict(gamma=net.gamma.item(), seconds_per_sample=sec,
               parameters=sum(p.numel() for p in net.parameters()),
               phase_deg=recon(phase[:, -1], r["phase"][i], m),
               alpha_1e7=recon(alpha[:, -1], r["alpha"][i], m),
               localization=localization(prob, r["lesion"][i], cfg))
    res["levels"] = [dict(phase_mae=recon(phase[:, l], r["phase"][i], m)["mae"],
                          alpha_mae=recon(alpha[:, l], r["alpha"][i], m)["mae"])
                     for l in range(cfg.levels)]
    res["tissue_mean_abs_phase"] = {
        TISSUES[t]: dict(reference=float(np.abs(r["phase"][i][lab == t]).mean()),
                         reconstructed=float(np.abs(phase[:, -1][lab == t]).mean()))
        for t in range(1, 5) if (lab == t).any()}
    if sweep:
        res["noise_sweep"] = {}
        for snr in range(10, 41, 5):
            p, _, q, _ = predict(net, sp, snr)
            res["noise_sweep"][snr] = dict(
                phase_mae=recon(p[:, -1], r["phase"][i], m)["mae"],
                localization_accuracy=localization(q, r["lesion"][i], cfg)["localization_accuracy"])
    return res


def evaluate_inverse(cfg, sp, n_thermal=30):
    """Regularized reconstructions of Eqs. (5) and (6) on the test split."""
    tr, i, r = sp.idx["train"], sp.idx["test"], sp.raw
    op = PhaseOperator(cfg, r["phase"][tr], sp.measurements("train", 60)[0])
    d, fr = sp.measurements("test", seed=2 * 10 ** 6)
    m = r["mask"][i]
    out = dict(phase_deg=recon(op.reconstruct(d), r["phase"][i], m))
    k = i[:n_thermal]
    mk = r["mask"][k]
    a, T = thermal_inverse(cfg, torch.tensor(fr[:len(k)]), torch.tensor(mk.astype(np.float32)))
    out["alpha_1e7"] = recon(a.numpy(), r["alpha"][k], mk)
    M = np.broadcast_to(mk[:, None], T.shape)
    out["temperature_C"] = recon(T.numpy(), r["frames"][k], M)
    return out


def load(path, sp):
    c = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**c["cfg"])
    net = DualDomainHNO(cfg, sp.raw["sens"], c["mode"], c["operator"])
    net.load_state_dict(c["state"])
    return net.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    ap.add_argument("--data", default="data.npz")
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    cfg = Config()
    sp = Splits(cfg, a.data)
    res = {"inverse_eq5_eq6": evaluate_inverse(cfg, sp)}
    for p in a.models:
        res[p.rsplit("/", 1)[-1][:-3]] = evaluate_model(cfg, sp, load(p, sp))
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))
