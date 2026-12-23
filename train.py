"""Train one model.

    python train.py --data data.npz --mode dual
    python train.py --data data.npz --mode dual --cnn       # CNN comparison
"""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from config import Config
from data import Splits
from inverse import PhaseOperator, lap
from model import DualDomainHNO


def physics_terms(cfg, sp, out, b, A):
    """Soft constraints from wave propagation and heat diffusion."""
    phase = out["phase"][-1] * sp.phase_scale * b["mask"]
    x = F.avg_pool2d(phase[:, None], 2).flatten(1)
    y = b["d"].flatten(1)
    em = F.mse_loss(x @ A.T, torch.cat([y.real, y.imag], 1))
    # dT/dt - alpha lap(T) must not depend on time for a steady heat source
    al = (out["alpha"][-1] * sp.alpha_scale + sp.alpha_mean) * 1e-7
    T, step = b["clean"], cfg.t_total / (cfg.n_frames - 1)
    r = torch.stack([(T[:, i + 1] - T[:, i]) / step - al * lap((T[:, i + 1] + T[:, i]) / 2, cfg.dx)
                     for i in range(cfg.n_frames - 1)], 1) * 1e3
    heat = ((r - r.mean(1, keepdim=True)) ** 2 * b["mask"][:, None]).mean()
    return em + heat


def loss_fn(cfg, sp, out, b, A):
    m, area = b["mask"], b["mask"].sum()
    lp = sum((((p - b["phase"]) ** 2) * m).sum() / area for p in out["phase"]) / len(out["phase"])
    la = sum((((p - b["alpha"]) ** 2) * m).sum() / area for p in out["alpha"]) / len(out["alpha"])
    z, y = out["logit"], b["lesion"]
    bce = (F.binary_cross_entropy_with_logits(z, y, reduction="none",
                                              pos_weight=torch.tensor(5.0)) * m).sum() / area
    p = torch.sigmoid(z) * m
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return cfg.w_phase * lp + cfg.w_alpha * la + cfg.w_seg * (bce + dice) \
        + cfg.w_phys * physics_terms(cfg, sp, out, b, A)


def take(t, i):
    return {k: v[i] for k, v in t.items()}


def train(cfg, sp, mode="dual", operator=True, verbose=True):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net = DualDomainHNO(cfg, sp.raw["sens"], mode, operator)
    d0, _ = sp.measurements("train", snr_db=60)
    A = PhaseOperator(cfg, sp.raw["phase"][sp.idx["train"]], d0).torch_operator()
    val = sp.tensors("val", seed=10 ** 6)
    n, steps = len(sp.idx["train"]), -(-len(sp.idx["train"]) // cfg.batch)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.15)
    best, state, hist, t0 = np.inf, None, [], time.time()
    for ep in range(cfg.epochs):
        net.train()
        tr = sp.tensors("train", seed=ep)               # new noise in every epoch
        tot = 0.0
        for i in np.array_split(rng.permutation(n), steps):
            b = augment(take(tr, torch.as_tensor(i)))
            opt.zero_grad()
            loss = loss_fn(cfg, sp, net(b["d"], b["frames"], b["mask"]), b, A)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(i) / n
        net.eval()
        with torch.no_grad():
            v = np.mean([loss_fn(cfg, sp, net(*[val[k][j:j + 50] for k in ("d", "frames", "mask")]),
                                 take(val, slice(j, j + 50)), A).item()
                         for j in range(0, len(val["mask"]), 50)])
        hist.append((tot, float(v)))
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
        if verbose and (ep % 5 == 0 or ep == cfg.epochs - 1):
            print(f"epoch {ep + 1:3d}  train {tot:.4f}  val {v:.4f}  gamma {net.gamma.item():.3f}  "
                  f"{time.time() - t0:.0f} s", flush=True)
    net.load_state_dict(state)
    return net, hist


def augment(b):
    """Identity.  Image-space flips are not applied because the antenna ring
    would have to be permuted with them; edit here to add augmentation."""
    return b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.npz")
    ap.add_argument("--mode", choices=["dual", "microwave", "thermal"], default="dual")
    ap.add_argument("--cnn", action="store_true")
    ap.add_argument("--epochs", type=int, default=Config.epochs)
    a = ap.parse_args()
    cfg = Config(epochs=a.epochs)
    net, hist = train(cfg, Splits(cfg, a.data), a.mode, not a.cnn)
    name = ("cnn_" if a.cnn else "hno_") + a.mode
    torch.save(dict(state=net.state_dict(), mode=a.mode, operator=not a.cnn, cfg=cfg.to_dict()), name + ".pt")
    json.dump(hist, open(name + "_history.json", "w"))
    print("saved", name + ".pt")
