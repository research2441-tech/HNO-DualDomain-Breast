"""Loading, noise and normalization.  Statistics come from the training split."""
import numpy as np
import torch
from em_forward import add_noise, differential


class Splits:
    def __init__(self, cfg, path_or_dict):
        raw = np.load(path_or_dict) if isinstance(path_or_dict, str) else path_or_dict
        self.raw = {k: raw[k] for k in (raw.files if hasattr(raw, "files") else raw)}
        n = len(self.raw["phase"])
        a, b = (int(round(n * f / cfg.n_samples)) for f in (cfg.n_train, cfg.n_train + cfg.n_val))
        self.idx = dict(train=np.arange(a), val=np.arange(a, b), test=np.arange(b, n))
        self.cfg = cfg
        tr, m = self.idx["train"], self.raw["mask"][:a]
        self.phase_scale = float(self.raw["phase"][tr][m].std())
        self.alpha_mean = float(self.raw["alpha"][tr][m].mean())
        self.alpha_scale = float(self.raw["alpha"][tr][m].std())
        d = differential_batch(self.raw["s_abn"][tr], self.raw["s_ref"][tr])
        self.d_scale = float(np.sqrt(np.mean(np.abs(d) ** 2)))

    def measurements(self, split, snr_db=None, seed=0):
        """Noisy differential scattering data and thermograms."""
        i, rng = self.idx[split], np.random.default_rng(seed)
        snr = self.cfg.snr_db if snr_db is None else snr_db
        s = np.stack([add_noise(x, snr, rng) for x in self.raw["s_abn"][i]])
        d = differential_batch(s, self.raw["s_ref"][i]) / self.d_scale
        fr = self.raw["frames"][i]
        return d.astype(np.complex64), (fr + self.cfg.netd * rng.standard_normal(fr.shape)).astype(np.float32)

    def tensors(self, split, snr_db=None, seed=0):
        i = self.idx[split]
        d, fr = self.measurements(split, snr_db, seed)
        x = fr.copy()
        x[:, 1:] = (fr[:, 1:] - fr[:, :1]) / 0.3          # rise since the first frame
        x[:, 0] = (fr[:, 0] - 33.0) / 0.3
        m = self.raw["mask"][i].astype(np.float32)
        r = self.raw
        return dict(d=torch.tensor(d), frames=torch.tensor(x * m[:, None]), mask=torch.tensor(m),
                    phase=torch.tensor(r["phase"][i] / self.phase_scale),
                    alpha=torch.tensor((r["alpha"][i] - self.alpha_mean) / self.alpha_scale),
                    lesion=torch.tensor(r["lesion"][i].astype(np.float32)),
                    clean=torch.tensor(r["frames"][i]))


def differential_batch(s_abn, s_ref):
    return np.stack([differential(a, b) for a, b in zip(s_abn, s_ref)])
