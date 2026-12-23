"""Reconstruction, segmentation and localization metrics."""
import numpy as np
from scipy.ndimage import label, center_of_mass


def recon(pred, ref, mask):
    """MAE (Eq. 11), RMSE, maximum error and correlation inside the breast."""
    p, r = pred[mask], ref[mask]
    e = np.abs(p - r)
    return dict(mae=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())),
                max=float(e.max()), corr=float(np.corrcoef(p, r)[0, 1]))


def detect(prob, cfg):
    """Centre of the strongest detected region, or None."""
    lab, n = label(prob > cfg.p_thr)
    best, score = None, 0
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() >= cfg.min_pixels and prob[m].sum() > score:
            best, score = np.array(center_of_mass(prob * m)), prob[m].sum()
    return best


def localization(prob, lesion, cfg):
    """Case-level scores.

    A malignant case counts as found when a region is detected.  Localization
    accuracy is stricter: the detected centre must also lie within
    `max_dist_mm` of the true centre, and lesion-free cases must stay empty.
    """
    tp = fp = tn = fn = hit = 0
    dist, dice = [], []
    for p, m in zip(prob, lesion.astype(bool)):
        c = detect(p, cfg)
        if m.any():
            b = p > cfg.p_thr
            dice.append(2 * (b & m).sum() / (b.sum() + m.sum()))
            if c is None:
                fn += 1
                continue
            tp += 1
            r = np.linalg.norm(c - np.array(center_of_mass(m))) * cfg.dx * 1e3
            dist.append(r)
            hit += r <= cfg.max_dist_mm
        elif c is None:
            tn += 1
            hit += 1
        else:
            fp += 1

    def ratio(a, b):
        return float(a / b) if b else float("nan")
    n = tp + fp + tn + fn
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, accuracy=ratio(tp + tn, n),
                sensitivity=ratio(tp, tp + fn), specificity=ratio(tn, tn + fp),
                precision=ratio(tp, tp + fp), f1=ratio(2 * tp, 2 * tp + fp + fn),
                localization_accuracy=ratio(hit, n),
                dice=float(np.mean(dice)) if dice else float("nan"),
                error_mm=float(np.mean(dist)) if dist else float("nan"))
