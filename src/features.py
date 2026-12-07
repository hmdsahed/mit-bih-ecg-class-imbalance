"""38 hand-crafted features per beat (33 waveform + 5 RR), as in the preprint."""
import numpy as np
import pandas as pd
import pywt

from .config import WIN_BEFORE

QRS_BEFORE, QRS_AFTER = 14, 15     # QRS proxy window around R peak
RR_COLS = ["rr_previous", "rr_next", "rr_median_previous_10",
           "rr_previous_ratio", "rr_next_ratio"]


def _wavelet_entropy(c):
    """Shannon entropy of normalised coefficient energy, per row."""
    e = c ** 2
    p = e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def waveform_features(segs):
    """segs: [n, 180] -> DataFrame with 33 columns."""
    X = np.asarray(segs, dtype=np.float64)
    f = {}
    # 6 amplitude / statistical
    f["max"] = X.max(1)
    f["min"] = X.min(1)
    f["range"] = f["max"] - f["min"]
    f["mean"] = X.mean(1)
    f["std"] = X.std(1)
    f["rms"] = np.sqrt((X ** 2).mean(1))
    # 4 QRS proxies (fixed window around R)
    q = X[:, WIN_BEFORE - QRS_BEFORE: WIN_BEFORE + QRS_AFTER + 1]
    f["qrs_max"] = q.max(1)
    f["qrs_min"] = q.min(1)
    f["qrs_range"] = f["qrs_max"] - f["qrs_min"]
    f["qrs_energy"] = (q ** 2).sum(1)
    # 3 derivative
    d = np.diff(X, axis=1)
    f["d_mean_abs"] = np.abs(d).mean(1)
    f["d_std"] = d.std(1)
    f["d_max_abs"] = np.abs(d).max(1)
    # 20 wavelet (db4, level 4): cA4, cD4, cD3, cD2, cD1 x 4 stats
    coeffs = pywt.wavedec(X, "db4", level=4, axis=1)
    for name, c in zip(["cA4", "cD4", "cD3", "cD2", "cD1"], coeffs):
        f[f"{name}_std"] = c.std(1)
        f[f"{name}_mean"] = c.mean(1)
        f[f"{name}_entropy"] = _wavelet_entropy(c)
        f[f"{name}_maxabs"] = np.abs(c).max(1)
    return pd.DataFrame(f)


def build_features(meta, segs):
    """Return the 38-column feature table (same row order as meta)."""
    wf = waveform_features(segs)
    return pd.concat([wf, meta[RR_COLS].reset_index(drop=True)], axis=1)


# Names of the 38 features, in order
FEATURE_COLS = list(waveform_features(np.zeros((1, 180))).columns) + RR_COLS
