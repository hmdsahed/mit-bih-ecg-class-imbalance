"""Mondejar-Guerra et al. 2019, ensemble of SVMs (Biomed Signal Process Control 47:41-48).

Independent Python 3 re-implementation of the feature definitions in the authors'
public code (github.com/mondejar/ecg-classification, python/, commit 1b94b7c):
load_MITBIH.py, features_ECG.py, train_SVM.py, aggregation_voting_strategies.py,
basic_fusion.py. What the code does, and we copy:

* MLII only, raw signal, baseline removed by two median filters (71, then 215 samples).
* R peak moved to the signal maximum within +-20 samples of the annotation ("maxRR").
* Beat window 90 samples before and after R (180 samples).
* RR positions = EVERY annotation in the .atr file (also non-beat ones such as '+'
  rhythm changes and '~' noise marks), as in load_signal(); only beats of classes
  N L R e j A a J S V E F are kept as samples.
* RR features: pre, post, local (mean of the last 10 pre-RR, this one included),
  global (mean of the pre-RR within the previous 5 min = 108,000 samples).
* norm_RR: each of the 4 divided by its mean over the WHOLE recording (test patient
  included). This is the "original" protocol; the strict one divides by the trailing
  5-min mean instead.
* Morphology descriptors: wavelet db1 level-3 approximation (23), HOS (skewness and
  kurtosis on 5 intervals, 10), "my morph" (4 distances to R), uniform LBP (59).
* One RBF SVM per descriptor, gamma = 1/n_features, class weight n / n_class,
  one-vs-one; votes = sum of sigmoid(decision) (ovo_voting_exp); fusion = product rule.
"""
import numpy as np
import pandas as pd
import pywt
import scipy.stats
from scipy.signal import medfilt

from .common import AAMI_MONDEJAR, keyed, lead, read_record

WIN_L = WIN_R = 90
SIZE_RR_MAX = 20
FS = 360
DESCRIPTORS = ("RR", "wvlt", "HOS", "myMorph", "lbp")
PUBLISHED_ENSEMBLE = ("RR", "wvlt", "HOS", "myMorph")   # Table 6, product rule


def _rr(pos):
    """compute_RR_intervals() of features_ECG.py, vectorised (sample units)."""
    pos = np.asarray(pos, float)
    pre = np.r_[0.0, np.diff(pos)]
    pre[0] = pre[1]
    post = np.r_[np.diff(pos), 0.0]
    post[-1] = post[-2]
    local = pd.Series(pre).rolling(10, min_periods=1).mean().to_numpy()
    glob = np.empty(len(pos))
    glob[0] = pre[0]
    cs = np.r_[0.0, np.cumsum(pre)]
    for i in range(1, len(pos)):           # mean of pre[j], j < i, with pos[i] - pos[j] < 108000
        j0 = np.searchsorted(pos, pos[i] - 108000, side="right")
        glob[i] = (cs[i] - cs[j0]) / (i - j0)
    return np.column_stack([pre, post, local, glob])


def wavelet(beat):
    return pywt.wavedec(beat, "db1", level=3)[0]


def hos(beat, n_intervals=6):
    lag = int(round(len(beat) / n_intervals))
    out = np.zeros(2 * (n_intervals - 1))
    for i in range(n_intervals - 1):
        p = lag * (i + 1)
        seg = beat[p - lag // 2: p + lag // 2]
        out[i] = np.nan_to_num(scipy.stats.skew(seg, 0, True))
        out[n_intervals - 1 + i] = np.nan_to_num(scipy.stats.kurtosis(seg, 0, False, True))
    return out


def my_morph(beat):
    r = (WIN_L + WIN_R) // 2
    rv = beat[r]
    xs = np.array([np.argmax(beat[0:40]), 75 + np.argmin(beat[75:85]),
                   95 + np.argmin(beat[95:105]), 150 + np.argmax(beat[150:180])], float)
    ys = beat[xs.astype(int)]
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = min(ys.min(), rv), max(ys.max(), rv)
    with np.errstate(divide="ignore", invalid="ignore"):
        rx, ry = (r - x_min) / (x_max - x_min), (rv - y_min) / (y_max - y_min)
        d = np.hypot(rx - (xs - x_min) / (x_max - x_min), ry - (ys - y_min) / (y_max - y_min))
    return np.nan_to_num(d)


_UNIFORM = np.array([0, 1, 2, 3, 4, 6, 7, 8, 12, 14, 15, 16, 24, 28, 30, 31, 32, 48, 56, 60, 62, 63, 64, 96,
                     112, 120, 124, 126, 127, 128, 129, 131, 135, 143, 159, 191, 192, 193, 195, 199, 207,
                     223, 224, 225, 227, 231, 239, 240, 241, 243, 247, 248, 249, 251, 252, 253, 254, 255])
_LUT = np.full(256, 58)
_LUT[_UNIFORM] = np.arange(len(_UNIFORM))


def uniform_lbp(beat, neigh=8):
    h = neigh // 2
    n = len(beat)
    c = beat[h:n - h]
    offs = list(range(-h, 0)) + list(range(1, h + 1))
    code = np.zeros(len(c), int)
    for o in offs:                          # first neighbour = most significant bit
        code = code * 2 + (c > beat[h + o:n - h + o]).astype(int)
    return np.bincount(_LUT[code], minlength=59).astype(float)


def build_record(record, raw_dir, label_map=AAMI_MONDEJAR):
    """Features of one record. Returns DataFrame (record, sample, symbol, rr4..., morph...)."""
    rec, samples, symbols = read_record(record, raw_dir)
    x = lead(rec) * 200.0                   # back to ADC-like units (the code reads integer csv values)
    base = medfilt(medfilt(x, 71), 215)
    x = x - base
    pos = samples.astype(int).copy()
    for i, p in enumerate(samples):         # maxRR: move to the maximum within +-20 samples
        if SIZE_RR_MAX < p < len(x) - SIZE_RR_MAX:
            pos[i] = p - SIZE_RR_MAX + int(np.argmax(x[p - SIZE_RR_MAX: p + SIZE_RR_MAX]))
    rr = _rr(pos)
    valid = np.array([s in label_map for s in symbols]) & (pos > WIN_L) & (pos < len(x) - WIN_R)
    beats = np.stack([x[p - WIN_L: p + WIN_R] for p in pos[valid]])
    cols = {f"rr_{n}": rr[valid, k] for k, n in enumerate(["pre", "post", "local", "global"])}
    feats = {"wvlt": np.stack([wavelet(b) for b in beats]),
             "HOS": np.stack([hos(b) for b in beats]),
             "myMorph": np.stack([my_morph(b) for b in beats]),
             "lbp": np.stack([uniform_lbp(b) for b in beats])}
    for name, F in feats.items():
        cols.update({f"{name}_{j}": F[:, j] for j in range(F.shape[1])})
    cols["t_s"] = pos[valid] / FS
    return keyed(record, samples[valid], symbol=symbols[valid], **cols)


def rr_matrix(df, norm):
    """8 RR features: 4 raw + 4 normalised. norm = 'global' (whole record) or 'causal' (trailing 5 min)."""
    raw = df[["rr_pre", "rr_post", "rr_local", "rr_global"]].to_numpy(float)
    out = np.empty_like(raw)
    for r, idx in df.groupby("record").indices.items():
        if norm == "global":
            out[idx] = raw[idx] / raw[idx].mean(0)
        else:
            t = df["t_s"].to_numpy()[idx]
            for k in range(4):
                m = pd.Series(raw[idx, k], index=pd.to_timedelta(t, unit="s")).rolling("300s", min_periods=1).mean()
                out[idx, k] = raw[idx, k] / m.to_numpy()
    return np.column_stack([raw, out])


def descriptor_matrix(df, name, norm):
    if name == "RR":
        return rr_matrix(df, norm)
    return df[[c for c in df.columns if c.startswith(name + "_")]].to_numpy(float)


def ovo_votes(decision, classes=(0, 1, 2, 3), n_classes=4):
    """ovo_voting_exp: each pair adds sigmoid(d) to its first class and sigmoid(-d) to its second.

    classes = the SVM's classes_ (sklearn orders the pairs (0,1), (0,2), ... over them); a class
    missing from the training data gets 0 votes.
    """
    classes = list(classes)
    votes = np.zeros((len(decision), n_classes))
    k = 0
    for i in range(len(classes) - 1):
        for j in range(i + 1, len(classes)):
            votes[:, classes[i]] += 1 / (1 + np.exp(-decision[:, k]))
            votes[:, classes[j]] += 1 / (1 + np.exp(decision[:, k]))
            k += 1
    return votes


def product_rule(vote_list):
    return np.prod(np.stack(vote_list), 0)
