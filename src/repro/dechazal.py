"""de Chazal, O'Dwyer & Reilly 2004, linear discriminants (IEEE TBME 51(7):1196-1206).

No public code. Our re-implementation follows the paper's feature groups, with one
simplification that we disclose: the paper places its morphology windows with
ecgpuwave fiducial points (QRS onset/offset, T-wave end). We use fixed windows
around the annotated R peak instead, and estimate QRS width from the signal.

* Preprocessing: baseline = median filter 200 ms then 600 ms, subtracted; 12-tap
  low-pass FIR at 35 Hz (paper). Both leads (MLII + the second lead), as the paper.
* RR features (seconds): pre-RR, post-RR, average RR, local average RR.
  - original (paper): average = mean RR of the whole recording; local = mean of the
    10 RR intervals around the beat (5 before, 5 after; uses future beats).
  - strict: average = mean RR over the trailing 5 min; local = mean of the previous 10.
* Interval feature: QRS width (time the |signal| stays above 30% of the R amplitude).
* Morphology per lead: 10 samples from R-100 ms to R+100 ms (QRS), 9 samples from
  R+150 ms to R+500 ms (T wave).
* Classifier: linear discriminant analysis with equal class priors (the paper weights
  the likelihood so each class counts equally). Decision = most likely class.
"""
import numpy as np
import pandas as pd
from scipy.signal import firwin, filtfilt, medfilt

from .common import AAMI_STANDARD, BEAT_SYMBOLS, keyed, lead, read_record, second_lead

FS = 360
QRS_T = np.linspace(-0.100, 0.100, 10)
T_T = np.linspace(0.150, 0.500, 9)


def _odd(n):
    n = int(round(n))
    return n + 1 - n % 2


def preprocess(x):
    base = medfilt(medfilt(x, _odd(0.2 * FS)), _odd(0.6 * FS))
    b = firwin(12, 35, fs=FS)
    return filtfilt(b, [1.0], x - base)


def qrs_width(x, r, max_half=int(0.12 * FS)):
    seg = np.abs(x[max(r - max_half, 0): r + max_half])
    amp = np.abs(x[r])
    if amp <= 0 or len(seg) == 0:
        return 0.0
    above = seg >= 0.3 * amp
    c = min(max_half, r)
    lo = c
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = c
    while hi < len(seg) - 1 and above[hi + 1]:
        hi += 1
    return (hi - lo) / FS


def build_record(record, raw_dir):
    """Per-beat raw ingredients; RR averages are added later by rr_features(kind)."""
    rec, samples, symbols = read_record(record, raw_dir)
    xa, xb = preprocess(lead(rec)), preprocess(second_lead(rec))
    anchor = np.isin(symbols, list(BEAT_SYMBOLS))
    s, sym = samples[anchor], symbols[anchor]
    rr = np.diff(s) / FS
    pre, post = np.r_[np.nan, rr], np.r_[rr, np.nan]
    pre[0], post[-1] = pre[1], post[-2]
    margin = int(0.5 * FS) + 1
    keep = np.isin(sym, list(AAMI_STANDARD)) & (s - margin >= 0) & (s + margin < len(xa))
    idx = np.flatnonzero(keep)
    qa = np.stack([xa[s[idx][:, None] + np.round(QRS_T * FS).astype(int)]]).squeeze(0)
    ta = xa[s[idx][:, None] + np.round(T_T * FS).astype(int)]
    qb = xb[s[idx][:, None] + np.round(QRS_T * FS).astype(int)]
    tb = xb[s[idx][:, None] + np.round(T_T * FS).astype(int)]
    cols = {"pre": pre[idx], "post": post[idx], "t_s": s[idx] / FS,
            "qrsw_a": [qrs_width(xa, r) for r in s[idx]], "qrsw_b": [qrs_width(xb, r) for r in s[idx]]}
    for name, M in [("qa", qa), ("ta", ta), ("qb", qb), ("tb", tb)]:
        cols.update({f"{name}{j}": M[:, j] for j in range(M.shape[1])})
    # RR context over ALL anchors, then picked at kept beats
    t_all = s / FS
    cols["avg_global"] = np.full(len(idx), np.mean(rr))
    cols["avg_causal"] = pd.Series(pre, index=pd.to_timedelta(t_all, unit="s")).rolling("300s", min_periods=1).mean().to_numpy()[idx]
    cols["local_centered"] = pd.Series(pre).rolling(10, center=True, min_periods=1).mean().to_numpy()[idx]
    cols["local_causal"] = pd.Series(pre).rolling(10, min_periods=1).mean().to_numpy()[idx]
    return keyed(record, s[idx], symbol=sym[idx], **cols)


def feature_matrix(df, rr):
    """rr = 'global' (paper) or 'causal' (strict)."""
    avg = df["avg_global"] if rr == "global" else df["avg_causal"]
    loc = df["local_centered"] if rr == "global" else df["local_causal"]
    morph = [c for c in df.columns if c[:2] in ("qa", "ta", "qb", "tb") and c[2:].isdigit()]
    X = np.column_stack([df["pre"], df["post"], avg, loc, df["qrsw_a"], df["qrsw_b"], df[morph].to_numpy()])
    return X.astype(float)
