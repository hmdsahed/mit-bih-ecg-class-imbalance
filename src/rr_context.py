"""Causal RR features for notebook 26 (all label-free, computed per record from the annotation times).

RR intervals are taken between consecutive anchor beats (cfg.RR_ANCHOR_SYMBOLS), as in notebook 23.
"pre" = RR ending at this beat, "post" = RR starting at it (needs the next beat, as in every paper),
"local" = mean of the last 10 pre-RR (this one included).

Feature groups (each a log ratio or a clipped z-score, so the scale is patient-free):
* median5   : notebook 23's 5 ratios, but "avg" = running MEDIAN of pre-RR over the trailing 5 min.
* irr3      : how irregular the rhythm was just BEFORE this beat (last 32 RR, this beat excluded):
              coefficient of variation (SD / mean), RMSSD / mean, and z = (pre - mean) / SD.
              In atrial fibrillation every RR differs, so an early beat gives a small z; before an
              isolated S beat the rhythm is regular, so an early beat gives a large z.
* saenz6    : Saenz-Cogollo 2020 RR set with their 32-beat running buffer (this beat included):
              RR0/avg, tRR0 = (RR0 - avg) / SD, RR-1/avg, RR-1/RR0, RR+1/avg, RR+1/RR0.
"""
import numpy as np
import pandas as pd

LOG_LO, LOG_HI = 0.1, 10.0      # ratios are clipped to [0.1, 10] before the log (as notebook 23)
Z_CLIP = 10.0
NAMES = {
    "median5": ["pre/med", "post/med", "local/med", "pre/local", "post/pre"],
    "irr3": ["log_cv32", "log_rmssd32", "z32"],
    "saenz6": ["RR0/avg32", "tRR0", "RR-1/avg32", "RR-1/RR0", "RR+1/avg32", "RR+1/RR0"],
}


def _log_ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.asarray(a, float) / np.asarray(b, float)
    r = np.where(np.isfinite(r) & (r > 0), r, 1.0)
    return np.log(np.clip(r, LOG_LO, LOG_HI))


def _z(x, m, s):
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.asarray(x, float) - m) / s
    return np.clip(np.where(np.isfinite(z), z, 0.0), -Z_CLIP, Z_CLIP)


def record_features(samples, fs, window_s=300, local_beats=10, buf=32):
    """samples: anchor-beat positions of one record (increasing). Returns DataFrame, one row per anchor."""
    s = np.asarray(samples, np.int64)
    assert np.all(np.diff(s) > 0)
    rr = np.diff(s) / fs
    pre, post = np.r_[np.nan, rr], np.r_[rr, np.nan]
    P = pd.Series(pre)
    local = P.rolling(local_beats, min_periods=1).mean().to_numpy()
    med = pd.Series(pre, index=pd.to_timedelta(s / fs, unit="s")).rolling(f"{window_s}s", min_periods=1).median().to_numpy()

    # irregularity of the rhythm BEFORE this beat: last `buf` pre-RR, this beat's pre-RR excluded (shift 1)
    prev = P.shift(1)
    m_prev = prev.rolling(buf, min_periods=3).mean().to_numpy()
    sd_prev = prev.rolling(buf, min_periods=3).std(ddof=1).to_numpy()
    rmssd = np.sqrt((prev.diff() ** 2).rolling(buf - 1, min_periods=2).mean()).to_numpy()
    cv = np.where(m_prev > 0, sd_prev / m_prev, np.nan)
    rm = np.where(m_prev > 0, rmssd / m_prev, np.nan)
    eps = 1e-3
    log_cv = np.log(np.where(np.isfinite(cv), cv, np.nanmedian(cv) if np.isfinite(cv).any() else 0.05) + eps)
    log_rm = np.log(np.where(np.isfinite(rm), rm, np.nanmedian(rm) if np.isfinite(rm).any() else 0.05) + eps)

    # Saenz-Cogollo: running buffer of 32 pre-RR, this beat included; RR-1 = previous pre-RR
    m32 = P.rolling(buf, min_periods=1).mean().to_numpy()
    sd32 = P.rolling(buf, min_periods=2).std(ddof=1).to_numpy()
    rr_m1 = P.shift(1).to_numpy()

    out = pd.DataFrame({
        "sample": s,
        # median5
        "pre/med": _log_ratio(pre, med), "post/med": _log_ratio(post, med), "local/med": _log_ratio(local, med),
        "pre/local": _log_ratio(pre, local), "post/pre": _log_ratio(post, pre),
        # irr3
        "log_cv32": log_cv, "log_rmssd32": log_rm, "z32": _z(pre, m_prev, sd_prev),
        # saenz6
        "RR0/avg32": _log_ratio(pre, m32), "tRR0": _z(pre, m32, sd32), "RR-1/avg32": _log_ratio(rr_m1, m32),
        "RR-1/RR0": _log_ratio(rr_m1, pre), "RR+1/avg32": _log_ratio(post, m32), "RR+1/RR0": _log_ratio(post, pre),
    })
    return out
