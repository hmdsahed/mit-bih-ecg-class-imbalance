"""Feature additions tested in notebook 21 (all label-free).

* P-wave region features from the raw MLII signal (same filter + normalisation as notebook 05).
* Per-patient standardisation: each feature as (x - median) / IQR of the patient's first beats.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

FS = 360
P_START, P_END = 108, 18          # P region = [R - 300 ms, R - 50 ms)
P_POINTS = 10                     # 10 averaged points, 25 ms each
P_COLS = [f"p_shape_{i}" for i in range(1, P_POINTS)] + ["p_range", "p_peak_pos", "p_total_variation", "p_energy"]
_SOS = butter(4, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")


def filter_and_normalize(raw):
    """Notebook 05: 0.5-40 Hz zero-phase band-pass, then (x - median) / IQR over the recording."""
    x = sosfiltfilt(_SOS, np.asarray(raw, dtype=np.float64))
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return (x - med) / (q3 - q1)


def p_wave_features(sig, r_samples):
    """sig: filtered + normalised signal of one record (360 Hz). r_samples: R positions. Returns DataFrame (P_COLS)."""
    r = np.asarray(r_samples, dtype=int)
    n = P_START - P_END
    ok = (r - P_START >= 0) & (r - P_END <= len(sig))
    seg = np.full((len(r), n), np.nan)
    if ok.any():
        idx = r[ok][:, None] + np.arange(-P_START, -P_END)[None, :]
        seg[ok] = sig[idx]
    shape = seg.reshape(len(r), P_POINTS, n // P_POINTS).mean(axis=2)
    shape = (shape - shape[:, [0]])[:, 1:]                # relative to the start of the window (baseline); point 0 is then always 0
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)          # all-NaN rows at the record start
        rng = np.nanmax(seg, axis=1) - np.nanmin(seg, axis=1)
        peak = np.where(ok, np.argmax(np.nan_to_num(seg, nan=-np.inf), axis=1), np.nan)
        tv = np.abs(np.diff(seg, axis=1)).sum(axis=1)
        energy = ((seg - np.nanmean(seg, axis=1, keepdims=True)) ** 2).sum(axis=1)
    tv[~ok] = np.nan; energy[~ok] = np.nan
    out = np.c_[shape, rng, peak, tv, energy]
    return pd.DataFrame(out, columns=P_COLS)


def patient_standardize(X, unit, order, calib_beats=300):
    """Label-free per-patient (x - median) / IQR, statistics from each unit's first `calib_beats` beats in time order.

    X: DataFrame. unit: array of patient/record ids. order: array giving time order within a unit (e.g. sample).
    Causal apart from the calibration window: every beat after it is scaled with the same fixed numbers.
    """
    X = X.reset_index(drop=True)
    out = pd.DataFrame(np.nan, index=X.index, columns=X.columns, dtype=np.float64)
    unit = np.asarray(unit); order = np.asarray(order)
    for u in np.unique(unit):
        rows = np.flatnonzero(unit == u)
        rows = rows[np.argsort(order[rows], kind="stable")]
        win = X.iloc[rows[:calib_beats]].to_numpy(np.float64)
        med = np.nanmedian(win, axis=0)
        iqr = np.nanpercentile(win, 75, axis=0) - np.nanpercentile(win, 25, axis=0)
        iqr = np.where(np.isfinite(iqr) & (iqr > 1e-9), iqr, 1.0)
        out.iloc[rows] = (X.iloc[rows].to_numpy(np.float64) - med) / iqr
    return out.astype(np.float32)
