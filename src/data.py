"""Download MIT-BIH, filter, normalise and segment beats."""
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt

from .config import (AAMI, FS, LEAD, RAW_DIR, RECORDS, RR_ANCHOR_SYMBOLS,
                     SUBJECT_OF, WIN_AFTER, WIN_BEFORE)


def download_mitdb(dest=RAW_DIR):
    """Download all 48 records from PhysioNet (skips if already there)."""
    dest.mkdir(parents=True, exist_ok=True)
    if len(list(dest.glob("*.atr"))) >= 48:
        print(f"MIT-BIH already in {dest}")
        return
    wfdb.dl_database("mitdb", dl_dir=str(dest))
    print(f"Downloaded to {dest}")


def bandpass(x, fs=FS, low=0.5, high=40.0, order=4):
    """4th-order Butterworth band-pass, zero phase (sosfiltfilt)."""
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def robust_normalise(x):
    """(x - median) / IQR, per recording."""
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return (x - med) / (q3 - q1)


def load_record(record, raw_dir=RAW_DIR):
    """Return (filtered+normalised MLII signal, annotation sample idx, symbols)."""
    rec = wfdb.rdrecord(str(raw_dir / str(record)))
    if LEAD not in rec.sig_name:
        raise ValueError(f"Record {record} has no {LEAD} lead")
    sig = rec.p_signal[:, rec.sig_name.index(LEAD)]
    sig = robust_normalise(bandpass(sig))
    ann = wfdb.rdann(str(raw_dir / str(record)), "atr")
    return sig, np.asarray(ann.sample), np.asarray(ann.symbol)


def rr_features(samples, fs=FS):
    """5 RR features (seconds) for each anchor beat, in order.

    rr_previous, rr_next, rr_median_previous_10 (median of the 10 RR
    intervals ending at this beat), and the two ratios to that median.
    Boundary beats get NaN (imputed later, on training data only).
    """
    rr = np.diff(samples) / fs
    rr_prev = np.r_[np.nan, rr]
    rr_next = np.r_[rr, np.nan]
    med10 = pd.Series(rr_prev).rolling(10, min_periods=1).median().to_numpy()
    return pd.DataFrame({
        "rr_previous": rr_prev,
        "rr_next": rr_next,
        "rr_median_previous_10": med10,
        "rr_previous_ratio": rr_prev / med10,
        "rr_next_ratio": rr_next / med10,
    })


def segment_record(record, raw_dir=RAW_DIR):
    """Beats of one record -> (meta DataFrame incl. RR features, segments array).

    Only AAMI N/S/V/F beats are kept as targets; Q-class beats are used
    only as RR anchors. Beats whose 180-sample window crosses the
    recording edge are dropped.
    """
    sig, samples, symbols = load_record(record, raw_dir)

    is_anchor = np.isin(symbols, list(RR_ANCHOR_SYMBOLS))
    a_samples, a_symbols = samples[is_anchor], symbols[is_anchor]
    rr = rr_features(a_samples)

    keep = np.isin(a_symbols, list(AAMI))
    keep &= (a_samples - WIN_BEFORE >= 0) & (a_samples + WIN_AFTER <= len(sig))
    idx = a_samples[keep]

    segs = np.stack([sig[s - WIN_BEFORE: s + WIN_AFTER] for s in idx]).astype(np.float32)
    meta = pd.DataFrame({
        "record": record,
        "subject": SUBJECT_OF[record],
        "sample": idx,
        "symbol": a_symbols[keep],
        "label": [AAMI[s] for s in a_symbols[keep]],
    })
    meta = pd.concat([meta, rr[keep].reset_index(drop=True)], axis=1)
    return meta, segs


def build_dataset(records=RECORDS, raw_dir=RAW_DIR, verbose=True):
    """Segment all records. Returns (meta DataFrame, segments [n, 180])."""
    metas, segs = [], []
    for i, r in enumerate(records, 1):
        m, s = segment_record(r, raw_dir)
        metas.append(m)
        segs.append(s)
        if verbose:
            print(f"{r}: {len(m):5d}", end="\n" if i % 8 == 0 else " | ")
    if verbose:
        print()
    return pd.concat(metas, ignore_index=True), np.concatenate(segs)
