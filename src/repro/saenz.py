"""Saenz-Cogollo & Agelli 2020, random forest on MI-selected features (Algorithms 13(4):75).

Two paths:

1. `extract_own()`: our own re-implementation (no code copied) of the feature definitions
   in the authors' public repository (github.com/crs4/rf-ecg-heartbeat-classification,
   commit c6c615a): rr_features.py, pqrs_features.py, modejarguerra_features.py, step1-4.
   Tested in this repo.
2. `extract_authors()`: imports the authors' own extractors from a clone of that repo
   (GPL-3.0, cloned at run time, nothing copied here). Optional cross-check that you run
   yourself (notebook 24, last section).

What their pipeline does, and we reproduce:
* Channel 0 of each record (MLII except record 114, where channel 0 is V5), zero-padded to
  whole seconds and resampled to 150 Hz (scipy.signal.resample).
* Every annotation with a symbol is kept in the label list. Non-beat marks (e.g. '+'
  rhythm change, '~' noise) are skipped as samples, but RR intervals are taken between
  consecutive entries of the full list, so those marks also split RR intervals.
* 32-beat running buffers (means and SDs used to normalise features) are created once per
  data set, so they carry over from one record to the next. Normalisation is causal:
  only the current and previous beats (RR+1 needs the next beat).
* Features as in their construct_vectors(): 9 RR, 26 fiducial-point (QRS widths, P/Q/R/S
  amplitudes, slope, and their ratios to the 32-beat mean), and Mondejar-Guerra descriptors
  on a 76-sample window (wavelet 10, HOS 10, my-morph 4, Hermite 15, uniform LBP 59; 133 in total).
* Ranking by mutual information (sklearn, random_state 42) on DS1 N/S/V beats. Random
  forest (sklearn defaults, random_state 42) on the top k features, 5 classes (Q kept).
  Paper/code: k = 6 (read from the DS2 accuracy curve), 40 trees (DS1 leave-one-patient-out).
"""
import math
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import scipy.stats
import wfdb
from numpy.polynomial.hermite import hermfit
from scipy import signal as sps

from .mondejar import _LUT

REPO_URL = "https://github.com/crs4/rf-ecg-heartbeat-classification.git"
COMMIT = "c6c615a63e82e2ea49857c60f2bc5bd1a9d507e3"
FS_NEW = 150
N_SYM = {"N", "R", "L", ".", "e", "j", "n"}
S_SYM = {"S", "A", "a", "J"}
V_SYM = {"V", "E"}
F_SYM = {"F"}
Q_SYM = {"P", "/", "U", "f", "Q"}


def their_class(sym):
    for c, s in (("N", N_SYM), ("S", S_SYM), ("V", V_SYM), ("F", F_SYM), ("Q", Q_SYM)):
        if sym in s:
            return c
    return "?"


def read_record(record, raw_dir):
    rec = wfdb.rdrecord(str(Path(raw_dir) / str(record)))
    ann = wfdb.rdann(str(Path(raw_dir) / str(record)), "atr")
    data = rec.p_signal[:, 0]
    duration = len(data) / rec.fs
    xo = np.zeros(int(np.ceil(duration) * rec.fs))
    xo[:len(data)] = data
    xr = sps.resample(xo, int(np.ceil(duration) * FS_NEW))
    labels = [{"time": int(s) / rec.fs, "sample": int(s), "symbol": sym}
              for s, sym in zip(ann.sample, ann.symbol) if len(sym) > 0]
    return xr, labels


class Buf:
    """Running buffer of the last `size` values (their SignalBuffer: mean of what is there,
    sample SD, 0 when fewer than 2 values)."""
    def __init__(self, size=32):
        self.q = deque(maxlen=size)

    def push(self, x):
        self.q.append(float(x))

    def mean(self):
        return sum(self.q) / len(self.q) if self.q else 0.0

    def std(self):
        return float(np.std(self.q, ddof=1)) if len(self.q) > 1 else 0.0


def safe_norm(x, m):
    if x == m and x != 0:
        return 1.0
    if m == 0:
        return x
    return x / m


def rr_features(labels, i, buf):
    t = lambda k: labels[k]["time"]
    prev2 = 0.0 if i < 2 else t(i - 2)
    last = 0.0 if i == 0 else t(i - 1)
    nxt = t(len(labels) - 1) if i + 1 == len(labels) else t(i + 1)
    prev_rr, cur_rr, next_rr = last - prev2, t(i) - last, nxt - t(i)
    buf.push(cur_rr)
    avg, sd = buf.mean(), buf.std()
    return {"RR0": cur_rr, "RR-1": prev_rr, "RR+1": next_rr, "RR0/avgRR": safe_norm(cur_rr, avg),
            "tRR0": 0.0 if sd == 0 else (cur_rr - avg) / sd, "RR-1/avgRR": safe_norm(prev_rr, avg),
            "RR-1/RR0": safe_norm(prev_rr, cur_rr), "RR+1/avgRR": safe_norm(next_rr, avg),
            "RR+1/RR0": safe_norm(next_rr, cur_rr)}


MORPH_BUFS = ["P", "R", "Q", "S", "PR", "QS", "QRS", "QRS2", "QRS4", "slope", "PQ", "RQ", "RS"]


def qrs_features(sig, beat_time, bufs):
    """Fiducial-point features on the 96 samples ending 40 samples after the beat."""
    fs, dt = FS_NEW, 1 / FS_NEW
    b = int(beat_time * 150)
    raw = np.array([sig[n] for n in range(b - 56, b + 40)], np.float32)    # python indexing, as theirs
    x = (raw - raw.mean()).astype(np.float32)
    L = len(x)
    st, en = L - 55, L - 25
    smax, smin = x[st:en].max(), x[st:en].min()
    peak, pidx = smax, st + int(np.argmax(x[st:en]))
    if math.fabs(smin) > peak:
        peak, pidx = smin, st + int(np.argmin(x[st:en]))
    start = max(int(pidx - 15), 0)
    end = min(int(pidx + 15), L)
    der = np.empty(L, np.float32)
    der[1:] = (x[1:] - x[:-1]) / np.float32(dt)
    der[0] = der[1]
    pos = der >= 0
    zc = np.r_[False, pos[1:] != pos[:-1]]
    zcount, qrs_start = 0, start
    r_peak, r_idx, q_peak, q_idx, s_idx, s_peak = 0.0, pidx, 0.0, 0, 0, 0.0
    if peak >= 0:
        r_peak = peak
    half_s = quart_s = 0
    k = 15
    for n in range(pidx, start, -1):
        k -= 1
        if math.fabs(x[n]) <= math.fabs(peak) / 2 and half_s == 0:
            half_s = k
        if math.fabs(x[n]) <= math.fabs(peak) / 4 and quart_s == 0:
            quart_s = k
        if zc[n] and n < pidx - 1:
            zcount += 1
            if zcount == 1 and r_peak > 0:
                if x[n - 1] < 0:
                    q_peak, q_idx = x[n - 1], n - 1
            elif zcount == 1 and r_peak == 0:
                if x[n - 1] > 0:
                    r_peak, r_idx = x[n - 1], n - 1
                    s_peak, s_idx = peak, pidx
                else:
                    q_peak, q_idx = peak, pidx
            if zcount == 2:
                if q_peak == 0 and x[n - 1] < 0:
                    q_peak, q_idx = x[n - 1], n - 1
                else:
                    qrs_start = n - 1
                    break
    if q_idx == 0:
        q_idx = qrs_start
    qrs_end, zcount, last, end_ready = end, 0, peak, False
    half_e = quart_e = 30
    k = 16
    for n in range(pidx + 1, end):
        k += 1
        if math.fabs(x[n]) <= math.fabs(peak) / 2 and half_e == 30:
            half_e = k
        if math.fabs(x[n]) <= math.fabs(peak) / 2 and quart_e == 30:   # /2 here too in their code
            quart_e = k
        if end_ready and x[n] * last <= 0:
            qrs_end = n
            break
        if zc[n] and n > pidx + 2:
            zcount += 1
            if zcount == 1 and r_peak == peak and x[n - 1] < 0:
                s_peak, s_idx = x[n - 1], n - 1
            end_ready = True
            if zcount == 2:
                qrs_end = n - 1
                break
        last = x[n]
    if s_idx == 0:
        s_idx = qrs_end
    p_start = max(qrs_start - 35, 10)
    p_end = max(qrs_start - 10, 20)
    base_start = p_start - 10
    noise = x[base_start:p_start]
    std_n, mean_n = float(np.std(noise, ddof=1)), float(np.mean(noise))
    seg = x[p_start:p_end]
    p_peak, p_idx = float(seg.max()), p_start + int(np.argmax(seg))
    if p_peak < mean_n + 3 * std_n or p_idx == p_start or p_idx == p_end:
        p_peak, p_idx = 0.0, qrs_start
    qs_w, pr_w = (s_idx - q_idx) * dt, (qrs_start - p_idx) * dt
    slope = abs(float(der[qrs_start:qrs_end].max())) if qrs_end > qrs_start else 0.0
    qrs_w, half_w, quart_w = (qrs_end - qrs_start) * dt, (half_e - half_s) * dt, (quart_e - quart_s) * dt
    pq, rq, rs = p_peak - q_peak, r_peak - q_peak, r_peak - s_peak
    vals = dict(zip(MORPH_BUFS, [p_peak, r_peak, q_peak, s_peak, pr_w, qs_w, qrs_w, half_w, quart_w, slope, pq, rq, rs]))
    for kk, v in vals.items():
        bufs[kk].push(v)
    m = {kk: bufs[kk].mean() for kk in MORPH_BUFS}
    return {"QRSw": qrs_w, "QRSw2": half_w, "QRSw4": quart_w, "QSw": qs_w, "PRw": pr_w, "Ppeak": p_peak,
            "Rpeak": r_peak, "Qpeak": q_peak, "Speak": s_peak, "PQa": pq, "RQa": rq, "RSa": rs,
            "Ppeak_norm": safe_norm(p_peak, m["P"]), "Rpeak_norm": safe_norm(r_peak, m["R"]),
            "Qpeak_norm": safe_norm(q_peak, m["Q"]), "Speak_norm": safe_norm(s_peak, m["S"]),
            "PQa_norm": safe_norm(pq, m["PQ"]), "RQa_norm": safe_norm(rq, m["RQ"]), "RSa_norm": safe_norm(rs, m["RS"]),
            "PRa_norm": safe_norm(pr_w, m["PR"]), "QSa_norm": safe_norm(qs_w, m["QS"]),
            "QRSw_norm": safe_norm(qrs_w, m["QRS"]), "QRSw2_norm": safe_norm(half_w, m["QRS2"]),
            "QRSw4_norm": safe_norm(quart_w, m["QRS4"]), "QRSs": slope, "QRSs_norm": safe_norm(slope, m["slope"])}


def qrs_waveform(beat_time, sig, window=76):
    b = int(beat_time * 150)
    w = np.zeros(window)
    k = window // 2
    for n in range(b, -1, -1):
        if k < 0:
            break
        w[k] = sig[n]
        k -= 1
    k = window // 2 + 1
    for n in range(b + 1, len(sig)):
        if k >= window:
            break
        w[k] = sig[n]
        k += 1
    return w


def mg_descriptors(w):
    Lw = len(w)
    out = {f"wt_coef_{j}": v for j, v in enumerate(pywt.wavedec(w, "db1", level=3)[0])}
    lag = Lw / 6
    hos = np.zeros(10)
    for i in range(5):
        p = lag * (i + 1)
        seg = w[int(p - lag / 2):int(p + lag / 2)]
        hos[i] = np.nan_to_num(scipy.stats.skew(seg, 0, True))
        hos[5 + i] = np.nan_to_num(scipy.stats.kurtosis(seg, 0, False, True))
    out.update({f"hos_{j}": v for j, v in enumerate(hos)})
    r = int(Lw / 2)
    rv = w[r]
    a = [(0, int(40 * Lw / 180), np.argmax), (int(75 * Lw / 180), int(85 * Lw / 180), np.argmin),
         (int(95 * Lw / 180), int(105 * Lw / 180), np.argmin), (int(150 * Lw / 180), Lw, np.argmax)]
    xs = np.array([lo + int(f(w[lo:hi])) for lo, hi, f in a], float)
    ys = w[xs.astype(int)]
    xmn, xmx, ymn, ymx = xs.min(), xs.max(), min(ys.min(), rv), max(ys.max(), rv)
    with np.errstate(divide="ignore", invalid="ignore"):
        rx, ry = (r - xmn) / (xmx - xmn), (rv - ymn) / (ymx - ymn)
        d = np.hypot(rx - (xs - xmn) / (xmx - xmn), ry - (ys - ymn) / (ymx - ymn))
    d[3] = np.nan_to_num(d[3])            # their code only replaces a NaN in the last value
    out.update({f"mg_{j}": v for j, v in enumerate(d)})
    rng = np.arange(Lw)
    hbf = np.concatenate([hermfit(rng, w, 3), hermfit(rng, w, 4), hermfit(rng, w, 5)])
    out.update({f"hbf_{j}": v for j, v in enumerate(hbf)})
    c = w[4:Lw - 4]
    code = np.zeros(len(c), int)
    for o in [-4, -3, -2, -1, 1, 2, 3, 4]:
        code = code * 2 + (c > w[4 + o:Lw - 4 + o]).astype(int)
    out.update({f"lbp_{j}": v for j, v in enumerate(np.bincount(_LUT[code], minlength=59).astype(float))})
    return out


def extract_own(records, raw_dir, beats_only_rr=False):
    """Features of every N/S/V/F/Q beat of one data set (buffers shared across its records).

    beats_only_rr=True: diagnostic variant, RR between beat annotations only.
    """
    rr_buf = Buf(32)
    m_bufs = {k: Buf(32) for k in MORPH_BUFS}
    rows = []
    for record in records:
        sig, labels = read_record(record, raw_dir)
        if beats_only_rr:
            labels = [l for l in labels if their_class(l["symbol"]) != "?"]
        for i, lab in enumerate(labels):
            c = their_class(lab["symbol"])
            if c == "?":
                continue
            if int(lab["time"] * FS_NEW) + 40 > len(sig):     # beat too close to the record end for their 96-sample window
                continue                                       # (never happens in MIT-BIH; a few INCART records)
            f = rr_features(labels, i, rr_buf)
            f.update(qrs_features(sig, lab["time"], m_bufs))
            f.update(mg_descriptors(qrs_waveform(lab["time"], sig)))
            rows.append({"record": str(record), "sample": lab["sample"], "symbol": lab["symbol"], "their_label": c, **f})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- authors' own code (optional)
def get_authors_code(dest):
    dest = Path(dest)
    if not (dest / "src" / "ecgtypes.py").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "-q", COMMIT], check=True)
    src = str(dest / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return dest / "src"


def extract_authors(records, raw_dir):
    """Same loop as their step2, calling THEIR RRFeatures / ExtractQRS / descriptor functions."""
    import ecgtypes
    from feature_extractors.rr_features import RRFeatures
    from feature_extractors.pqrs_features import ExtractQRS
    from feature_extractors import modejarguerra_features as mg
    morph_x, rr_x = ExtractQRS(), RRFeatures()
    rows = []
    for record in records:
        sig, labels = read_record(record, raw_dir)
        labs = [{"time": l["time"], "beat": ecgtypes.BeatType.new_from_symbol(l["symbol"])} for l in labels]
        for i, (lab, l0) in enumerate(zip(labs, labels)):
            if lab["beat"] == ecgtypes.BeatType.OTHER:
                continue
            f = {**rr_x(labs, i), **morph_x(lab["time"], sig)}
            w = qrs_waveform(lab["time"], sig, 76)
            f.update({f"wt_coef_{j}": v for j, v in enumerate(mg.compute_wavelet_descriptor(w))})
            f.update({f"hos_{j}": v for j, v in enumerate(mg.compute_hos_descriptor(w))})
            f.update({f"mg_{j}": v for j, v in enumerate(mg.compute_my_own_descriptor(w))})
            f.update({f"hbf_{j}": v for j, v in enumerate(mg.compute_HBF(w))})
            f.update({f"lbp_{j}": v for j, v in enumerate(mg.compute_Uniform_LBP(w))})
            rows.append({"record": str(record), "sample": l0["sample"], "symbol": l0["symbol"],
                         "their_label": lab["beat"].symbol(), **f})
    return pd.DataFrame(rows)
