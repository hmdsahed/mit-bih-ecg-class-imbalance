"""INCART in MIT-BIH format, exactly as in notebook 27 (same code): lead II as MLII, V1, 257 -> 360 Hz,
one label-free R shift per record (notebook 18), n and B beats are N."""
import re
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config as cfg

RECORDS = [f"I{i:02d}" for i in range(1, 76)]
RAW, CONVERTED = cfg.DATA_DIR / "raw" / "incartdb", cfg.DATA_DIR / "raw" / "incart360"
FS, INC_FS = 360, 257
PATIENTS = {
    1: "I01 I02", 2: "I03 I04 I05", 3: "I06 I07", 4: "I08", 5: "I09 I10 I11", 6: "I12 I13 I14", 7: "I15",
    8: "I16 I17", 9: "I18 I19", 10: "I20 I21 I22", 11: "I23 I24", 12: "I25 I26", 13: "I27 I28",
    14: "I29 I30 I31 I32", 15: "I33 I34", 16: "I35 I36 I37", 17: "I38 I39", 18: "I40 I41", 19: "I42 I43",
    20: "I44 I45 I46", 21: "I47 I48", 22: "I49 I50", 23: "I51 I52 I53", 24: "I54 I55 I56", 25: "I57 I58",
    26: "I59 I60 I61", 27: "I62 I63 I64", 28: "I65 I66 I67", 29: "I68 I69", 30: "I70 I71", 31: "I72 I73", 32: "I74 I75",
}
PATIENT_OF = {r: f"P{p:02d}" for p, rs in PATIENTS.items() for r in rs.split()}
TO_N = {"n": "N", "B": "N"}


def r_shift(x360, c):
    from .data import bandpass, robust_normalise
    norm = robust_normalise(bandpass(x360))
    c = c[(c >= 90) & (c + 90 <= len(norm))]
    W = norm[c[:, None] + np.arange(-14, 15)[None, :]]
    return int(np.rint(np.median(np.argmax(np.abs(W), axis=1) - 14)))


def convert(r):
    import wfdb
    from scipy.signal import resample_poly
    from .repro.common import AAMI_STANDARD
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    rec, ann = wfdb.rdrecord(str(RAW / r)), wfdb.rdann(str(RAW / r), "atr")
    assert rec.fs == INC_FS
    names = [n.strip() for n in rec.sig_name]
    hdr = [int(m.group(1)) for m in (re.match(r"\s*patient\s+(\d+)", c) for c in rec.comments) if m]
    assert hdr and f"P{hdr[0]:02d}" == PATIENT_OF[r], (r, hdr)
    x = np.column_stack([resample_poly(rec.p_signal[:, names.index(l)], FS, INC_FS) for l in ("II", "V1")])
    sym = np.array([TO_N.get(s, s) for s in ann.symbol])
    samp = np.rint(np.asarray(ann.sample) * FS / INC_FS).astype(int)
    shift = r_shift(x[:, 0], samp[np.isin(sym, list(AAMI_STANDARD))])
    samp = samp + shift
    ok = (samp >= 0) & (samp < len(x))
    wfdb.wrsamp(r, fs=FS, units=["mV", "mV"], sig_name=["MLII", "V1"], p_signal=np.clip(x, -32, 32),
                fmt=["16", "16"], adc_gain=[1000, 1000], baseline=[0, 0], comments=rec.comments, write_dir=str(CONVERTED))
    wfdb.wrann(r, "atr", samp[ok], symbol=list(sym[ok]), write_dir=str(CONVERTED))
    return shift


def prepare():
    """Download (PhysioNet open-data mirror) and convert once. Returns the shift of every record."""
    from joblib import Parallel, delayed
    RAW.mkdir(parents=True, exist_ok=True)
    CONVERTED.mkdir(parents=True, exist_ok=True)

    def get(n):
        if not (RAW / n).exists():
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/incartdb/1.0.0/{n}", RAW / n)
    with ThreadPoolExecutor(12) as p:
        list(p.map(get, [f"{r}.{e}" for r in RECORDS for e in ("hea", "dat", "atr")]))
    return dict(zip(RECORDS, Parallel(-1)(delayed(convert)(r) for r in RECORDS)))
