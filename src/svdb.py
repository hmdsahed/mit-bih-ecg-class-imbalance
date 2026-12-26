"""SVDB in MIT-BIH format, exactly as in notebook 31 (same code): ECG1 as MLII, 128 -> 360 Hz, one label-free shift per record."""
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import config as cfg

RECORDS = [str(r) for r in [*range(800, 813), *range(820, 830), *range(840, 895)]]      # 78
RAW, CONVERTED = cfg.DATA_DIR / "raw" / "svdb", cfg.DATA_DIR / "raw" / "svdb360"
FS, SV_FS = 360, 128


def _shift(x, c):
    from .data import bandpass, robust_normalise
    z = robust_normalise(bandpass(x))
    c = c[(c >= 90) & (c + 90 <= len(z))]
    return int(np.rint(np.median(np.argmax(np.abs(z[c[:, None] + np.arange(-14, 15)]), axis=1) - 14)))


def convert(r):
    import wfdb
    from scipy.signal import resample_poly
    from .repro.common import AAMI_STANDARD
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    rec, ann = wfdb.rdrecord(str(RAW / r)), wfdb.rdann(str(RAW / r), "atr")
    assert rec.fs == SV_FS and rec.sig_name == ["ECG1", "ECG2"]
    x = resample_poly(rec.p_signal, FS, SV_FS, axis=0)
    sym = np.array(["N" if s == "B" else s for s in ann.symbol])
    smp = np.rint(np.asarray(ann.sample) * FS / SV_FS).astype(int)
    shift = _shift(x[:, 0], smp[np.isin(sym, list(AAMI_STANDARD))])
    smp = smp + shift
    ok = (smp >= 0) & (smp < len(x))
    wfdb.wrsamp(r, fs=FS, units=["mV"] * 2, sig_name=["MLII", "V1"], p_signal=np.clip(x, -32, 32), fmt=["16"] * 2,
                adc_gain=[1000] * 2, baseline=[0] * 2, write_dir=str(CONVERTED))
    wfdb.wrann(r, "atr", smp[ok], symbol=list(sym[ok]), write_dir=str(CONVERTED))
    return shift


def prepare():
    """Download and convert once. Returns the shift of every record."""
    from joblib import Parallel, delayed
    RAW.mkdir(parents=True, exist_ok=True)
    CONVERTED.mkdir(parents=True, exist_ok=True)

    def get(n):
        if not (RAW / n).exists():
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/svdb/1.0.0/{n}", RAW / n)
    with ThreadPoolExecutor(12) as p:
        list(p.map(get, [f"{r}.{e}" for r in RECORDS for e in ("hea", "dat", "atr")]))
    return dict(zip(RECORDS, Parallel(-1)(delayed(convert)(r) for r in RECORDS)))
