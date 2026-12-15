"""Shared helpers for the re-implementations."""
import numpy as np
import pandas as pd
import wfdb

# Standard AAMI mapping (de Chazal 2004; same as src.config.AAMI)
AAMI_STANDARD = {"N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
                 "A": "S", "a": "S", "J": "S", "S": "S",
                 "V": "V", "E": "V", "F": "F"}
# Mondejar-Guerra public code (load_MITBIH.py): 'e' and 'j' are put in SVEB
AAMI_MONDEJAR = {**AAMI_STANDARD, "e": "S", "j": "S"}
BEAT_SYMBOLS = set(AAMI_STANDARD) | {"/", "f", "Q"}      # RR anchors (all real beats)


def read_record(record, raw_dir):
    rec = wfdb.rdrecord(str(raw_dir / str(record)))
    ann = wfdb.rdann(str(raw_dir / str(record)), "atr")
    return rec, np.asarray(ann.sample), np.asarray(ann.symbol)


def lead(rec, name="MLII"):
    """Signal of one lead (MLII is channel 1 in record 114, channel 0 elsewhere)."""
    return rec.p_signal[:, rec.sig_name.index(name)]


def second_lead(rec):
    i = [k for k, n in enumerate(rec.sig_name) if n != "MLII"]
    return rec.p_signal[:, i[0]] if i else rec.p_signal[:, 0]


def trailing_mean(t_s, x, window_s=300.0):
    """Mean of x over the trailing window (seconds), causal, NaN-aware."""
    s = pd.Series(x, index=pd.to_timedelta(np.asarray(t_s), unit="s"))
    return s.rolling(f"{int(window_s)}s", min_periods=1).mean().to_numpy()


def keyed(record, samples, **cols):
    return pd.DataFrame({"record": str(record), "sample": np.asarray(samples, int), **cols})
