"""Simplest S-beat baseline (notebook 37): a beat is S if it comes early.

    ratio = previous RR / mean RR of the last 5 minutes (past and current beat only);  S if ratio < t, else N.
RR intervals run between consecutive beat annotations. t is chosen on DS1. python -m src.rr_rule OUT_DIR
"""
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from . import config as cfg, incart, svdb
from .repro.common import AAMI_STANDARD
from .rr_norm import rr_norm_features

GRID = np.round(np.arange(0.50, 1.001, 0.01), 2)
BEATS = set("NLRBAaJSVrFejnE/fQ?")                            # every WFDB beat code


def ratios(path, record, fs):
    a = wfdb.rdann(str(path / record), "atr")
    sym, s = np.array(a.symbol), np.asarray(a.sample)
    k = np.isin(sym, list(BEATS))
    sym, s = sym[k], s[k]
    k = np.r_[True, np.diff(s) > 0]                           # two marks on one sample: keep the first
    sym, s = sym[k], s[k]
    rr = np.r_[np.nan, np.diff(s)] / fs
    f = rr_norm_features(rr, np.full(len(rr), np.nan), s / fs, "causal")
    return pd.DataFrame({"record": record, "sample": s, "symbol": sym, "ratio": f["rr_prev_avg"].to_numpy()})


def f1(y, p):
    return 2 * (y & p).sum() / (y.sum() + p.sum())


def main(out):
    res = cfg.RESULTS_DIR
    ds1 = pd.concat([ratios(cfg.RAW_DIR, str(r), 360) for r in cfg.DS1])
    ds1["label"] = ds1["symbol"].map(AAMI_STANDARD)
    ds1 = ds1.dropna(subset=["label"])
    y = (ds1["label"] == "S").to_numpy()
    rec = ds1["record"].to_numpy()
    has = [r for r in np.unique(rec) if y[rec == r].any()]
    grid = pd.DataFrame({"t": GRID, "DS1 pooled S-F1": [f1(y, (ds1["ratio"] < t).to_numpy()) for t in GRID],
                         "DS1 mean per-record S-F1": [np.mean([f1(y[rec == r], (ds1["ratio"] < t).to_numpy()[rec == r]) for r in has]) for t in GRID]})
    grid.to_csv(out / "37_rr_rule_threshold_DS1.csv", index=False)
    t = float(grid.loc[grid["DS1 pooled S-F1"].idxmax(), "t"])
    t2 = float(grid.loc[grid["DS1 mean per-record S-F1"].idxmax(), "t"])
    n = ds1[ds1["label"] == "S"].groupby("record").size().sort_values(ascending=False)
    print("DS1 S beats:", n.to_dict(), "| found at t:", ds1[(ds1["label"] == "S") & (ds1["ratio"] < t)].groupby("record").size().to_dict())
    print(f"second choice, mean per-record S-F1 on DS1: t = {t2} ({grid['DS1 mean per-record S-F1'].max():.3f})")
    print(f"threshold from DS1: {t}, pooled DS1 S-F1 {grid['DS1 pooled S-F1'].max():.3f}, {len(ds1):,} beats, {y.sum()} S")

    truth = {"DS2": pd.read_parquet(res / "2026-12-25_referee_29" / "29_scores_DS2.parquet", columns=["record", "sample", "label"])}
    p31 = pd.read_parquet(res / "2026-12-25_svdb_strict_31" / "31_predictions.parquet")
    p31 = p31[(p31["db"].astype(str) == "SVDB") & p31[["pred_CNN", "pred_Mondejar", "pred_Saenz", "pred_Zhang"]].notna().all(axis=1)]
    truth["SVDB"] = p31[["record", "sample", "label"]]
    inc = pd.read_parquet(res / "2026-12-18_incart_strict_27" / "27_predictions_INCART.parquet")
    truth["INCART"] = inc[inc["method"].astype(str) == "Ours"][["record", "sample", "label"]]

    incart.RAW.mkdir(parents=True, exist_ok=True)

    def get(r):
        f = incart.RAW / f"{r}.atr"
        if not f.exists():
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/incartdb/1.0.0/{r}.atr", f)
    with ThreadPoolExecutor(12) as p:
        list(p.map(get, incart.RECORDS))

    parts = []
    for db, g in truth.items():
        g = g.astype({"record": str, "label": str})
        for r, h in g.groupby("record"):
            if db == "INCART":                                # saved samples: 257 -> 360 Hz plus one shift per record
                x = ratios(incart.RAW, r, 257)
                s = np.rint(x["sample"].to_numpy() * 360 / 257).astype(int)
                want = h["sample"].to_numpy()
                shift = max(range(-90, 91), key=lambda d: np.isin(want, s + d).sum())
                x["sample"] = s + shift
            else:
                x = ratios(cfg.RAW_DIR if db == "DS2" else svdb.CONVERTED, r, 360)
            m = h.merge(x.drop_duplicates("sample"), on=["record", "sample"], how="left", validate="one_to_one")
            assert m["symbol"].notna().mean() > 0.999, (db, r, m["symbol"].notna().mean())
            assert (m["symbol"].map({**AAMI_STANDARD, "n": "N", "B": "N"}).fillna(m["label"]) == m["label"]).all(), (db, r)
            parts.append(m.assign(db=db))
    d = pd.concat(parts, ignore_index=True)
    d["pred_S"], d["pred_S_per_record_choice"] = d["ratio"] < t, d["ratio"] < t2
    d.drop(columns="symbol").astype({"ratio": "float32"}).to_parquet(out / "37_rr_rule.parquet", index=False, compression="zstd")
    print(d.groupby("db").agg(beats=("label", "size"), no_ratio=("ratio", lambda v: int(v.isna().sum()))))


if __name__ == "__main__":
    Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
    main(Path(sys.argv[1]))
