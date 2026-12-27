"""Runs of notebook 39 (Alforja and Aban 2026, docs/PLAN_39_alforja_reproduction.md).

    python -m src.alforja_runs OUT_DIR          # builds the features, trains every seed, saves the probabilities

OUT_DIR/data/{mit,svdb,incart}.parquet + _X.npy  : beats table and the 276 stage-S4 columns
OUT_DIR/probs_{ds2,svdb,incart}.npz               : keys a085_sNN (seeds 1-20), a100_sNN (alpha 1.0, DS2 and SVDB), a085_s42 (DS2)
OUT_DIR/alpha_choice_DS1.csv                      : their alpha selection re-run (seed 42, their folds)
Nothing is tuned on DS2, SVDB or INCART.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .repro import alforja as A

SEEDS = list(range(1, 21))
ALPHAS = {"a085": 0.85, "a100": 1.0}


def data(out, db="mit"):
    out = Path(out) / "data"
    f, fx = out / f"{db}.parquet", out / f"{db}_X.npy"
    if not f.exists():
        out.mkdir(parents=True, exist_ok=True)
        if db == "mit":
            recs, raw = [str(r) for r in cfg.DS1] + [str(r) for r in cfg.DS2], cfg.DATA_DIR / "raw" / "mitdb"
        elif db == "svdb":
            from . import svdb
            recs, raw = svdb.RECORDS, svdb.CONVERTED
        else:
            from . import incart
            recs, raw = incart.RECORDS, incart.CONVERTED
        D, B = A.build(recs, raw)
        D["y"] = D["y"].map(A.CLASS_TO_INT).astype(np.int8)
        D.to_parquet(f, index=False)
        np.save(fx, A.stage4(D, B))
    return pd.read_parquet(f), np.load(fx)


def main(out):
    out = Path(out)
    D, X = data(out, "mit")
    rec, y = D["record"].astype(str).to_numpy(), D["y"].to_numpy()
    tr = np.isin(rec, [str(r) for r in cfg.DS1])
    te = np.isin(rec, [str(r) for r in cfg.DS2])
    assert tr.sum() == 50992 and te.sum() == 49686
    if not (out / "alpha_choice_DS1.csv").exists():
        a, T = A.choose_alpha(X[tr], y[tr], rec[tr])
        T.assign(chosen=T["alpha"] == a).to_csv(out / "alpha_choice_DS1.csv", index=False)
    ext = {db: data(out, db)[1] for db in ("svdb", "incart")}
    targets = {"ds2": X[te], **ext}
    store = {k: (dict(np.load(out / f"probs_{k}.npz")) if (out / f"probs_{k}.npz").exists() else {}) for k in targets}
    jobs = [("a085", s) for s in SEEDS] + [("a100", s) for s in SEEDS] + [("a085", 42)]
    for arm, s in jobs:
        key = f"{arm}_s{s:02d}"
        want = [k for k in targets if (k == "ds2" or (s != 42 and (arm == "a085" or k == "svdb")))]
        if all(key in store[k] for k in want):
            continue
        m = A.fit(X[tr], y[tr], ALPHAS[arm], seed=s)
        for k in want:
            store[k][key] = A.predict_proba(m, targets[k]).astype(np.float32)
            np.savez_compressed(out / f"probs_{k}.npz", **store[k])
        print(key, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
