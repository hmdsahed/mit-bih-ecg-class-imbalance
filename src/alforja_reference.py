"""Why Alforja and Aban 2026 misses record 232 (notebook 41): its RR reference is the median of the last 10 RR intervals.

    python -m src.alforja_reference OUT_DIR

1. group swap : the published model; one feature group of the S beats of record 232 is replaced by the values of random DS1 S beats.
2. reference  : the median of the last 10 RR is replaced by their mean in the three features that use it.
                "test only" changes record 232 at test time; "retrained" uses the mean in training and test.
Exploratory. Seeds 1 to 3.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .repro import alforja as A

SEEDS = (1, 2, 3)
C = {c: A.LENGTH + i for i, c in enumerate(A.ENG21)}                      # column of each engineered feature
GROUPS = {"beat shape (waveform + 8 descriptors)": list(range(A.LENGTH)) + [C[c] for c in A.MORPH8],
          "morphology against previous beats": [C[c] for c in A.MORPH4],
          "RR relative to the median, pre/post ratio": [C[c] for c in ("rr_pre_norm", "rr_post_norm", "rr_pre_post_ratio")],
          "RR in seconds": [C[c] for c in ("rr_pre_sec", "rr_post_sec", "rr_local_median_sec")],
          "rhythm (mean, SD, CV of the last 10 RR)": [C[c] for c in A.RHYTHM3],
          "all RR and rhythm features": [C[c] for c in A.RR6 + A.RHYTHM3]}


def with_mean(X):
    X = X.copy()
    m = X[:, C["rr_history_mean_sec"]]
    X[:, C["rr_local_median_sec"]] = m
    X[:, C["rr_pre_norm"]], X[:, C["rr_post_norm"]] = X[:, C["rr_pre_sec"]] / m, X[:, C["rr_post_sec"]] / m
    return X


def scores(rec, y, p):
    c = {r: [int(((y == 1) & (p == 1) & m).sum()), int(((y != 1) & (p == 1) & m).sum()), int(((y == 1) & (p != 1) & m).sum())]
         for r in np.unique(rec) for m in [rec == r]}
    f = lambda t: 2 * t[0] / (2 * t[0] + t[1] + t[2])
    tot, no = np.sum(list(c.values()), 0), np.sum([v for r, v in c.items() if r != "232"], 0)
    return {"S found in 232, %": 100 * c["232"][0] / 1382, "false S in 232": c["232"][1], "pooled S-F1": f(tot), "pooled S-F1 without 232": f(no),
            "mean per-record S-F1": np.mean([f(v) for v in c.values() if v[0] + v[2]]),
            "mean per-record S-F1 without 232": np.mean([f(v) for r, v in c.items() if v[0] + v[2] and r != "232"])}


def main(out):
    out = Path(out)
    (D1, B1), (D2, B2) = (A.build([str(r) for r in rs], cfg.RAW_DIR) for rs in (cfg.DS1, cfg.DS2))
    X1, X2 = A.stage4(D1, B1), A.stage4(D2, B2)
    y1, y2 = (d["y"].map(A.CLASS_TO_INT).to_numpy() for d in (D1, D2))
    rec = D2["record"].astype(str).to_numpy()
    a, s1 = np.flatnonzero((rec == "232") & (y2 == 1)), np.flatnonzero(y1 == 1)
    swap, ref = [], []
    for s in SEEDS:
        m = A.fit(X1, y1, 0.85, seed=s)
        P = A.predict_proba(m, X2).argmax(1)
        swap.append({"seed": s, "features replaced": "none", "S found, %": 100 * (P[a] == 1).mean()})
        g = np.random.default_rng(s)
        for n, cols in GROUPS.items():
            Z = X2[a].copy()
            Z[:, cols] = X1[g.choice(s1, len(a))][:, cols]
            swap.append({"seed": s, "features replaced": n, "S found, %": 100 * (A.predict_proba(m, Z).argmax(1) == 1).mean()})
        ref.append({"seed": s, "RR reference": "median (published)", **scores(rec, y2, P)})
        Z = X2.copy()
        Z[rec == "232"] = with_mean(X2)[rec == "232"]
        ref.append({"seed": s, "RR reference": "mean in record 232, test only", **scores(rec, y2, A.predict_proba(m, Z).argmax(1))})
        m = A.fit(with_mean(X1), y1, 0.85, seed=s)
        ref.append({"seed": s, "RR reference": "mean, retrained", **scores(rec, y2, A.predict_proba(m, with_mean(X2)).argmax(1))})
    pd.DataFrame(swap).to_csv(out / "41_alforja_feature_swap_232.csv", index=False)
    pd.DataFrame(ref).to_csv(out / "41_alforja_rr_reference.csv", index=False)
    rr = D2.assign(group=np.where(rec == "232", "232", "other DS2"))[["group", "y"] + ["rr_pre_sec", "rr_local_median_sec", "rr_history_mean_sec", "rr_pre_norm", "morph_corr_template"]]
    rr["pre / mean of last 10"] = rr["rr_pre_sec"] / rr["rr_history_mean_sec"]
    rr[rr["y"].isin(["N", "S"])].groupby(["group", "y"]).median().to_csv(out / "41_rr_in_record_232.csv")
    print(pd.DataFrame(swap).groupby("features replaced", sort=False)["S found, %"].agg(["mean", "min", "max"]).round(1).to_string())
    print(pd.DataFrame(ref).groupby("RR reference", sort=False).mean().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
