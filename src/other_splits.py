"""Retrain the four exact reproductions on other 22/22 record splits (notebook 44, docs/PLAN_44_other_splits.md).

    python -m src.other_splits OUT_DIR features                 # feature tables of all 44 records, partitions.json
    python -m src.other_splits OUT_DIR run METHOD [--runs 0-49] [--workers 4]     # run -1 is DS1 -> DS2, the check

One file per method and run: per-record TP, FP, FN, number of beats and average precision for class S. Saved runs are
skipped, so the script can be stopped and started again. No score is printed for a new split.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as cfg
from .repro.common import AAMI_STANDARD

RECORDS = [str(r) for r in cfg.RECORDS]
DS1, DS2 = [str(r) for r in cfg.DS1], [str(r) for r in cfg.DS2]
METHODS = ("Wang", "Mondejar", "Saenz", "Alforja", "Rule")
N_PARTITIONS, RULE_T = 25, 0.81
MIN = {"S records": 12, "S": 400, "V": 1500, "F": 14}


# ------------------------------------------------------------------ splits
def partitions(counts, n=N_PARTITIONS, seed=44):
    """counts: table record x class. Returns n accepted halves A (B is the rest)."""
    rng = np.random.default_rng(seed)
    units = [("201", "202")] + [(r,) for r in RECORDS if r not in ("201", "202")]

    def ok(h):
        c = counts.loc[sorted(h)]
        return (c["S"] > 0).sum() >= MIN["S records"] and all(c[k].sum() >= MIN[k] for k in "SVF")
    out, seen, tried = [], set(), 0
    while len(out) < n:
        tried += 1
        a = []
        for i in rng.permutation(len(units)):
            if len(a) + len(units[i]) <= 22:
                a += units[i]
        b = [r for r in RECORDS if r not in a]
        key = frozenset([frozenset(a), frozenset(b)])
        if len(a) == 22 and key not in seen and ok(a) and ok(b):
            seen.add(key)
            out.append(sorted(a))
    return out, tried


def split(out, run):
    """run -1: DS1 -> DS2. Otherwise partition run // 2; even: train on A, odd: train on B."""
    if run == -1:
        return DS1, DS2
    A = json.load(open(Path(out) / "partitions.json"))["A"][run // 2]
    B = [r for r in RECORDS if r not in A]
    return (A, B) if run % 2 == 0 else (B, A)


# ------------------------------------------------------------------ features (no training)
def features(out, workers):
    from . import alforja_runs as AR, rr_rule, wang_runs as WR
    from .repro import mondejar as MG
    from .strict_models import StrictModels
    out = Path(out)
    M = StrictModels(cache_dir=out / "cache")
    M._mg_features(RECORDS, cfg.RAW_DIR, "mit")
    # buffers of Saenz-Cogollo run on inside DS1 and inside DS2, as in the published pipeline
    pd.concat([M._sz_features(r, cfg.RAW_DIR, t) for r, t in ((DS1, "ds1"), (DS2, "ds2"))], ignore_index=True).to_parquet(out / "cache" / "saenz_all.parquet")
    AR.data(out / "alforja", "mit")
    WR.data(out / "wang", "mit")
    R = pd.concat([rr_rule.ratios(cfg.RAW_DIR, r, 360) for r in RECORDS], ignore_index=True)
    R = R[R["symbol"].isin(list(AAMI_STANDARD))].reset_index(drop=True)
    R.to_parquet(out / "cache" / "rule.parquet")
    c = pd.crosstab(R["record"], R["symbol"].map(AAMI_STANDARD))
    A, tried = partitions(c)
    json.dump({"A": A, "tried": tried, "min": MIN, "seed": 44}, open(out / "partitions.json", "w"), indent=1)
    print(f"{len(A)} partitions accepted of {tried} drawn")


def common_beats(out):
    """Beats that every method scores, as (record, sample)."""
    f = Path(out) / "cache" / "common.parquet"
    if not f.exists():
        k = None
        for m in METHODS:
            t = table(out, m)[["record", "sample"]].drop_duplicates()
            k = t if k is None else k.merge(t, on=["record", "sample"])
        k.to_parquet(f)
    return pd.read_parquet(f)


def table(out, method):
    """record, sample, symbol of every beat of a method, in the order of its feature rows."""
    out = Path(out)
    f = {"Wang": out / "wang" / "data" / "mit.parquet", "Mondejar": out / "cache" / "mondejar_features_mit.parquet",
         "Saenz": out / "cache" / "saenz_all.parquet", "Alforja": out / "alforja" / "data" / "mit.parquet",
         "Rule": out / "cache" / "rule.parquet"}[method]
    D = pd.read_parquet(f, columns=["record", "sample", "symbol"])
    return D.assign(record=D["record"].astype(str))


def aami(sym):
    return np.array([cfg.CLASSES.index(AAMI_STANDARD[x]) if x in AAMI_STANDARD else 9 for x in sym], np.int8)


# ------------------------------------------------------------------ training: returns (S decision, S probability) of the test rows
def fit_wang(out, tr, te, seed, workers):
    import torch
    from sklearn.preprocessing import RobustScaler
    from . import wang_runs as WR
    from .repro import wang as W
    torch.set_num_threads(1)
    D, X = WR.data(Path(out) / "wang", "mit")
    raw = W.rr_matrix(D, "causal")
    sc = RobustScaler().fit(raw[tr])
    R = sc.transform(raw).astype(np.float32)
    P = W.predict_proba(W.train(X, R, D["y"].to_numpy(), np.flatnonzero(tr), seed, "ce"), X[te], R[te])
    return P.argmax(1) == 1, P[:, 1]


def fit_mondejar(out, tr, te, seed, workers):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from .repro import mondejar as MG
    from .strict_models import MG_MEMBERS, SVM_C
    D = pd.read_parquet(Path(out) / "cache" / "mondejar_features_mit.parquet")
    y = aami(D["symbol"])[tr]
    votes = []
    for d in MG_MEMBERS:
        X = MG.descriptor_matrix(D, d, "causal")
        sc = StandardScaler().fit(X[tr])
        cw = {c: len(y) / max(1, (y == c).sum()) for c in range(4)}
        m = SVC(C=SVM_C, kernel="rbf", gamma="auto", class_weight=cw, decision_function_shape="ovo", cache_size=1500).fit(sc.transform(X[tr]), y)
        votes.append(MG.ovo_votes(m.decision_function(sc.transform(X[te])), m.classes_))
    P = MG.product_rule(votes)
    return P.argmax(1) == 1, P[:, 1] / P.sum(1)


def fit_saenz(out, tr, te, seed, workers):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import mutual_info_classif
    from .strict_models import SAENZ_K, SAENZ_TREES
    D = pd.read_parquet(Path(out) / "cache" / "saenz_all.parquet")
    feats = [c for c in D.columns if c not in ("record", "sample", "symbol", "their_label")]
    T, lab = D[tr], D["their_label"][tr].to_numpy()
    k = np.isin(lab, ["N", "S", "V"])
    mi = mutual_info_classif(T.loc[k, feats].to_numpy(), pd.Series(lab[k]).map({"N": 0, "S": 1, "V": 2}).to_numpy(), random_state=42)
    top = list(np.array(feats)[np.argsort(mi)[-1:0:-1]])[:SAENZ_K]
    m = RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=seed, n_jobs=1).fit(T[top].to_numpy(), lab)
    P, j = m.predict_proba(D.loc[te, top].to_numpy()), list(m.classes_).index("S")
    return P.argmax(1) == j, P[:, j]


def fit_alforja(out, tr, te, seed, workers):
    from .repro import alforja as A
    A.XGB_PARAMS["n_jobs"] = 1
    D = pd.read_parquet(Path(out) / "alforja" / "data" / "mit.parquet", columns=["y"])
    X = np.load(Path(out) / "alforja" / "data" / "mit_X.npy")
    P = A.predict_proba(A.fit(X[tr], D["y"].to_numpy()[tr], 0.85, seed=seed), X[te])
    return P.argmax(1) == 1, P[:, 1]


def fit_rule(out, tr, te, seed, workers):
    q = pd.read_parquet(Path(out) / "cache" / "rule.parquet", columns=["ratio"])["ratio"].to_numpy()[te]
    return q < RULE_T, -np.nan_to_num(q, nan=9.0)


FIT = {"Wang": fit_wang, "Mondejar": fit_mondejar, "Saenz": fit_saenz, "Alforja": fit_alforja, "Rule": fit_rule}


def one(out, method, run):
    from sklearn.metrics import average_precision_score
    f = Path(out) / "runs" / f"{method}_{run:02d}.csv"
    if f.exists():
        return
    train, test = split(out, run)
    assert not set(train) & set(test) and (run == -1 or ("201" in train) == ("202" in train))
    D = table(out, method)
    rec = D["record"].to_numpy()
    tr, te = np.isin(rec, train), np.isin(rec, test)
    s, p = FIT[method](out, tr, te, 1 if run == -1 else run + 1, 1)
    T = D[te].assign(y=aami(D["symbol"][te]) == 1, s=s, p=p).merge(common_beats(out), on=["record", "sample"], validate="one_to_one")
    if run == -1:
        T[["record", "sample", "y", "s", "p"]].to_parquet(f.with_suffix(".parquet"))
    rows = [dict(method=method, run=run, record=r, beats=len(g), TP=int((g["y"] & g["s"]).sum()), FP=int((~g["y"] & g["s"]).sum()),
                 FN=int((g["y"] & ~g["s"]).sum()), AP=average_precision_score(g["y"], g["p"]) if g["y"].any() else np.nan)
            for r, g in T.groupby("record")]
    pd.DataFrame(rows).to_csv(f.with_suffix(".tmp"), index=False)
    os.replace(f.with_suffix(".tmp"), f)
    print(method, run, "done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("stage", choices=["features", "run"])
    ap.add_argument("method", nargs="?", choices=METHODS)
    ap.add_argument("--runs", default="0-49")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    (Path(a.out) / "runs").mkdir(parents=True, exist_ok=True)
    if a.stage == "features":
        return features(a.out, a.workers)
    common_beats(a.out)
    lo, hi = (-1, -1) if a.runs == "-1" else map(int, a.runs.split("-"))
    Parallel(a.workers)(delayed(one)(a.out, a.method, r) for r in range(lo, hi + 1))


if __name__ == "__main__":
    main()
