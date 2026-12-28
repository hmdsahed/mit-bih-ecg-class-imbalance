"""Out-of-fold DS1 probabilities of the strict models, to choose an S threshold on DS1 only (notebook 41).

    python -m src.ds1_oof OUT_DIR METHOD [--workers 4]        # METHOD: Saenz, Alforja, Mondejar, Wang, Zhang, collect

Every DS1 record is scored by a model that was not trained on it (docs/PLAN_41_major_review.md, section B).
Each model is saved as soon as it is ready, so the script can be stopped and started again. No test record is used.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as cfg
from .wang_runs import ds1_folds

DS1 = [str(r) for r in cfg.DS1]
S = 1
SEEDS = (1, 2, 3)


def save(out, name, rec, sample, y, P):
    f = Path(out) / f"{name}.parquet"
    pd.DataFrame({"record": np.asarray(rec).astype(str), "sample": np.asarray(sample, int), "y": np.asarray(y).astype(np.int8),
                  "pS": np.asarray(P, np.float32)}).to_parquet(f.with_suffix(".part"))
    os.replace(f.with_suffix(".part"), f)


def todo(out, names):
    return [n for n in names if not (Path(out) / f"{n}.parquet").exists()]


def saenz(out, workers):
    from sklearn.ensemble import RandomForestClassifier
    from .strict_models import SAENZ_TREES, StrictModels
    M = StrictModels()
    D = M._sz_features(DS1, cfg.RAW_DIR, "ds1").reset_index(drop=True)
    top, _ = M._saved("saenz_rf_k3_full.joblib", M._sz_fit)              # the three strict features, chosen on DS1
    X, y = D[top].to_numpy(), D["their_label"].to_numpy()
    fold = D["record"].map(ds1_folds()).to_numpy()
    for s in SEEDS:
        p = np.zeros(len(D))
        for k in range(4):
            m = RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=s, n_jobs=workers).fit(X[fold != k], y[fold != k])
            p[fold == k] = m.predict_proba(X[fold == k])[:, list(m.classes_).index("S")]
        save(out, f"Saenz_s{s}", D["record"], D["sample"], _aami(D["symbol"]), p)


def _aami(sym):
    from .repro.common import AAMI_STANDARD
    return np.array([cfg.CLASSES.index(AAMI_STANDARD[x]) if AAMI_STANDARD.get(x) in cfg.CLASSES else 9 for x in sym])


def alforja(out, workers):
    from .repro import alforja as A
    D, B = A.build(DS1, cfg.RAW_DIR)
    X, y = A.stage4(D, B), D["y"].map(A.CLASS_TO_INT).to_numpy()
    fold = D["record"].astype(str).map(A.FOLDS).to_numpy()
    for s in SEEDS:
        p = np.zeros(len(D))
        for k in range(1, 6):
            p[fold == k] = A.predict_proba(A.fit(X[fold != k], y[fold != k], 0.85, seed=s), X[fold == k])[:, S]
        save(out, f"Alforja_s{s}", D["record"], D["sample"], y, p)


def mondejar(out, workers):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from .repro import mondejar as MG
    from .strict_models import MG_MEMBERS, SVM_C
    D = pd.concat(Parallel(workers)(delayed(MG.build_record)(r, cfg.RAW_DIR) for r in DS1), ignore_index=True)
    y = _aami(D["symbol"])
    fold = D["record"].astype(str).map(ds1_folds()).to_numpy()

    def one(k, desc):
        X, tr = MG.descriptor_matrix(D, desc, "causal"), fold != k
        sc = StandardScaler().fit(X[tr])
        cw = {c: tr.sum() / max(1, (y[tr] == c).sum()) for c in range(4)}
        m = SVC(C=SVM_C, kernel="rbf", gamma="auto", class_weight=cw, decision_function_shape="ovo").fit(sc.transform(X[tr]), y[tr])
        return MG.ovo_votes(m.decision_function(sc.transform(X[~tr])), m.classes_)
    jobs = [(k, d) for k in range(4) for d in MG_MEMBERS]
    V = dict(zip(jobs, Parallel(workers)(delayed(one)(*j) for j in jobs)))
    p = np.zeros(len(D))
    for k in range(4):
        P = MG.product_rule([V[k, d] for d in MG_MEMBERS])
        p[fold == k] = P[:, S] / P.sum(1)
    save(out, "Mondejar_s0", D["record"], D["sample"], y, p)


def _wang(out, s, k):
    import torch
    from sklearn.preprocessing import RobustScaler
    from .repro import wang as W
    torch.set_num_threads(1)
    from . import wang_runs as WR
    D, X = WR.data(out)
    rec, y = D["record"].astype(str).to_numpy(), D["y"].to_numpy()
    fold = np.array([ds1_folds().get(r, -1) for r in np.unique(rec)])[np.unique(rec, return_inverse=True)[1]]
    tr, te = np.flatnonzero((fold >= 0) & (fold != k)), np.flatnonzero(fold == k)
    R = W.rr_matrix(D, "causal")
    R = RobustScaler().fit(R[tr]).transform(R).astype(np.float32)
    net = W.train(X, R, y, tr, s, "ce")                                  # the strict loss (notebook 36)
    save(out, f"Wang_s{s}_f{k}", rec[te], D["sample"].to_numpy()[te], y[te], W.predict_proba(net, X[te], R[te])[:, S])


def _zhang(out, s, k):
    import torch
    from .repro import zhang as ZH
    from .seed_study import ZHANG_MAX_EPOCHS, zhang_data
    torch.set_num_threads(1)
    D, seg, y = zhang_data()
    rec = D["record"].astype(str).to_numpy()
    fold = np.array([ds1_folds().get(r, -1) for r in np.unique(rec)])[np.unique(rec, return_inverse=True)[1]]
    tr, va = np.flatnonzero((fold >= 0) & (fold != k)), np.flatnonzero(fold == k)
    subj = np.zeros(len(y), np.int64)
    d = np.isin(rec, DS1)
    subj[d] = [DS1.index(r) for r in rec[d]]
    X = ZH.make_input(seg, ZH.rr_inputs(D, "causal"))
    model, _ = ZH.train(X, y, subj, tr, va, s, "cpu", max_epochs=ZHANG_MAX_EPOCHS)
    P = ZH.softmax(ZH.predict_logits(model, X, va, "cpu"))
    save(out, f"Zhang_s{s}_f{k}", rec[va], D["sample"].to_numpy()[va], y[va], P[:, S])


def nets(out, workers, method, fun):
    jobs = [(s, k) for s in SEEDS for k in range(4) if todo(out, [f"{method}_s{s}_f{k}"])]
    print(f"{method}: {len(jobs)} networks to train", flush=True)
    Parallel(workers, verbose=10)(delayed(fun)(out, s, k) for s, k in jobs)


def collect(out):
    """One table: method, seed, record, sample, y, pS."""
    T = []
    for f in sorted(Path(out).glob("*_s*.parquet")):
        m, s = f.stem.split("_")[:2]
        T.append(pd.read_parquet(f).assign(method=m, seed=int(s[1:])))
    T = pd.concat(T, ignore_index=True)
    T.astype({"method": "category", "record": "category", "sample": np.int32, "seed": np.int8}).to_parquet(Path(out) / "41_ds1_out_of_fold.parquet")
    print(json.dumps({f"{m} s{s}": [int(len(g)), int((g["y"] == S).sum()), g["record"].nunique()] for (m, s), g in T.groupby(["method", "seed"])}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("method")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.method in ("Wang", "Zhang"):
        if a.method == "Wang":
            from . import wang_runs
            wang_runs.data(a.out)                                         # build the beats once
        nets(a.out, a.workers, a.method, {"Wang": _wang, "Zhang": _zhang}[a.method])
    elif a.method == "collect":
        collect(a.out)
    else:
        {"Saenz": saenz, "Alforja": alforja, "Mondejar": mondejar}[a.method](a.out, a.workers)
