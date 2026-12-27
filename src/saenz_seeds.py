"""Saenz-Cogollo random forest with other forest seeds (notebook 35). python -m src.saenz_seeds OUT_DIR"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold

from . import config as cfg, svdb
from .metrics import summary
from .strict_models import DS1, DS2, SAENZ_TREES, StrictModels

CODE = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}


def forest(X, y, seed, jobs=1):
    return RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=seed, n_jobs=jobs).fit(X, y)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    svdb.prepare()
    M = StrictModels()
    D = {"DS1": M._sz_features(DS1, cfg.RAW_DIR, "ds1"), "DS2": M._sz_features(DS2, cfg.RAW_DIR, "ds2"),
         "SVDB": M._sz_features(svdb.RECORDS, svdb.CONVERTED, "svdb")}
    D = {k: d.reset_index(drop=True) for k, d in D.items()}
    tr = D["DS1"]
    y = tr["their_label"].to_numpy()
    feats = [c for c in tr.columns if c not in ("record", "sample", "symbol", "their_label")]
    nsv = np.isin(y, ["N", "S", "V"])
    mi = mutual_info_classif(tr.loc[nsv, feats].to_numpy(), pd.Series(y[nsv]).map({"N": 0, "S": 1, "V": 2}).to_numpy(), random_state=42)
    rank = list(np.array(feats)[np.argsort(mi)[-1:0:-1]])
    print("features:", rank[:6], flush=True)

    def one(k, seed):
        m = forest(tr[rank[:k]].to_numpy(), y, seed)
        return {db: np.array([CODE[c] for c in m.predict(D[db][rank[:k]].to_numpy())], np.int8) for db in ("DS2", "SVDB")}
    jobs = [(k, s) for k in (6, 3) for s in (42, *range(1, 21))]
    res = dict(zip(jobs, Parallel(4)(delayed(one)(*j) for j in jobs)))

    old2 = pd.read_parquet(cfg.RESULTS_DIR / "2026-12-25_referee_29" / "29_scores_DS2.parquet").astype({"record": str})
    old3 = pd.read_parquet(cfg.RESULTS_DIR / "2026-12-25_svdb_strict_31" / "31_predictions.parquet").astype({"record": str, "db": str})
    for db, k, old, col in (("DS2", 6, old2, "pred_Saenz_original"), ("DS2", 3, old2, "pred_Saenz_strict"), ("SVDB", 3, old3[old3["db"] == "SVDB"], "pred_Saenz")):
        a = D[db][["record", "sample"]].astype({"record": str}).assign(p=res[k, 42][db]).merge(old[["record", "sample", col]].dropna(), on=["record", "sample"])
        n = int((a["p"] != a[col].astype(str).map(CODE)).sum())
        print(f"check, seed 42, k = {k}, {db}: {n} of {len(a):,} decisions differ from the paper's", flush=True)
        assert n == 0 and len(a) > 49_000
    for db in ("DS2", "SVDB"):
        t = D[db][["record", "sample"]].astype({"record": str}).copy()
        for (k, s), r in res.items():
            t[f"k{k}_s{s:02d}"] = r[db]
        t.to_parquet(out / f"35_saenz_seeds_{db}.parquet", index=False, compression="zstd")

    # choice of k on DS1 (folds of notebook 24), other forest seeds
    from .repro.common import AAMI_STANDARD
    fold = {}
    sg = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=20261215)
    import wfdb
    rows = []
    for r in [str(x) for x in cfg.RECORDS if str(x) in DS1]:          # same beats and order as notebook 24's folds
        n, a = wfdb.rdheader(str(cfg.RAW_DIR / r)).sig_len, wfdb.rdann(str(cfg.RAW_DIR / r), "atr")
        rows += [(r, AAMI_STANDARD[q]) for s, q in zip(a.sample, a.symbol) if q in AAMI_STANDARD and s - cfg.WIN_BEFORE >= 0 and s + cfg.WIN_AFTER <= n]
    R = pd.DataFrame(rows, columns=["record", "label"])
    for f, (_, va) in enumerate(sg.split(R, R["label"], groups=R["record"])):
        fold.update({x: f for x in R["record"].iloc[va].unique()})
    fo = tr["record"].astype(str).map(fold).to_numpy()

    def cv(k, seed):
        X, oof = tr[rank[:k]].to_numpy(), np.empty(len(y), object)
        for f in range(4):
            oof[fo == f] = forest(X[fo != f], y[fo != f], seed).predict(X[fo == f])
        return {"k": k, "seed": seed, "DS1_OOF_macroF1": summary(y, oof)["macro_f1"]}
    K = pd.DataFrame(Parallel(4)(delayed(cv)(k, s) for s in (42, *range(1, 11)) for k in range(1, 21)))
    K.to_csv(out / "35_saenz_k_choice.csv", index=False)
    k0 = pd.read_csv(cfg.RESULTS_DIR / "2026-12-15_reproduce_strict_24" / "24_saenz_k_DS1.csv")
    print("k choice, seed 42, largest difference from notebook 24:", float(np.abs(K[K["seed"] == 42]["DS1_OOF_macroF1"].to_numpy() - k0["DS1_OOF_macroF1"].to_numpy()).max()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
