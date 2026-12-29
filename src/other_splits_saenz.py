"""Notebook 44, check added after the results: is Saenz-Cogollo low on other splits because its 3 features are ranked again?

    python -m src.other_splits_saenz OUT_DIR CSV_OUT
Three variants on the same 50 runs: ranked again with k = 3 (planned), ranked again with k = 6 (the published k), and the 3
features chosen on DS1 kept for every split. The last one favours the method, because DS1 records are in the test halves.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from .other_splits import DS1, aami, common_beats, split


def rank(D, train):
    feats = [c for c in D.columns if c not in ("record", "sample", "symbol", "their_label")]
    T = D[D["record"].isin(train) & D["their_label"].isin(["N", "S", "V"])]
    mi = mutual_info_classif(T[feats].to_numpy(), T["their_label"].map({"N": 0, "S": 1, "V": 2}).to_numpy(), random_state=42)
    return list(np.array(feats)[np.argsort(mi)[-1:0:-1]])


def one(out, run, ds1_top):
    D = pd.read_parquet(Path(out) / "cache" / "saenz_all.parquet")
    train, test = split(out, run)
    r = rank(D, train)
    T, E = D[D["record"].isin(train)], D[D["record"].isin(test)]
    rows = []
    for name, f in (("ranked again, k = 3", r[:3]), ("ranked again, k = 6", r[:6]), ("features of DS1, k = 3", ds1_top[:3]), ("features of DS1, k = 6", ds1_top[:6])):
        m = RandomForestClassifier(n_estimators=40, random_state=run + 1, n_jobs=1).fit(T[f].to_numpy(), T["their_label"].to_numpy())
        q = E[["record", "sample"]].assign(y=aami(E["symbol"]) == 1, s=m.predict(E[f].to_numpy()) == "S").merge(common_beats(out), on=["record", "sample"])
        for rec, g in q.groupby("record"):
            rows.append(dict(variant=name, run=run, record=rec, TP=int((g.y & g.s).sum()), FP=int((~g.y & g.s).sum()), FN=int((g.y & ~g.s).sum()), features=" | ".join(f)))
    return rows


if __name__ == "__main__":
    out = sys.argv[1]
    D = pd.read_parquet(Path(out) / "cache" / "saenz_all.parquet")
    top = rank(D, DS1)
    R = Parallel(4)(delayed(one)(out, r, top) for r in range(-1, 50))
    pd.DataFrame([x for r in R for x in r]).to_csv(sys.argv[2], index=False)
