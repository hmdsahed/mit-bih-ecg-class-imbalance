"""Every strict method with and without the next RR interval (notebook 42, docs/PLAN_42_next_rr.md).

    python -m src.next_rr OUT_DIR METHOD [--workers 4]        # METHOD: Saenz, Mondejar, Alforja, Wang, Zhang, check, collect

Trained on DS1 only. One file per model and database (decision S or not, S probability); saved models are skipped, so the
script can be stopped and started again. "check" compares the published arm with the saved predictions. No score is printed.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as cfg, incart, svdb
from .repro.common import AAMI_STANDARD

DS1, DS2 = [str(r) for r in cfg.DS1], [str(r) for r in cfg.DS2]
SEEDS = range(1, 21)
DBS = ("DS2", "SVDB", "INCART")
ARMS = ("with", "without")
PUBLISHED = {"Wang": "with", "Mondejar": "with", "Alforja": "with", "Saenz": "without", "Zhang": "without"}
S = 1


def source(db):
    return {"DS1": (DS1, cfg.RAW_DIR), "DS2": (DS2, cfg.RAW_DIR), "SVDB": (svdb.RECORDS, svdb.CONVERTED), "INCART": (incart.RECORDS, incart.CONVERTED)}[db]


def aami(sym):
    return np.array([cfg.CLASSES.index(AAMI_STANDARD[x]) if AAMI_STANDARD.get(x) in cfg.CLASSES else 9 for x in sym], np.int8)


def path(out, method, arm, seed, db):
    return Path(out) / f"{method}_{arm}_s{seed:02d}_{db}.npz"


def done(out, method, arm, seed):
    return all(path(out, method, arm, seed, db).exists() for db in DBS)


def save(out, method, arm, seed, db, is_s, p):
    f = path(out, method, arm, seed, db)
    np.savez_compressed(f.with_suffix(".tmp.npz"), s=np.asarray(is_s, bool), p=np.asarray(p, np.float32))
    os.replace(f.with_suffix(".tmp.npz"), f)


def keys(out, method, db, rec, sample, y):
    pd.DataFrame({"record": np.asarray(rec).astype(str), "sample": np.asarray(sample, int), "y": np.asarray(y, np.int8)}).to_parquet(Path(out) / f"keys_{method}_{db}.parquet")


# ------------------------------------------------------------------ Saenz-Cogollo
def saenz(out, workers):
    from sklearn.ensemble import RandomForestClassifier
    from .strict_models import SAENZ_TREES, StrictModels
    M = StrictModels()
    D = {db: M._sz_features(*source(db), db.lower()).reset_index(drop=True) for db in ("DS1", *DBS)}
    top, _ = M._saved("saenz_rf_k3_full.joblib", M._sz_fit)
    for db in DBS:
        keys(out, "Saenz", db, D[db]["record"], D[db]["sample"], aami(D[db]["symbol"]))
    for arm, feats in (("without", list(top)), ("with", list(top) + ["RR+1/avgRR", "RR+1/RR0"])):
        assert arm == "with" or not any("RR+1" in f for f in feats)
        for s in SEEDS:
            if done(out, "Saenz", arm, s):
                continue
            m = RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=s, n_jobs=workers).fit(D["DS1"][feats].to_numpy(), D["DS1"]["their_label"].to_numpy())
            j = list(m.classes_).index("S")
            for db in DBS:
                P = m.predict_proba(D[db][feats].to_numpy())
                save(out, "Saenz", arm, s, db, P.argmax(1) == j, P[:, j])


# ------------------------------------------------------------------ Mondéjar-Guerra
NEXT_MG = (1, 5)                                             # rr_post, and rr_post over its 5-min mean, in rr_matrix


def mondejar(out, workers):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from .repro import mondejar as MG
    from .strict_models import SVM_C
    D = {db: pd.concat(Parallel(workers)(delayed(MG.build_record)(r, source(db)[1]) for r in source(db)[0]), ignore_index=True) for db in ("DS1", *DBS)}
    y = aami(D["DS1"]["symbol"])
    for db in DBS:
        keys(out, "Mondejar", db, D[db]["record"], D[db]["sample"], aami(D[db]["symbol"]))

    def X(db, part):
        if part == "myMorph":
            return MG.descriptor_matrix(D[db], "myMorph", "causal")
        x = MG.rr_matrix(D[db], "causal")
        return x if part == "RR with" else np.delete(x, NEXT_MG, 1)
    V = {}
    parts = ("RR with", "RR without", "myMorph")

    def fit(part):
        x = X("DS1", part)
        sc = StandardScaler().fit(x)
        cw = {c: len(y) / max(1, (y == c).sum()) for c in range(4)}
        return sc, SVC(C=SVM_C, kernel="rbf", gamma="auto", class_weight=cw, decision_function_shape="ovo").fit(sc.transform(x), y)
    models = dict(zip(parts, Parallel(workers)(delayed(fit)(p) for p in parts)))
    print("SVMs trained", flush=True)
    for part, (sc, m) in models.items():
        for db in DBS:
            dec = Parallel(workers)(delayed(m.decision_function)(x) for x in np.array_split(sc.transform(X(db, part)), 32))
            V[part, db] = MG.ovo_votes(np.concatenate(dec), m.classes_)
        print("scored", part, flush=True)
    for arm in ARMS:
        for db in DBS:
            P = MG.product_rule([V[f"RR {arm}", db], V["myMorph", db]])
            save(out, "Mondejar", arm, 0, db, P.argmax(1) == S, P[:, S] / P.sum(1))


# ------------------------------------------------------------------ Alforja and Aban
def alforja(out, workers):
    from . import alforja_runs as AR
    from .repro import alforja as A
    D, X = AR.data(Path(out) / "alforja", "mit")
    rec, y = D["record"].astype(str).to_numpy(), D["y"].to_numpy()
    tr, te = np.isin(rec, DS1), np.isin(rec, DS2)
    T = {"DS2": (D[te], X[te]), "SVDB": AR.data(Path(out) / "alforja", "svdb"), "INCART": AR.data(Path(out) / "alforja", "incart")}
    for db in DBS:
        keys(out, "Alforja", db, T[db][0]["record"], T[db][0]["sample"], T[db][0]["y"])
    drop = [A.LENGTH + A.ENG21.index(c) for c in ("rr_post_sec", "rr_post_norm", "rr_pre_post_ratio")]
    for arm, s in [("with", 1)] + [("without", s) for s in SEEDS]:      # the other "with" seeds are saved (notebook 39)
        if done(out, "Alforja", arm, s):
            continue
        f = (lambda x: x) if arm == "with" else (lambda x: np.delete(x, drop, 1))
        m = A.fit(f(X[tr]), y[tr], 0.85, seed=s)
        for db in DBS:
            P = A.predict_proba(m, f(T[db][1]))
            save(out, "Alforja", arm, s, db, P.argmax(1) == S, P[:, S])
        print("Alforja", arm, s, flush=True)


# ------------------------------------------------------------------ Wang
def _wang(out, arm, s):
    import torch
    from sklearn.preprocessing import RobustScaler
    from . import wang_runs as WR
    from .repro import wang as W
    torch.set_num_threads(1)
    D, X = WR.data(out)
    rec, y = D["record"].astype(str).to_numpy(), D["y"].to_numpy()
    tr, te = np.flatnonzero(np.isin(rec, DS1)), np.flatnonzero(np.isin(rec, DS2))
    raw = W.rr_matrix(D, "causal")                                      # pre, post, ratio, local
    sc = RobustScaler().fit(raw[tr])

    def rr(m):
        r = sc.transform(m).astype(np.float32)
        if arm == "without":
            r[:, [1, 2]] = 0
        return r
    R = rr(raw)
    net = W.train(X, R, y, tr, s, "ce")
    for db in DBS:
        if db == "DS2":
            x, r = X[te], R[te]
        else:
            d, x = WR.data(out, db.lower())
            r = rr(W.rr_matrix(d, "causal"))
        P = W.predict_proba(net, x, r)
        save(out, "Wang", arm, s, db, P.argmax(1) == S, P[:, S])


def wang_keys(out):
    from . import wang_runs as WR
    for db in DBS:
        d = WR.data(out, "mit" if db == "DS2" else db.lower())[0]
        d = d[d["record"].astype(str).isin(source(db)[0])]
        keys(out, "Wang", db, d["record"], d["sample"], d["y"])


# ------------------------------------------------------------------ Zhang-style
def zhang_record(r, raw):
    """Beats of zhang.build_record plus the next RR interval (the last beat of a record gets its previous RR)."""
    from .repro import zhang as ZH
    from .repro.common import BEAT_SYMBOLS, read_record
    D, seg = ZH.build_record(r, raw)
    _, smp, sym = read_record(r, raw)
    s = smp[np.isin(sym, list(BEAT_SYMBOLS))]
    i = np.searchsorted(s, D["sample"].to_numpy())
    assert (s[i] == D["sample"].to_numpy()).all()
    post = np.r_[np.diff(s) / ZH.FS, np.nan][i]
    return D.assign(post=np.where(np.isfinite(post), post, D["pre"])), seg


def zhang_input(D, seg, arm):
    from .repro import zhang as ZH
    X = ZH.make_input(seg, ZH.rr_inputs(D, "causal"))
    if arm == "with":
        n = np.column_stack([D["post"] / D["avg_causal"], D["post"] / D["near"]]).astype(np.float32)
        X = np.concatenate([X, np.repeat(n[:, :, None], ZH.L, 2)], 1)
    return X


def zhang_data(out):
    f = Path(out) / "data" / "zhang.joblib"
    import joblib
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        T = {}
        for db, recs, raw in (("mit", [str(r) for r in cfg.RECORDS], cfg.RAW_DIR), ("SVDB", *source("SVDB")), ("INCART", *source("INCART"))):
            p = Parallel(4)(delayed(zhang_record)(r, raw) for r in recs)
            T[db] = pd.concat([q[0] for q in p], ignore_index=True), np.concatenate([q[1] for q in p])
        for db in DBS:
            d = T["mit" if db == "DS2" else db][0]
            d = d[d["record"].astype(str).isin(source(db)[0])]
            keys(out, "Zhang", db, d["record"], d["sample"], aami(d["symbol"]))
        joblib.dump(T, f)
    return joblib.load(f, mmap_mode="r")


def _zhang(out, arm, s):
    import torch
    from torch import nn
    from .repro import zhang as ZH
    from .seed_study import ZHANG_MAX_EPOCHS, ZHANG_VAL
    torch.set_num_threads(1)
    T = zhang_data(out)
    D, seg = T["mit"]
    rec, y = D["record"].astype(str).to_numpy(), aami(D["symbol"]).astype(np.int64)
    tr, te = np.flatnonzero(np.isin(rec, DS1)), np.flatnonzero(np.isin(rec, DS2))
    subj = np.zeros(len(y), np.int64)
    subj[tr] = [DS1.index(r) for r in rec[tr]]
    va = np.isin(rec[tr], ZHANG_VAL)
    X = zhang_input(D, seg, arm)
    if arm == "with":                                                   # the same network with 5 input channels
        class Net(ZH.ZhangNet):
            def __init__(self, n_subjects):
                super().__init__(n_subjects)
                self.enc[0] = nn.Conv1d(X.shape[1], 16, 3, 1, 0, bias=False)
        ZH.ZhangNet, old = Net, ZH.ZhangNet
    try:
        model, _ = ZH.train(X, y, subj, tr[~va], tr[va], s, "cpu", max_epochs=ZHANG_MAX_EPOCHS)
    finally:
        if arm == "with":
            ZH.ZhangNet = old
    for db in DBS:
        x, i = (X, te) if db == "DS2" else (zhang_input(*T[db], arm), np.arange(len(T[db][0])))
        P = ZH.softmax(ZH.predict_logits(model, x, i, "cpu"))
        save(out, "Zhang", arm, s, db, P.argmax(1) == S, P[:, S])


def nets(out, workers, method, fun, arms):
    jobs = [(a, s) for s in SEEDS for a in ARMS if a in arms or s == 1]
    jobs = [j for j in jobs if not done(out, method, *j)]
    print(f"{method}: {len(jobs)} networks to train", flush=True)
    Parallel(workers, verbose=10)(delayed(fun)(out, *j) for j in jobs)


# ------------------------------------------------------------------ comparison with the saved predictions, and one small table
def saved(method, db):
    """Saved S decisions of the published arm: record, sample and one column per seed."""
    R = cfg.RESULTS_DIR
    num = lambda c: c.astype(str).eq("S")
    if method in ("Wang", "Alforja") or (method == "Zhang" and db != "INCART"):
        f, a = {"Wang": ("2026-12-26_wang_36/36_{}_wang.parquet", "wang_strict"), "Alforja": ("2026-12-27_alforja_39/39_{}_alforja.parquet", "alforja"),
                "Zhang": ("2026-12-25_seed_stability_33/33_probs_DS2_zhang.parquet" if db == "DS2" else "2026-12-26_round2_34/34_seeds_SVDB.parquet", "zhang_strict")}[method]
        d = pd.read_parquet(R / f.format("probs_DS2" if db == "DS2" else f"seeds_{db}"))
        return pd.DataFrame({"record": d["record"].astype(str), "sample": d["sample"], **{s: d[f"{a}_s{s:02d}_pred"] == S for s in SEEDS}})
    if method == "Saenz" and db != "INCART":
        d = pd.read_parquet(R / "2026-12-26_third_report_35" / f"35_saenz_seeds_{db}.parquet")
        return pd.DataFrame({"record": d["record"].astype(str), "sample": d["sample"], **{s: d[f"k3_s{s:02d}"] == S for s in SEEDS}})
    if method == "Mondejar" and db != "INCART":
        d = pd.read_parquet(R / "2026-12-25_svdb_strict_31" / "31_predictions.parquet")
        d = d[(d["db"].astype(str) == db) & d["pred_Mondejar"].notna()]
        return pd.DataFrame({"record": d["record"].astype(str), "sample": d["sample"], 0: num(d["pred_Mondejar"])})
    if method == "Mondejar":
        d = pd.read_parquet(R / "2026-12-18_incart_strict_27" / "27_predictions_INCART.parquet")
        d = d[d["method"].astype(str) == "Mondejar"]
        return pd.DataFrame({"record": d["record"].astype(str), "sample": d["sample"], 0: num(d["pred"])})
    return None                                                          # single seeds of Saenz and Zhang were never run on INCART


def check(out, methods):
    for m in methods:
        for db in DBS:
            old = saved(m, db)
            k = pd.read_parquet(Path(out) / f"keys_{m}_{db}.parquet")
            seeds = [s for s in (0, *SEEDS) if path(out, m, PUBLISHED[m], s, db).exists()]
            if old is None:
                print(f"{m} {db}: nothing saved to compare, {len(seeds)} seeds", flush=True)
                continue
            j = k[["record", "sample"]].reset_index().merge(old.reset_index(drop=True), on=["record", "sample"], validate="one_to_one")
            diff = [int((np.load(path(out, m, PUBLISHED[m], s, db))["s"][j["index"]] != j[s].to_numpy()).sum()) for s in seeds]
            print(f"{m} {db}: {len(seeds)} seeds, {len(j):,} beats compared ({len(old) - len(j)} saved beats missing); different decisions, worst seed: {max(diff)}", flush=True)


def published_beats(method, db):
    """The beats scored in the published results (record, sample)."""
    R = cfg.RESULTS_DIR
    if method in ("Wang", "Alforja", "Zhang") and not (method == "Zhang" and db == "INCART"):
        d = saved(method, db)
        if method == "Alforja":                                          # the few beats that the RR rule table also has (notebook 40)
            r = pd.read_parquet(R / "2026-12-27_referee_37" / "37_rr_rule.parquet", columns=["db", "record", "sample"])
            d = d.merge(r[r["db"].astype(str) == db][["record", "sample"]].astype({"record": str}), on=["record", "sample"])
    elif db == "INCART":
        d = pd.read_parquet(R / "2026-12-18_incart_strict_27" / "27_predictions_INCART.parquet")
        d = d[d["method"].astype(str) == method]
    elif db == "DS2" and method == "Saenz":
        d = pd.read_parquet(R / "2026-12-25_referee_29" / "29_scores_DS2.parquet", columns=["record", "sample"])
    else:
        d = pd.read_parquet(R / "2026-12-25_svdb_strict_31" / "31_predictions.parquet")
        cols = [f"pred_{m}" for m in (("CNN", "Mondejar", "Saenz", "Zhang") if db == "SVDB" else (method,))]
        d = d[(d["db"].astype(str) == db) & d[cols].notna().all(axis=1)]
    return pd.DataFrame({"record": d["record"].astype(str), "sample": d["sample"].astype(int)}).reset_index(drop=True)


def probabilities(out, method, arm, db):
    """(beats table, S decisions, S probabilities), one column per seed, for the published beats."""
    k = pd.read_parquet(Path(out) / f"keys_{method}_{db}.parquet")
    i = published_beats(method, db).merge(k.reset_index(), on=["record", "sample"], how="left", validate="one_to_one")
    assert i["index"].notna().all()
    ix = i["index"].to_numpy(int)
    seeds = [0] if method == "Mondejar" else list(SEEDS)
    if arm == "with" and method in ("Wang", "Alforja"):                  # the 20 published seeds (notebooks 36 and 39)
        f, a = {"Wang": ("2026-12-26_wang_36/36_{}_wang.parquet", "wang_strict"), "Alforja": ("2026-12-27_alforja_39/39_{}_alforja.parquet", "alforja")}[method]
        d = pd.read_parquet(cfg.RESULTS_DIR / f.format("probs_DS2" if db == "DS2" else f"seeds_{db}")).astype({"record": str})
        d = i[["record", "sample"]].merge(d, on=["record", "sample"], validate="one_to_one")
        assert len(d) == len(i)
        return i, np.stack([d[f"{a}_s{s:02d}_pred"] == S for s in seeds], 1), np.stack([d[f"{a}_s{s:02d}_S"] for s in seeds], 1)
    z = [np.load(path(out, method, arm, s, db)) for s in seeds]
    return i, np.stack([q["s"][ix] for q in z], 1), np.stack([q["p"][ix] for q in z], 1)


def collect(out, results):
    """Files of notebook 42: S decisions of every seed, per-record PR-AUC, and S counts at the DS1 thresholds of notebook 41."""
    from sklearn.metrics import average_precision_score
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    th = pd.read_csv(cfg.RESULTS_DIR / "2026-12-27_major_review_41" / "41_thresholds_DS1.csv").set_index("method")["t, per record"]
    th = th.rename({"Mondéjar": "Mondejar", "Zhang-style": "Zhang"})
    AP, TU = [], []
    for m in PUBLISHED:
        for db in DBS:
            col = {}
            for arm in ARMS:
                i, d, p = probabilities(out, m, arm, db)
                y, unit = i["y"].to_numpy(), (i["record"].map(incart.PATIENT_OF) if db == "INCART" else i["record"]).to_numpy(str)
                col |= {f"{arm}_{j:02d}": d[:, j] for j in range(d.shape[1])}
                for u in np.unique(unit):
                    k = unit == u
                    if (y[k] == S).any():
                        AP += [(m, db, arm, u, j, average_precision_score(y[k] == S, p[k, j])) for j in range(p.shape[1])]
                    if arm == PUBLISHED[m]:
                        q = p[k].astype(float) + 1e-9 >= th[m]
                        t = (y[k] == S)[:, None]
                        TU += [(m, db, u, j, *c) for j, c in enumerate(zip((q & t).sum(0), (q & ~t).sum(0), (~q & t).sum(0)))]
            pd.concat([i[["record", "sample", "y"]].astype({"record": "category", "sample": np.int32}), pd.DataFrame(col)], axis=1).to_parquet(
                results / f"42_S_decisions_{m}_{db}.parquet", index=False, compression="zstd", compression_level=15)
            print("collected", m, db, flush=True)
    pd.DataFrame(AP, columns=["method", "database", "arm", "unit", "seed", "PR-AUC"]).to_parquet(results / "42_pr_auc.parquet", index=False)
    pd.DataFrame(TU, columns=["method", "database", "unit", "seed", "TP", "FP", "FN"]).to_parquet(results / "42_tuned_counts_published_arm.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("method")
    ap.add_argument("--results", default=str(cfg.RESULTS_DIR / "2026-12-27_next_rr_42"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    svdb.prepare() if len(list(svdb.CONVERTED.glob("*.dat"))) < 78 else None
    incart.prepare() if len(list(incart.CONVERTED.glob("*.dat"))) < 75 else None
    if a.method == "Wang":
        wang_keys(a.out)
        nets(a.out, a.workers, "Wang", _wang, ("without",))
    elif a.method == "Zhang":
        zhang_data(a.out)
        nets(a.out, a.workers, "Zhang", _zhang, ARMS)
    elif a.method == "check":
        check(a.out, [m for m in PUBLISHED if (Path(a.out) / f"keys_{m}_DS2.parquet").exists()])
    elif a.method == "collect":
        collect(a.out, a.results)
    else:
        {"Saenz": saenz, "Mondejar": mondejar, "Alforja": alforja}[a.method](a.out, a.workers)
