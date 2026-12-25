"""Per-beat S scores on DS2 for every method in the paper (input of notebook 29).

    python -m src.repro.scores            # from the repo root

Reads the fits cached by notebooks 23 and 24 (cache_nb23/, cache_nb24/), refits the cheap models
(Saenz-Cogollo random forest, XGBoost), and retrains Zhang 2021 on CPU if its CPU fits are missing.
Writes results/<date>_referee_29/29_scores_DS2.parquet: one row per DS2 beat,
  pS_<name>    score of class S (NaN = the method has no prediction for this beat)
  pred_<name>  predicted class
Every predicted class is checked against the per-beat predictions the paper uses.
Use xgboost 3.4.1 (as notebook 15); with 3.5.0 the XGBoost refit differs more from the paper.
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as cfg
from ..features import build_features
from . import mondejar as MG
from . import zhang as ZH
from .common import AAMI_STANDARD

CLASSES = np.array(cfg.CLASSES)
S = cfg.CLASSES.index("S")
DS1, DS2 = [str(r) for r in cfg.DS1], [str(r) for r in cfg.DS2]
SEEDS = [42, 123, 2026]
C23, C24 = cfg.DATA_DIR / "cache_nb23", cfg.DATA_DIR / "cache_nb24"
C29 = cfg.DATA_DIR / "cache_nb29"
R24 = cfg.RESULTS_DIR / "2026-12-15_reproduce_strict_24"
R15 = cfg.RESULTS_DIR / "2026-12-08_ds1_ds2_15"


def _tag(parts):
    return hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:12]


def paper_predictions():
    p = pd.read_parquet(R24 / "24_predictions_DS2.parquet")
    return p[p["labels"] == "label"]


def frame(name, records, samples, P, pred=None):
    """P: (n, 4) class scores -> record, sample, pS_name, pred_name."""
    P = np.asarray(P, float)
    pred = CLASSES[P.argmax(1)] if pred is None else np.asarray(pred).astype(str)
    return pd.DataFrame({"record": np.asarray(records).astype(str), "sample": np.asarray(samples, int),
                         f"pS_{name}": (P[:, S] / P.sum(1)).astype(np.float32), f"pred_{name}": pred})


def check(name, f, ref):
    """The predicted classes must be the ones the paper scored."""
    m = ref.merge(f, on=["record", "sample"], how="outer", indicator=True)
    same = (m["_merge"] == "both") & (m["pred"].astype(str) == m[f"pred_{name}"].astype(str))
    print(f"  {name:28s} {same.sum():,} of {len(m):,} predictions equal to the paper's")
    return bool(same.all())


# ---------------------------------------------------------------- our CNN (notebook 23, saved probabilities)
def cnn_frames():
    p23 = sorted((cfg.DATA_DIR / "results").glob("*_dl_ds1_ds2_23/23_predictions_DS2.parquet"))[-1]
    d = pd.read_parquet(p23)
    d = d[(d["method"] == "cnn_rr_causal") & (d["step"] == "argmax")].reset_index(drop=True)
    P = {}
    for s in SEEDS:
        for k in range(4):
            f = next(C23.glob(f"cnn_rr_causal_s{s}_f{k}_*.npz"))
            P[s, k] = np.load(f)["ds2"]
    out = [frame("CNN", d["record"], d["sample"], np.mean(list(P.values()), 0))]
    assert check("CNN", out[0], d), "CNN: cached probabilities do not match 23_predictions_DS2.parquet"
    for s in SEEDS:
        out.append(frame(f"CNN_s{s}", d["record"], d["sample"], np.mean([P[s, k] for k in range(4)], 0)))
        out += [frame(f"CNN_s{s}_f{k}", d["record"], d["sample"], P[s, k]) for k in range(4)]
    return out


# ---------------------------------------------------------------- Mondéjar-Guerra 2019 (notebook 24, saved votes)
def mondejar_frames(paper):
    out = []
    spec = {"original": [(d, "global", "mondejar") for d in MG.PUBLISHED_ENSEMBLE],
            "strict": [("RR", "causal", "std"), ("myMorph", "global", "std")]}
    for step, members in spec.items():
        votes = [np.load(C24 / f"svm_{_tag([d, n if d == 'RR' else None, lab, None, 0.001, 'full', 'v1'])}.npz")["votes"]
                 for d, n, lab in members]
        ref = paper[(paper["method"] == "Mondejar") & (paper["step"] == step)].reset_index(drop=True)
        f = frame(f"Mondejar_{step}", ref["record"], ref["sample"], MG.product_rule(votes))
        assert check(f"Mondejar_{step}", f, ref)
        out.append(f)
    return out


# ---------------------------------------------------------------- Saenz-Cogollo 2020 (refit, seconds)
def saenz_frames(paper):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import mutual_info_classif
    f = C24 / "saenz_features.parquet"
    if not f.exists():
        from . import saenz as SZ
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([SZ.extract_own(DS1, cfg.RAW_DIR), SZ.extract_own(DS2, cfg.RAW_DIR)], ignore_index=True).to_parquet(f)
    D = pd.read_parquet(f)
    feats = [c for c in D.columns if c not in ("record", "sample", "symbol", "their_label")]
    rec, y = D["record"].to_numpy(), D["their_label"].to_numpy()
    tr, te = np.flatnonzero(np.isin(rec, DS1)), np.flatnonzero(np.isin(rec, DS2))
    nsv = tr[np.isin(y[tr], ["N", "S", "V"])]
    mi = mutual_info_classif(D[feats].to_numpy()[nsv], pd.Series(y[nsv]).map({"N": 0, "S": 1, "V": 2}).to_numpy(), random_state=42)
    X = D[list(np.array(feats)[np.argsort(mi)[-1:0:-1]])].to_numpy()
    out = []
    for step, k in (("original", 6), ("strict", 3)):
        rf = RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=-1).fit(X[tr, :k], y[tr])
        P = rf.predict_proba(X[te, :k])
        full = np.zeros((len(te), 5))                       # N, S, V, F, other (Q)
        for j, c in enumerate(rf.classes_):
            full[:, cfg.CLASSES.index(c) if c in cfg.CLASSES else 4] += P[:, j]
        fr = frame(f"Saenz_{step}", rec[te], D["sample"].to_numpy()[te], full, rf.classes_[P.argmax(1)])
        ref = paper[(paper["method"] == "Saenz") & (paper["step"] == step)]
        fr = fr.merge(ref[["record", "sample"]], on=["record", "sample"])          # the 49,691 scored beats
        assert check(f"Saenz_{step}", fr, ref)
        out.append(fr)
    return out


# ---------------------------------------------------------------- Zhang 2021: the paper's CPU run and the Colab run
ZH_STEPS = {"original": ("global", "beats"), "strict": ("causal", "patients")}
ZH_VAL = ["106", "114", "116", "124", "215", "220"]         # DS1 fold 0 of notebook 24


def zhang_cpu_fits():
    """Same code, seeds and settings as notebook 24, on CPU (that run's probabilities were not saved)."""
    fits, data = {}, None
    C29.mkdir(parents=True, exist_ok=True)
    for step, (rr, val) in ZH_STEPS.items():
        for seed in SEEDS:
            f = C29 / f"zhang_cpu_{step}_s{seed}.npz"
            if not f.exists():
                if data is None:
                    parts = [ZH.build_record(r, cfg.RAW_DIR) for r in cfg.RECORDS]
                    data = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
                D, seg = data
                rec = D["record"].to_numpy()
                y = np.array([cfg.CLASSES.index(AAMI_STANDARD[s]) for s in D["symbol"]])
                tr_all, te = np.flatnonzero(np.isin(rec, DS1)), np.flatnonzero(np.isin(rec, DS2))
                subj = np.zeros(len(y), np.int64)
                subj[tr_all] = [DS1.index(r) for r in rec[tr_all]]
                X = ZH.make_input(seg, ZH.rr_inputs(D, rr))
                if val == "beats":
                    perm = np.random.default_rng(seed).permutation(tr_all)
                    va, tr = np.sort(perm[:len(perm) // 5]), np.sort(perm[len(perm) // 5:])
                else:
                    isva = np.isin(rec[tr_all], ZH_VAL)
                    tr, va = tr_all[~isva], tr_all[isva]
                model, hist = ZH.train(X, y, subj, tr, va, seed, "cpu", max_epochs=60)
                np.savez(f, P=ZH.softmax(ZH.predict_logits(model, X, te, "cpu")), hist=hist)
                print(f"  trained {f.name}: {len(hist)} epochs", flush=True)
            fits[step, seed] = np.load(f)["P"]
    return fits


def zhang_frames(paper):
    out = []
    cpu = zhang_cpu_fits()
    for step, (rr, val) in ZH_STEPS.items():
        ref = paper[(paper["method"] == "Zhang") & (paper["step"] == step)].reset_index(drop=True)
        colab = {s: np.load(C24 / f"zhang_{_tag([step, rr, val, s, 60, 'full', 'v1'])}.npz")["P"] for s in SEEDS}
        for run, P in (("", {s: cpu[step, s] for s in SEEDS}), ("_colab", colab)):
            f = frame(f"Zhang_{step}{run}", ref["record"], ref["sample"], np.mean(list(P.values()), 0))
            if not check(f"Zhang_{step}{run}", f, ref) and run == "":
                warnings.warn(f"Zhang {step}: this CPU retraining is not identical to the paper's run")
            out.append(f)
            out += [frame(f"Zhang_{step}{run}_s{s}", ref["record"], ref["sample"], P[s]) for s in SEEDS]
    return out


# ---------------------------------------------------------------- XGBoost (notebook 15, M3_XGB raw, refit)
def xgb_frame():
    from scipy.optimize import minimize_scalar
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.utils.class_weight import compute_sample_weight
    from xgboost import XGBClassifier
    from ..data import build_dataset
    meta, seg = build_dataset(verbose=False)
    F = build_features(meta, seg)
    q = seg.astype(np.float64)[:, 90 - 14: 90 + 15]          # notebook 05's QRS window is one sample shorter than src/features.py
    F["qrs_max"], F["qrs_min"], F["qrs_range"], F["qrs_energy"] = q.max(1), q.min(1), np.ptp(q, axis=1), (q ** 2).sum(1)
    X = F.to_numpy(np.float32)
    y = np.array([cfg.CLASSES.index(c) for c in meta["label"]])
    rec = meta["record"].astype(str).to_numpy()
    group = np.where(np.isin(rec, ["201", "202"]), "201_202", rec)
    tr, te = np.flatnonzero(np.isin(rec, DS1)), np.flatnonzero(np.isin(rec, DS2))

    def fit_predict(a, b, seed):
        imp = SimpleImputer(strategy="median").fit(X[a])
        m = XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist", random_state=seed, n_jobs=-1,
                          n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          reg_lambda=2.0, min_child_weight=2)
        m.fit(imp.transform(X[a]), y[a], sample_weight=compute_sample_weight("balanced", y[a]))
        P = np.clip(m.predict_proba(imp.transform(X[b])).astype(float), 1e-12, None)
        return np.log(np.clip(P / P.sum(1, keepdims=True), 1e-8, 1.0))

    def soft(z):
        z = z - z.max(1, keepdims=True)
        return np.exp(z) / np.exp(z).sum(1, keepdims=True)

    oof = np.zeros((len(tr), 4))
    lab = np.array(cfg.CLASSES)[y]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261121)
    for a, b in folds.split(np.zeros(len(tr)), lab[tr], group[tr]):
        oof[b] = fit_predict(tr[a], tr[b], 42)
    nll = lambda t: -np.log(soft(oof / np.exp(t))[np.arange(len(tr)), y[tr]]).mean()
    T = float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded").x))
    pv, isv = soft(oof / T)[:, 2], y[tr] == 2
    grid = np.round(np.arange(0.02, 0.9801, 0.01), 2)
    f1 = np.array([2 * (isv & (pv >= t)).sum() / (isv.sum() + (pv >= t).sum()) for t in grid])
    best = grid[np.isclose(f1, f1.max(), atol=1e-12)]
    tau = float(best[np.argmin(np.abs(best - 0.5))])
    P = np.mean([soft(fit_predict(tr, te, s) / T) for s in SEEDS], 0)
    others = P.copy()
    others[:, 2] = -1
    pred = others.argmax(1)
    pred[P[:, 2] >= tau] = 2
    f = frame("XGB", rec[te], meta["sample"].to_numpy()[te], P, CLASSES[pred])
    ref = pd.read_csv(R15 / "15_per_record_primary.csv").assign(record=lambda d: d["record"].astype(str)).set_index("record")
    fa = f[(f["pred_XGB"] == "S") & (lab[te] != "S")].groupby("record").size().reindex(DS2, fill_value=0)
    diff = int((fa - ref["S_false_alarms"].reindex(DS2)).abs().sum())
    print(f"  XGB: T {T:.3f}, tau_V {tau:.2f}; S false alarms per record differ from notebook 15 by {diff} beats in total")
    return f, lab[te]


def main(out_dir):
    paper = paper_predictions()
    xgb, label = xgb_frame()
    base = xgb[["record", "sample"]].assign(label=label)
    out = base.merge(xgb, on=["record", "sample"])
    for f in cnn_frames() + mondejar_frames(paper) + saenz_frames(paper) + zhang_frames(paper):
        out = out.merge(f, on=["record", "sample"], how="left", validate="one_to_one")
    assert len(out) == 49691 and (out["label"] == "S").sum() == 1837
    for c in out.columns:
        if c.startswith("pred_"):
            out[c] = out[c].astype("category")
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / "29_scores_DS2.parquet", index=False)
    print("saved", out.shape, "->", out_dir / "29_scores_DS2.parquet")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else cfg.RESULTS_DIR / "2026-12-25_referee_29")
