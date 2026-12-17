"""Builds notebooks/24_reproduce_published_strict.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 24 — Published methods, reproduced under their own protocol and under our strict protocol

**Question.** Published DS1→DS2 papers report S-F1 0.5–0.84; our strict models get 0.20–0.51. Is the gap the *model* or the *protocol*? We re-run four representative published methods twice on the same DS2 beats:

1. **Original protocol** = what the paper did. This checks that our reproduction matches the reported numbers.
2. **Strict protocol** = our rules, the same for every method (and for our own models):
   * **DS1 only for every choice**: features, configuration, number of features, ensemble members, early stopping. DS2 is used once, at the end.
   * **Causal RR normalisation**: a beat may only use RR intervals up to itself (+1 beat where the method needs RR+1), e.g. the trailing 5-min mean, never the whole recording's mean.
   * **Standard AAMI labels** (de Chazal 2004: e, j → N).
   * **Validation on held-out patients**, never on random beats of the training patients.

Protocol factors are switched **one at a time, cumulatively**, so the table shows how much S-F1 each factor is worth.

| Method | Code | Original protocol | Steps to strict |
|---|---|---|---|
| de Chazal 2004, LDA | none public, our re-implementation (fixed windows instead of ecgpuwave fiducials) | whole-record mean RR, local RR uses ±5 beats; configuration chosen on DS1 | causal RR |
| Mondéjar-Guerra 2019, SVM ensemble | public; our Python 3 re-implementation of it | e, j labelled S; RR ÷ whole-record mean; ensemble = best of 26 sets × 4 rules on DS2 | AAMI labels → causal RR → ensemble chosen on DS1 |
| Saenz-Cogollo 2020, random forest | public; our re-implementation (+ optional cell running theirs) | already causal (last 32 beats); 6 features read from the DS2 curve | number of features chosen on DS1 |
| Zhang 2021, adversarial CNN | none public, our re-implementation | RR ÷ whole-record mean; validation = random 20% of DS1 beats | patient validation → causal RR |

**Scoring.** Gross statistics over the same DS2 beats for every method (de Chazal 2004 reference set, 49,712 beats, AAMI labels). Reported for the full DS2 (as the papers) and **without record 232**, which holds 1,382 of 1,837 DS2 S beats. 95% CIs by resampling DS2 records.

**How to run.** Colab, then *Run all*. A GPU only speeds up Zhang 2021. `MODE = "full"`: about 1.5–2.5 h on Colab CPU (the SVMs dominate), less with a GPU; every fit is cached on Drive, so you can stop and resume. `"quick"`: Zhang with 1 seed and ≤ 30 epochs.
""")

md("## 0. Setup (Colab or local)")
code(r"""
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/hmdsahed/mit-bih-ecg-class-imbalance.git"
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ.setdefault("ECG_DATA_DIR", "/content/drive/MyDrive/mitbih_data")   # data + cache survive restarts
    repo = Path("/content/mit-bih-ecg-class-imbalance")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    os.chdir(repo / "notebooks")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb"], check=True)

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))
print("Repo:", REPO_ROOT, "| Colab:", IN_COLAB)
""")

md("## 1. Settings")
code(r"""
# ===================== USER SETTINGS =====================
MODE = os.environ.get("NB24_MODE", "full")          # "full", "quick" (Zhang: 1 seed, <= 30 epochs) or "smoke" (code check only)
RUN_AUTHORS_SAENZ = False                           # True: also run Saenz-Cogollo's own feature code (section 6b)
# =========================================================

import json, time, hashlib, itertools, warnings
from datetime import date
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import wfdb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from src import config as cfg
from src.metrics import summary, confusion
from src.utils import get_device
from src.repro import dechazal as DC, mondejar as MG, saenz as SZ, zhang as ZH
from src.repro.common import AAMI_STANDARD, AAMI_MONDEJAR

try:
    display
except NameError:
    display = print
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
assert MODE in {"full", "quick", "smoke"}

METHODS = os.environ.get("NB24_METHODS", "dechazal,mondejar,saenz,zhang").split(",")
CLASSES = cfg.CLASSES
DS1 = [str(r) for r in cfg.DS1]; DS2 = [str(r) for r in cfg.DS2]
RAW_DIR = cfg.RAW_DIR
N_FOLDS, FOLD_SEED = 4, 20261215                    # same DS1 folds for every method's DS1-only choices
SVM_C = 0.001                                       # Mondejar: C of every SVM (paper: chosen by CV on DS1)
SAENZ_TREES, SAENZ_K_PAPER, SAENZ_K_GRID = 40, 6, list(range(1, 21))
ZHANG_SEEDS = [42, 123, 2026] if MODE == "full" else [42]
ZHANG_MAX_EPOCHS = {"full": 60, "quick": 30, "smoke": 2}[MODE]
SMOKE_FRACTION = 0.05                               # smoke only: train on 5% of DS1 beats
BOOTSTRAP_REPS = 2000 if MODE == "full" else 300
N_JOBS = os.cpu_count() or 1

CACHE_DIR = cfg.DATA_DIR / "cache_nb24"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_BASE = cfg.DATA_DIR / "results" if IN_COLAB else cfg.RESULTS_DIR   # Colab: keep results on Drive
RUN_DIR = RESULTS_BASE / f"{date.today().isoformat()}_reproduce_strict_24{'' if MODE == 'full' else '_' + MODE}"
RUN_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = get_device()
torch.set_num_threads(N_JOBS)
print(f"mode {MODE} | methods {METHODS} | cpus {N_JOBS} | device {DEVICE}")
print("data:", cfg.DATA_DIR, "| results:", RUN_DIR)

def cached(name, build):
    # parquet cache for one feature table
    f = CACHE_DIR / f"{name}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    df = build()
    df.to_parquet(f)
    return df

def smoke_subset(idx, seed=0):
    if MODE != "smoke":
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, max(200, int(SMOKE_FRACTION * len(idx))), replace=False))
""")

md("""
## 2. Data and the common scoring set

Download as in notebook 23. The **reference set** = every N/S/V/F beat (AAMI, e/j → N) of the 44 non-paced records whose 180-sample window fits in the record (notebook 05 rule). Each method builds its own features and beats; predictions are matched to the reference set by (record, annotation sample).
""")
code(r"""
def ensure_mitdb(dest=RAW_DIR):
    dest.mkdir(parents=True, exist_ok=True)
    need = [f"{r}.{e}" for r in cfg.RECORDS for e in ("hea", "dat", "atr")]
    missing = [n for n in need if not (dest / n).exists()]
    if not missing:
        return
    print(f"Downloading {len(missing)} MIT-BIH files to {dest} ...")
    try:
        wfdb.dl_database("mitdb", dl_dir=str(dest), records=sorted({n.split('.')[0] for n in missing}))
    except Exception as e:                      # PhysioNet down or blocked: official AWS open-data mirror
        print("PhysioNet failed:", type(e).__name__, "-> using physionet-open S3 mirror")
        import urllib.request
        for n in missing:
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/{n}", dest / n)
    assert not [n for n in need if not (dest / n).exists()], "download incomplete"

ensure_mitdb()

def build_reference():
    rows = []
    for r in cfg.RECORDS:
        n = wfdb.rdheader(str(RAW_DIR / str(r))).sig_len
        ann = wfdb.rdann(str(RAW_DIR / str(r)), "atr")
        for s, sym in zip(ann.sample, ann.symbol):
            if sym in AAMI_STANDARD and s - cfg.WIN_BEFORE >= 0 and s + cfg.WIN_AFTER <= n:
                rows.append((str(r), int(s), sym, AAMI_STANDARD[sym], AAMI_MONDEJAR[sym]))
    return pd.DataFrame(rows, columns=["record", "sample", "symbol", "label", "label_mondejar"])

REF = cached("reference_beats", build_reference)
REF["set"] = np.where(REF["record"].isin(DS1), "DS1", "DS2")
REF_COUNTS = {"DS1": {"N": 45866, "S": 944, "V": 3788, "F": 415}, "DS2": {"N": 44259, "S": 1837, "V": 3221, "F": 388}}
cnt = REF.groupby(["set", "label"]).size().unstack(0).reindex(CLASSES)
display(cnt)
for s in ("DS1", "DS2"):
    for c in CLASSES:
        assert abs(cnt.loc[c, s] - REF_COUNTS[s][c]) <= max(5, round(0.01 * REF_COUNTS[s][c])), (s, c)
print("PASS: class counts match de Chazal 2004 (tolerance max(5, 1%)).")
print("DS2 S beats with Mondejar's labels (e, j -> S):", int(((REF["set"] == "DS2") & (REF["label_mondejar"] == "S")).sum()),
      "| paper Table 7: 2,050")

REF2 = REF[REF["set"] == "DS2"].reset_index(drop=True)

# DS1 folds by record (stratified so each fold has some S and V); used by every DS1-only choice
r1 = REF[REF["set"] == "DS1"]
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
FOLD_OF = {}
for k, (_, va) in enumerate(sgkf.split(r1, r1["label"], groups=r1["record"])):
    FOLD_OF.update({rec: k for rec in r1["record"].iloc[va].unique()})
display(pd.DataFrame({"fold": range(N_FOLDS), "records": [" ".join(sorted(r for r, f in FOLD_OF.items() if f == k)) for k in range(N_FOLDS)]}))
assert set(FOLD_OF) == set(DS1)
""")

md("""
## 3. Scoring helpers

* `score()` matches a method's DS2 predictions to the reference set and returns per-class Se, +P, F1, macro-F1, on the full DS2 and without record 232. Beats a method has no prediction for (record edges) are listed as `coverage`.
* A predicted class outside N/S/V/F (Saenz's RF can say Q) counts as an error.
* 95% CI: resample the 22 DS2 records (sum of per-record confusion matrices).
""")
code(r"""
STEPS, PREDS, PRED_ROWS = [], {}, []   # one row per (method, step); predictions kept for CIs and saved per beat

def _metrics(y, p, prefix=""):
    s = summary(y, p)
    out = {f"{prefix}{c}_{k}": s[f"{kk}_{c}"] * (100 if k != "F1" else 1)
           for c in CLASSES for k, kk in [("Se", "recall"), ("+P", "precision"), ("F1", "f1")]}
    out[f"{prefix}macro_F1"] = s["macro_f1"]
    out[f"{prefix}accuracy"] = s["accuracy"]
    return out

def score(method, step, desc, pred_df, labels="label", show=True):
    # pred_df: columns record, sample, pred
    m = REF2.merge(pred_df[["record", "sample", "pred"]], on=["record", "sample"], how="left")
    cov = m["pred"].notna().mean()
    m = m[m["pred"].notna()]
    y, p, rec = m[labels].to_numpy(), m["pred"].astype(str).to_numpy(), m["record"].to_numpy()
    row = {"method": method, "step": step, "protocol": desc, "labels": labels, "beats": len(m), "coverage": cov,
           **_metrics(y, p), **_metrics(y[rec != "232"], p[rec != "232"], "no232_")}
    STEPS.append(row)
    PREDS[(method, step, labels)] = (y, p, rec)
    PRED_ROWS.append(pd.DataFrame({"method": method, "step": step, "labels": labels, "record": rec,
                                   "sample": m["sample"].to_numpy(), "label": y, "pred": p}))
    if show:
        print(f"{method:9s} {step:22s} [{labels:14s}] S Se/+P {row['S_Se']:5.1f}/{row['S_+P']:5.1f}  S-F1 {row['S_F1']:.3f} "
              f"(no 232: {row['no232_S_F1']:.3f})  V-F1 {row['V_F1']:.3f}  macro-F1 {row['macro_F1']:.3f}  coverage {cov:.4f}")
    return row

def ci_record_bootstrap(y, p, rec, n_boot=BOOTSTRAP_REPS, seed=20261215):
    ci = {c: i for i, c in enumerate(CLASSES)}
    yi = np.array([ci[c] for c in y]); pi = np.array([ci.get(c, 4) for c in p])     # 4 = predicted Q / other
    recs = np.unique(rec)
    CM = np.zeros((len(recs), 4, 5), int)
    for k, r in enumerate(recs):
        mk = rec == r
        np.add.at(CM[k], (yi[mk], pi[mk]), 1)
    def f1s(cm):
        tp = np.diag(cm[:, :4]).astype(float); sup = cm.sum(1); prd = cm[:, :4].sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(tp > 0, 2 * tp / (sup + prd), 0.0)
        f = np.where(sup > 0, f, np.nan)
        return {"S_F1": f[1], "V_F1": f[2], "macro_F1": np.nanmean(f)}
    rng = np.random.default_rng(seed)
    boots = [f1s(CM[rng.integers(0, len(recs), len(recs))].sum(0)) for _ in range(n_boot)]
    pt = f1s(CM.sum(0))
    return {k: (pt[k], *np.nanpercentile([b[k] for b in boots], [2.5, 97.5])) for k in pt}

def oof_macro_f1(y, p):
    return summary(y, p)["macro_f1"]
""")

md("""
## 4. de Chazal 2004 — linear discriminants (our re-implementation)

Paper: configuration chosen on DS1, so the selection is already clean; the protocol issue is the RR context (whole-record mean, ±5-beat local mean). We choose among 5 feature configurations by DS1 cross-validation (by record) in **both** protocols, as the paper did. No public code and no ecgpuwave here: morphology windows are fixed around R, so this is *de Chazal-style*, not an exact copy.
""")
code(r"""
if "dechazal" in METHODS:
    D_DC = cached("dechazal_features", lambda: pd.concat([DC.build_record(r, RAW_DIR) for r in cfg.RECORDS], ignore_index=True))
    y_dc = D_DC["symbol"].map(AAMI_STANDARD).to_numpy()
    rec_dc = D_DC["record"].to_numpy()
    tr_dc = smoke_subset(np.flatnonzero(np.isin(rec_dc, DS1)))
    te_dc = np.flatnonzero(np.isin(rec_dc, DS2))
    fold_dc = np.array([FOLD_OF.get(r, -1) for r in rec_dc])
    morph = [c for c in D_DC.columns if c[:2] in ("qa", "ta", "qb", "tb") and c[2:].isdigit()]
    na = sum(c[:2] in ("qa", "ta") for c in morph)
    DC_CONFIGS = {"RR": list(range(4)), "RR+QRSw": list(range(6)),
                  "RR+QRSw+leadA": list(range(6 + na)),
                  "RR+QRSw+leadB": list(range(6)) + list(range(6 + na, 6 + len(morph))),
                  "RR+QRSw+leadA+B": list(range(6 + len(morph)))}

    def lda():
        return LinearDiscriminantAnalysis(priors=[0.25] * 4)   # equal class weight (paper: weighted likelihood)

    dc_rows = []
    for rr in ("global", "causal"):
        X = DC.feature_matrix(D_DC, rr)
        for name, cols in DC_CONFIGS.items():
            oof = np.empty(len(tr_dc), object)
            for k in range(N_FOLDS):
                a, b = tr_dc[fold_dc[tr_dc] != k], fold_dc[tr_dc] == k
                oof[b] = lda().fit(X[a][:, cols], y_dc[a]).predict(X[tr_dc[b]][:, cols])
            p2 = lda().fit(X[tr_dc][:, cols], y_dc[tr_dc]).predict(X[te_dc][:, cols])
            s2 = summary(y_dc[te_dc], p2)
            dc_rows.append({"rr": rr, "config": name, "DS1_OOF_macroF1": oof_macro_f1(y_dc[tr_dc], oof),
                            "DS2_S_F1 (not used to choose)": s2["f1_S"], "DS2_macroF1 (not used to choose)": s2["macro_f1"],
                            "_pred": p2})
    DC_TAB = pd.DataFrame(dc_rows)
    display(DC_TAB.drop(columns="_pred").round(3))
    for rr, step, desc in [("global", "original", "paper: whole-record RR context; config chosen on DS1"),
                           ("causal", "strict", "causal RR (trailing 5 min, previous 10 beats); config chosen on DS1")]:
        t = DC_TAB[DC_TAB["rr"] == rr]
        best = t.loc[t["DS1_OOF_macroF1"].idxmax()]
        print(f"{step}: DS1 picks {best['config']}")
        score("deChazal", step, desc + f" -> {best['config']}",
              pd.DataFrame({"record": rec_dc[te_dc], "sample": D_DC["sample"].to_numpy()[te_dc], "pred": best["_pred"]}))
    DC_TAB.drop(columns="_pred").to_csv(RUN_DIR / "24_dechazal_configs.csv", index=False)
""")

md("""
## 5. Mondéjar-Guerra 2019 — SVM ensemble (re-implementation of their public code)

Their code: one RBF SVM per descriptor (RR, wavelets, HOS, own morphology, LBP), C = 0.001, γ = 1/n_features, class weight n/n_c, one-vs-one votes through a sigmoid, product rule. The published ensemble is RR + wavelets + HOS + own morphology (Table 6).

Steps (cumulative): **original** → **+ AAMI labels** (e, j → N, in training and scoring) → **+ causal RR** (÷ trailing 5-min mean instead of the whole-record mean) → **strict** = + ensemble members chosen by DS1 cross-validation (31 subsets of the 5 SVMs, product rule).

The SVM fits take most of this notebook's time (30 fits, about 2–5 min each, run in parallel and cached).
""")
code(r"""
if "mondejar" in METHODS:
    D_MG = cached("mondejar_features", lambda: pd.concat([MG.build_record(r, RAW_DIR) for r in cfg.RECORDS], ignore_index=True))
    rec_mg = D_MG["record"].to_numpy()
    Y_MG = {"mondejar": D_MG["symbol"].map(AAMI_MONDEJAR).to_numpy(), "std": D_MG["symbol"].map(AAMI_STANDARD).to_numpy()}
    tr_mg = smoke_subset(np.flatnonzero(np.isin(rec_mg, DS1)))
    te_mg = np.flatnonzero(np.isin(rec_mg, DS2))
    fold_mg = np.array([FOLD_OF.get(r, -1) for r in rec_mg])
    XMG = {}
    def xmg(desc, norm):
        key = (desc, norm if desc == "RR" else None)
        if key not in XMG:
            XMG[key] = MG.descriptor_matrix(D_MG, desc, norm)
        return XMG[key]

    def svm_job(desc, norm, labels, fold):
        # fold = None: train on DS1, predict DS2; fold = k: train on DS1 minus fold k, predict fold k
        tag = json.dumps([desc, norm if desc == "RR" else None, labels, fold, SVM_C, MODE, "v1"])
        f = CACHE_DIR / f"svm_{hashlib.sha1(tag.encode()).hexdigest()[:12]}.npz"
        if f.exists():
            return dict(np.load(f))
        X, y = xmg(desc, norm), np.array([CLASSES.index(c) for c in Y_MG[labels]])
        if fold is None:
            a, b = tr_mg, te_mg
        else:
            a, b = tr_mg[fold_mg[tr_mg] != fold], tr_mg[fold_mg[tr_mg] == fold]
        sc = StandardScaler().fit(X[a])
        cw = {c: len(a) / max(1, (y[a] == c).sum()) for c in range(4)}
        t = time.time()
        m = SVC(C=SVM_C, kernel="rbf", gamma="auto", class_weight=cw, decision_function_shape="ovo").fit(sc.transform(X[a]), y[a])
        out = {"idx": b, "votes": MG.ovo_votes(m.decision_function(sc.transform(X[b])), m.classes_), "secs": time.time() - t}
        np.savez(f, **out)
        return out

    jobs = ([(d, "global", "mondejar", None) for d in MG.PUBLISHED_ENSEMBLE] +
            [(d, "global", "std", None) for d in MG.PUBLISHED_ENSEMBLE] +
            [("RR", "causal", "std", None), ("lbp", "causal", "std", None)] +
            [(d, "causal", "std", k) for d in MG.DESCRIPTORS for k in range(N_FOLDS)])
    t0 = time.time()
    res = Parallel(n_jobs=min(N_JOBS, len(jobs)), verbose=5)(delayed(svm_job)(*j) for j in jobs)
    SVMR = dict(zip(jobs, res))
    print(f"{len(jobs)} SVM fits ready ({(time.time() - t0) / 60:.1f} min this session)")

    def mg_pred(members, norm, labels):
        votes = [SVMR[(d, norm if d == "RR" else "global", labels, None)]["votes"] if d != "lbp"
                 else SVMR[("lbp", "causal", "std", None)]["votes"] for d in members]
        p = np.array(CLASSES)[MG.product_rule(votes).argmax(1)]
        return pd.DataFrame({"record": rec_mg[te_mg], "sample": D_MG["sample"].to_numpy()[te_mg], "pred": p})

    pub = list(MG.PUBLISHED_ENSEMBLE)
    p0 = mg_pred(pub, "global", "mondejar")
    score("Mondejar", "original", "paper: e,j=S; RR / whole-record mean; ensemble picked on DS2", p0, labels="label_mondejar")
    score("Mondejar", "original", "same predictions, scored with AAMI labels", p0, labels="label")
    score("Mondejar", "+AAMI labels", "trained and scored with e,j=N", mg_pred(pub, "global", "std"))
    score("Mondejar", "+causal RR", "RR / trailing 5-min mean", mg_pred(pub, "causal", "std"))

    # strict: ensemble members chosen on DS1 out-of-fold votes (product rule, macro-F1)
    y1 = Y_MG["std"][tr_mg]
    pos = {i: k for k, i in enumerate(tr_mg)}
    OOFV = {}
    for d in MG.DESCRIPTORS:
        V = np.zeros((len(tr_mg), 4))
        for k in range(N_FOLDS):
            r = SVMR[(d, "causal", "std", k)]
            V[[pos[i] for i in r["idx"]]] = r["votes"]
        OOFV[d] = V
    sub_rows = []
    for n in range(1, len(MG.DESCRIPTORS) + 1):
        for members in itertools.combinations(MG.DESCRIPTORS, n):
            p = np.array(CLASSES)[MG.product_rule([OOFV[d] for d in members]).argmax(1)]
            sub_rows.append({"members": "+".join(members), "n": n, "DS1_OOF_macroF1": oof_macro_f1(y1, p),
                             "DS1_OOF_S_F1": summary(y1, p)["f1_S"]})
    MG_SUB = pd.DataFrame(sub_rows).sort_values("DS1_OOF_macroF1", ascending=False)
    MG_SUB.to_csv(RUN_DIR / "24_mondejar_ensembles_DS1.csv", index=False)
    display(MG_SUB.head(8).round(3))
    best = MG_SUB.iloc[0]["members"].split("+")
    print("DS1 picks:", best, "| published:", pub)
    score("Mondejar", "strict", f"+ ensemble chosen on DS1 ({'+'.join(best)})", mg_pred(best, "causal", "std"))
""")

md("""
## 6. Saenz-Cogollo 2020 — random forest (our re-implementation of their public code)

Their normalisation is already causal (last 32 beats), and the tree count was chosen on DS1. The DS2-informed choice is **k = 6 features**, read from the DS2 accuracy curve (their Fig. on DS2). Strict: k ∈ 1–20 chosen by DS1 cross-validation (by record), 40 trees.

Note from their code (also in Mondéjar's): RR intervals are taken between consecutive *annotations*, so rhythm (`+`) and noise (`~`) marks also split intervals. We keep this, as it is part of the method; the cell below counts how many DS2 beats it touches.
""")
code(r"""
if "saenz" in METHODS:
    D_SZ = cached("saenz_features", lambda: pd.concat([SZ.extract_own(DS1, RAW_DIR), SZ.extract_own(DS2, RAW_DIR)], ignore_index=True))
    FEATS_SZ = [c for c in D_SZ.columns if c not in ("record", "sample", "symbol", "their_label")]
    rec_sz = D_SZ["record"].to_numpy(); y_sz = D_SZ["their_label"].to_numpy()
    tr_sz = smoke_subset(np.flatnonzero(np.isin(rec_sz, DS1)))
    te_sz = np.flatnonzero(np.isin(rec_sz, DS2))
    fold_sz = np.array([FOLD_OF.get(r, -1) for r in rec_sz])
    nsv = tr_sz[np.isin(y_sz[tr_sz], ["N", "S", "V"])]
    mi = mutual_info_classif(D_SZ[FEATS_SZ].to_numpy()[nsv], pd.Series(y_sz[nsv]).map({"N": 0, "S": 1, "V": 2}).to_numpy(), random_state=42)
    RANK_SZ = list(np.array(FEATS_SZ)[np.argsort(mi)[-1:0:-1]])     # their ordering (drops the lowest one, as their code)
    print("MI top 10 (DS1):", RANK_SZ[:10])
    XSZ = D_SZ[RANK_SZ].to_numpy()

    def rf_fit_predict(k, a, b):
        rf = RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=42, n_jobs=N_JOBS).fit(XSZ[a, :k], y_sz[a])
        return rf.predict(XSZ[b, :k])

    def sz_df(p):
        return pd.DataFrame({"record": rec_sz[te_sz], "sample": D_SZ["sample"].to_numpy()[te_sz], "pred": p})

    score("Saenz", "original", f"paper: k = {SAENZ_K_PAPER} (from DS2 curve), {SAENZ_TREES} trees, causal norm.",
          sz_df(rf_fit_predict(SAENZ_K_PAPER, tr_sz, te_sz)))
    print("their own scoring (5 classes, Q kept): accuracy",
          round(float((rf_fit_predict(SAENZ_K_PAPER, tr_sz, te_sz) == y_sz[te_sz]).mean()), 4), "| paper 0.9614")

    k_rows = []
    for k in SAENZ_K_GRID:
        oof = np.empty(len(tr_sz), object)
        for f in range(N_FOLDS):
            a, b = tr_sz[fold_sz[tr_sz] != f], fold_sz[tr_sz] == f
            oof[b] = rf_fit_predict(k, a, tr_sz[b])
        k_rows.append({"k": k, "DS1_OOF_macroF1": oof_macro_f1(y_sz[tr_sz], oof)})
    SZ_K = pd.DataFrame(k_rows)
    SZ_K.to_csv(RUN_DIR / "24_saenz_k_DS1.csv", index=False)
    k_best = int(SZ_K.loc[SZ_K["DS1_OOF_macroF1"].idxmax(), "k"])
    display(SZ_K.round(3).T)
    print("DS1 picks k =", k_best, "| paper k =", SAENZ_K_PAPER)
    score("Saenz", "strict", f"k = {k_best} chosen on DS1", sz_df(rf_fit_predict(k_best, tr_sz, te_sz)))

    # how many DS2 beats have a non-beat annotation inside their pre-RR interval?
    nb = 0
    for r in DS2:
        ann = wfdb.rdann(str(RAW_DIR / r), "atr")
        sym = np.array(ann.symbol)
        isb = np.isin(sym, list(AAMI_STANDARD) + ["/", "f", "Q"])
        prev_nonbeat = np.r_[False, ~isb[:-1]]
        nb += int((isb & prev_nonbeat & np.isin(sym, list(AAMI_STANDARD))).sum())
    print(f"DS2 beats whose pre-RR is split by a non-beat annotation: {nb} of {len(REF2)}")
""")

md("""
### 6b. Optional: the authors' own feature code (cross-check)

Set `RUN_AUTHORS_SAENZ = True` in Settings. This clones their repository (GPL-3.0, pinned commit) and runs *their* extractors on the same records, then compares with our re-implementation. Not run by default (about 15 min).
""")
code(r"""
if "saenz" in METHODS and RUN_AUTHORS_SAENZ:
    SZ.get_authors_code(CACHE_DIR / "saenz_authors_code")
    D_AU = cached("saenz_features_authors", lambda: pd.concat([SZ.extract_authors(DS1, RAW_DIR), SZ.extract_authors(DS2, RAW_DIR)], ignore_index=True))
    m = D_SZ.merge(D_AU, on=["record", "sample"], suffixes=("", "_au"))
    print(f"matched beats: {len(m)} of {len(D_SZ)} (ours) / {len(D_AU)} (theirs)")
    diff = pd.Series({c: float(np.nanmax(np.abs(m[c].astype(float) - m[c + "_au"].astype(float)))) for c in RANK_SZ[:10]})
    print("max |ours - theirs| on our top-10 features:"); display(diff.round(6))
    Xa = D_AU[RANK_SZ].to_numpy(); ya = D_AU["their_label"].to_numpy(); ra = D_AU["record"].to_numpy()
    a, b = np.flatnonzero(np.isin(ra, DS1)), np.flatnonzero(np.isin(ra, DS2))
    rf = RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=42, n_jobs=N_JOBS).fit(Xa[a, :SAENZ_K_PAPER], ya[a])
    score("Saenz", "original (their code)", "authors' feature code, k = 6",
          pd.DataFrame({"record": ra[b], "sample": D_AU["sample"].to_numpy()[b], "pred": rf.predict(Xa[b, :SAENZ_K_PAPER])}))
""")

md("""
## 7. Zhang 2021 — adversarial CNN + RR (our re-implementation)

Input = beat from previous R + 50 samples to R + 100 samples (resampled to 128) + 2 RR channels; small residual CNN; a subject-ID adversary through gradient reversal (λ = 0.005). Paper gaps filled with the simplest choice (see `src/repro/zhang.py`). Early stopping on validation loss (lr → 1e-4 after 10 epochs without a new best, stop after 20).

Steps (cumulative): **original** (RR ÷ whole-record mean; validation = random 20% of DS1 beats) → **+ patient validation** (validation = the DS1 records of fold 0, about 25% of patients) → **strict** = + causal RR (÷ trailing 5-min mean). Seed ensemble = mean of the seeds' softmax outputs.
""")
code(r"""
if "zhang" in METHODS:
    zf, zx = CACHE_DIR / "zhang_features.parquet", CACHE_DIR / "zhang_segments.npy"
    if zf.exists() and zx.exists():
        D_ZH, SEG_ZH = pd.read_parquet(zf), np.load(zx)
    else:
        parts = [ZH.build_record(r, RAW_DIR) for r in cfg.RECORDS]
        D_ZH, SEG_ZH = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
        D_ZH.to_parquet(zf); np.save(zx, SEG_ZH)
    rec_zh = D_ZH["record"].to_numpy()
    y_zh = np.array([CLASSES.index(AAMI_STANDARD[s]) for s in D_ZH["symbol"]])
    tr_all = smoke_subset(np.flatnonzero(np.isin(rec_zh, DS1)))
    te_zh = np.flatnonzero(np.isin(rec_zh, DS2))
    subj = np.zeros(len(y_zh), np.int64)
    subj[np.isin(rec_zh, DS1)] = [DS1.index(r) for r in rec_zh[np.isin(rec_zh, DS1)]]
    VAL_RECORDS = sorted(r for r, f in FOLD_OF.items() if f == 0)

    ZH_STEPS = {"original": ("global", "beats"), "+patient validation": ("global", "patients"), "strict": ("causal", "patients")}
    ZH_DESC = {"original": "paper: RR / whole-record mean; validation = random 20% of DS1 beats",
               "+patient validation": f"validation = DS1 records {' '.join(VAL_RECORDS)}",
               "strict": "+ RR / trailing 5-min mean"}

    def zhang_run(step, seed):
        rr, val = ZH_STEPS[step]
        tag = json.dumps([step, rr, val, seed, ZHANG_MAX_EPOCHS, MODE, "v1"])
        f = CACHE_DIR / f"zhang_{hashlib.sha1(tag.encode()).hexdigest()[:12]}.npz"
        if f.exists():
            return dict(np.load(f))
        X = ZH.make_input(SEG_ZH, ZH.rr_inputs(D_ZH, rr))
        if val == "beats":
            perm = np.random.default_rng(seed).permutation(tr_all)
            va, tr = np.sort(perm[:len(perm) // 5]), np.sort(perm[len(perm) // 5:])
        else:
            isva = np.isin(rec_zh[tr_all], VAL_RECORDS)
            tr, va = tr_all[~isva], tr_all[isva]
        t = time.time()
        model, hist = ZH.train(X, y_zh, subj, tr, va, seed, DEVICE, max_epochs=ZHANG_MAX_EPOCHS)
        out = {"P": ZH.softmax(ZH.predict_logits(model, X, te_zh, DEVICE)), "hist": hist, "secs": time.time() - t}
        np.savez(f, **out)
        print(f"  {step:20s} seed {seed}: {len(hist)} epochs, best val loss {hist.min():.4f} ({out['secs'] / 60:.1f} min)")
        return out

    ZHR = {(st, s): zhang_run(st, s) for st in ZH_STEPS for s in ZHANG_SEEDS}
    seed_rows = []
    for st in ZH_STEPS:
        P = np.mean([ZHR[(st, s)]["P"] for s in ZHANG_SEEDS], 0)
        score("Zhang", st, ZH_DESC[st] + f" ({len(ZHANG_SEEDS)}-seed ensemble)",
              pd.DataFrame({"record": rec_zh[te_zh], "sample": D_ZH["sample"].to_numpy()[te_zh], "pred": np.array(CLASSES)[P.argmax(1)]}))
        for s in ZHANG_SEEDS:
            p = np.array(CLASSES)[ZHR[(st, s)]["P"].argmax(1)]
            yt = np.array(CLASSES)[y_zh[te_zh]]
            seed_rows.append({"step": st, "seed": s, "S_F1": summary(yt, p)["f1_S"],
                              "S_F1_no232": summary(yt[rec_zh[te_zh] != "232"], p[rec_zh[te_zh] != "232"])["f1_S"],
                              "epochs": len(ZHR[(st, s)]["hist"])})
    ZH_SEEDS = pd.DataFrame(seed_rows)
    ZH_SEEDS.to_csv(RUN_DIR / "24_zhang_seeds.csv", index=False)
    if len(ZHANG_SEEDS) > 1:
        display(ZH_SEEDS.groupby("step")[["S_F1", "S_F1_no232"]].agg(["mean", "std"]).round(3))
""")

md("""
## 8. All steps, with 95% CIs

`labels = label_mondejar` marks the one row scored with Mondéjar's own labels (to compare with their paper). Every other row uses AAMI labels. The per-beat DS2 predictions are also saved (`24_predictions_DS2.parquet`) for notebook 25.
""")
code(r"""
ALL = pd.DataFrame(STEPS)
ci_rows = []
for (meth, st, lab), (y, p, rec) in PREDS.items():
    c = ci_record_bootstrap(y, p, rec)
    ci_rows.append({"method": meth, "step": st, "labels": lab,
                    **{f"{k}_ci": f"[{lo:.2f}, {hi:.2f}]" for k, (pt, lo, hi) in c.items()}})
ALL = ALL.merge(pd.DataFrame(ci_rows), on=["method", "step", "labels"])
ALL.to_csv(RUN_DIR / "24_all_steps.csv", index=False)
show = ["method", "step", "labels", "S_Se", "S_+P", "S_F1", "S_F1_ci", "no232_S_F1", "V_Se", "V_+P", "V_F1", "F_F1", "macro_F1", "macro_F1_ci", "coverage"]
display(ALL[show].round(3))

# every DS2 prediction, one row per (method, step, beat): input of notebook 25 (per-record results, paired tests)
PRED_DS2 = pd.concat(PRED_ROWS, ignore_index=True)
PRED_DS2.to_parquet(RUN_DIR / "24_predictions_DS2.parquet", index=False)
print(f"saved {len(PRED_DS2):,} DS2 predictions ->", RUN_DIR / "24_predictions_DS2.parquet")
""")

md("""
## 9. Reported vs reproduced (original) vs strict, next to our own models

* **Reported**: the paper's table (`docs/lit_comparison_ds2.csv`).
* **Reproduced, original protocol**: should be close to reported. If not, the re-implementation differs (said in the method's section).
* **Strict**: the same method under our protocol. This is the like-for-like comparison with our models.
* Our rows: notebook 23 `cnn_rr_causal` (strict, argmax, seed ensemble) and notebook 15 XGBoost. They are read from their results folders if present, otherwise from `docs/EXPERIMENT_LOG.md`.
""")
code(r"""
lit = pd.read_csv(REPO_ROOT / "docs/lit_comparison_ds2.csv").set_index("id")
LIT_ID = {"deChazal": "dechazal2004", "Mondejar": "mondejar2019", "Saenz": "saenz2020", "Zhang": "zhang2021"}
NAME = {"deChazal": "de Chazal 2004 (LDA)", "Mondejar": "Mondéjar-Guerra 2019 (SVM ensemble)",
        "Saenz": "Saenz-Cogollo 2020 (random forest)", "Zhang": "Zhang 2021 (adversarial CNN)"}

def pick(meth, step, labels="label"):
    r = ALL[(ALL["method"] == meth) & (ALL["step"] == step) & (ALL["labels"] == labels)]
    return r.iloc[0] if len(r) else None

comp = []
for meth in ALL["method"].unique():
    L = lit.loc[LIT_ID[meth]]
    o = pick(meth, "original", "label_mondejar" if meth == "Mondejar" else "label")
    s = pick(meth, "strict")
    comp.append({"method": NAME[meth],
                 "reported S Se/+P": f"{L['S_Se']:.1f}/{L['S_+P']:.1f}", "reported S-F1": L["S_F1"] / 100,
                 "original S Se/+P": f"{o['S_Se']:.1f}/{o['S_+P']:.1f}", "original S-F1": o["S_F1"],
                 "original S-F1 no 232": o["no232_S_F1"],
                 "strict S Se/+P": f"{s['S_Se']:.1f}/{s['S_+P']:.1f}", "strict S-F1": s["S_F1"], "strict S-F1 95% CI": s["S_F1_ci"],
                 "strict S-F1 no 232": s["no232_S_F1"],
                 "reported V-F1": L["V_F1"] / 100, "strict V-F1": s["V_F1"], "strict macro-F1": s["macro_F1"]})

# our own strict models
def latest(pattern):
    hits = sorted([p for base in {RESULTS_BASE, cfg.RESULTS_DIR} for p in base.glob(pattern) if "_quick" not in str(p) and "_smoke" not in str(p)])
    return hits[-1] if hits else None
f23 = latest("*_dl_ds1_ds2_23/23_ds2_metrics.csv")
if f23 is not None:
    d = pd.read_csv(f23)
    q = d[(d["run"] == "cnn_rr_causal") & (d["rule"] == "argmax")].set_index("variant")
    ours23 = {"S_Se": q.loc["seed ensemble", "S_Se"], "S_+P": q.loc["seed ensemble", "S_+P"], "S_F1": q.loc["seed ensemble", "S_F1"],
              "no232": q.loc["without 232", "S_F1"], "V_F1": q.loc["seed ensemble", "V_F1"], "macro": q.loc["seed ensemble", "macro_F1"], "src": str(f23)}
else:      # EXPERIMENT_LOG 2026-12-15 full run: S-F1 only
    ours23 = {"S_Se": np.nan, "S_+P": np.nan, "S_F1": 0.51, "no232": np.nan, "V_F1": np.nan, "macro": np.nan, "src": "EXPERIMENT_LOG (2026-12-15 full)"}
print("notebook 23 numbers from:", ours23["src"])
comp.append({"method": "Ours, nb23 CNN + causal RR", "strict S Se/+P": f"{ours23['S_Se']:.1f}/{ours23['S_+P']:.1f}",
             "strict S-F1": ours23["S_F1"], "strict S-F1 no 232": ours23["no232"], "strict V-F1": ours23["V_F1"], "strict macro-F1": ours23["macro"]})
comp.append({"method": "Ours, nb15 XGBoost (38 features)", "strict S Se/+P": "19.7/21.1", "strict S-F1": 0.204,
             "strict S-F1 no 232": 0.29, "strict V-F1": 0.926, "strict macro-F1": 0.519})
COMP = pd.DataFrame(comp)
COMP.to_csv(RUN_DIR / "24_comparison.csv", index=False)
display(COMP.round(3))
""")

md("### Figure: S-F1 reported → reproduced → strict, and without record 232")
code(r"""
pub = COMP[COMP["reported S-F1"].notna()].reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 0.6 * len(COMP) + 1.6), sharey=True)
yk = np.arange(len(COMP))[::-1]
for ax, cols, title in [(axes[0], [("reported S-F1", "C7", "reported"), ("original S-F1", "C0", "reproduced, original protocol"),
                                   ("strict S-F1", "C3", "strict protocol")], "Full DS2 (as published)"),
                        (axes[1], [("original S-F1 no 232", "C0", "reproduced, original protocol"),
                                   ("strict S-F1 no 232", "C3", "strict protocol")], "DS2 without record 232")]:
    for col, color, lab in cols:
        ax.scatter(COMP[col], yk, color=color, s=50, label=lab, zorder=3)
    for i, r in COMP.iterrows():
        vals = [r[c] for c, _, _ in cols if pd.notna(r[c])]
        if len(vals) > 1:
            ax.plot([min(vals), max(vals)], [yk[i]] * 2, color="0.75", zorder=1)
    ax.set_xlim(0, 1); ax.grid(axis="x", alpha=0.3); ax.set_title(title); ax.set_xlabel("S-F1")
axes[0].set_yticks(yk, COMP["method"])
axes[0].legend(loc="lower right", fontsize=8)
plt.tight_layout(); fig.savefig(RUN_DIR / "24_s_f1_reported_original_strict.png", dpi=200); plt.show()
""")

md("## 10. Save run summary")
code(r"""
summary_json = {
    "notebook": "24_reproduce_published_strict", "mode": MODE, "date": date.today().isoformat(), "device": str(DEVICE),
    "methods": METHODS, "zhang_seeds": ZHANG_SEEDS, "zhang_max_epochs": ZHANG_MAX_EPOCHS, "svm_C": SVM_C,
    "fold_seed": FOLD_SEED, "n_folds": N_FOLDS, "ds1_folds": {k: sorted(r for r, f in FOLD_OF.items() if f == k) for k in range(N_FOLDS)},
    "steps": ALL[["method", "step", "labels", "protocol", "S_Se", "S_+P", "S_F1", "S_F1_ci", "no232_S_F1", "V_F1", "macro_F1"]].to_dict("records"),
}
json.dump(summary_json, open(RUN_DIR / "24_run_summary.json", "w"), indent=2, default=float)
print("saved to", RUN_DIR)
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "24_reproduce_published_strict.ipynb"
nbf.write(nb, out)
print("wrote", out)
