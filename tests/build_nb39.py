"""Builds notebooks/39_alforja_reproduction.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 39 — Alforja and Aban 2026 as a sixth method: exact reproduction, DS2, SVDB, INCART

**Plan:** `docs/PLAN_39_alforja_reproduction.md`. It was committed after the go/no-go and before any comparison, SVDB or INCART score of this method.
**This method was added after the results of the other five methods were known.** The result is reported whichever way it falls.

The method is strict by construction (all choices on DS1, causal RR, standard labels), so there is one arm and no protocol effect.

| Section | Question | Status |
|---|---|---|
| 1 | Does our port give the paper's DS2 numbers (XGBoost, stage S4)? | go/no-go |
| 2 | Per-beat predictions, same format as notebook 36 | planned |
| 3 | Pooled S-F1 over 20 seeds on DS2, SVDB and INCART | planned, secondary |
| 4 | **The 6 pairs of the 4 exact reproductions on DS2 and SVDB (Holm over 6)** | **planned, primary** |
| 5 | Without the CNN (10 pairs) and all 6 methods (15 pairs) | planned, secondary |
| 6 | INCART | planned, secondary |
| 7 | Alpha = 1.0 (what their selection picks in our XGBoost version) | planned, sensitivity |
| 8 | Rank intervals, Wilcoxon, CIs, mixed models, figure data | exploratory |

**How to run.** Training: `python -m src.alforja_runs RUNS_DIR` (about 40 minutes on a 4-core CPU), or set `RUN_TRAINING = True` below.
After that, *Run all* takes a few minutes.
""")
md("## 0. Setup")
code("""
import os, sys, subprocess, json, warnings
from pathlib import Path
from itertools import combinations

if "google.colab" in sys.modules:
    repo = Path("/content/mit-bih-ecg-class-imbalance")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/hmdsahed/mit-bih-ecg-class-imbalance.git", str(repo)], check=True)
    os.chdir(repo / "notebooks")
start = Path(os.environ.get("ECG_REPO", Path.cwd()))
REPO_ROOT = next(p for p in [start, *start.parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost
from scipy import stats
from joblib import Parallel, delayed
from IPython.display import display
from src import config as cfg, svdb, incart, glmm
from src import paired_tests as T
from src.crossed_tests import crossed_t, pooled_f1
from src.paired_tests import DS2, holm
from src.repro import alforja as A
from src import alforja_runs as AR

# ===================== USER SETTINGS =====================
RUN_TRAINING = False                        # True: train every missing model here (about 40 minutes on 4 CPU cores)
RUNS = Path(os.environ.get("ALFORJA39_DIR", cfg.DATA_DIR / "alforja39"))
# =========================================================

pd.set_option("display.width", 220, "display.max_columns", 40)
RES = REPO_ROOT / "results"
OUT = Path(os.environ.get("NB39_OUT", RES / "2026-12-27_alforja_39")); OUT.mkdir(parents=True, exist_ok=True)
R27, R29, R31, R33, R34, R35, R36 = (RES / d for d in ("2026-12-18_incart_strict_27", "2026-12-25_referee_29", "2026-12-25_svdb_strict_31",
                                                        "2026-12-25_seed_stability_33", "2026-12-26_round2_34", "2026-12-26_third_report_35", "2026-12-26_wang_36"))
CL = list("NSVF"); CODE = {c: i for i, c in enumerate(CL)}
# Their notebook 04 output (XGBoost, ECG+21), DS2, per class: precision, recall
PUBLISHED = {"N": (95.9083, 97.9114), "S": (28.3133, 15.3511), "V": (94.7917, 96.0870), "F": (24.5211, 16.4948)}
PUB_S_F1 = 0.199082
ALFORJA_COMMIT = "0ef10016bac107a5300d925bb2fcb4dd26d3b91a"
SEEDS = AR.SEEDS
if RUN_TRAINING:
    subprocess.run([sys.executable, "-m", "src.alforja_runs", str(RUNS)], cwd=REPO_ROOT, check=True)
print("runs:", RUNS, "| results:", OUT, "| xgboost", xgboost.__version__)
""")

md("""
## 1. Go/no-go: their published configuration (alpha 0.85, seed 42) through our port

Beat counts must match their notebook 02 exactly. Then S Se and S +P on DS2 are compared with the paper.
""")
code("""
D, X = AR.data(RUNS, "mit")
rec, y = D["record"].astype(str).to_numpy(), D["y"].to_numpy()
tr, te = np.isin(rec, [str(r) for r in cfg.DS1]), np.isin(rec, DS2)
cnt = lambda m: dict(zip(CL, np.bincount(y[m], minlength=4).tolist()))
print("DS1", cnt(tr), "| DS2", cnt(te))
assert cnt(tr) == {"N": 45846, "S": 944, "V": 3788, "F": 414} and cnt(te) == {"N": 44241, "S": 1837, "V": 3220, "F": 388}
print("PASS: beat counts equal their notebook 02 (DS1 50,992, DS2 49,686).")
PR = {k: dict(np.load(RUNS / f"probs_{k}.npz")) for k in ("ds2", "svdb", "incart")}

def per_class(pred, yy):
    C = pd.crosstab(pd.Categorical(yy, range(4)), pd.Categorical(pred, range(4)), dropna=False).to_numpy()
    return C, {c: (100 * C[k, k] / max(C[:, k].sum(), 1), 100 * C[k, k] / C[k].sum()) for k, c in enumerate(CL)}

C42, m42 = per_class(PR["ds2"]["a085_s42"].argmax(1), y[te])
GO = pd.DataFrame([{"class": c, "+P paper": PUBLISHED[c][0], "+P ours": m42[c][0], "Se paper": PUBLISHED[c][1], "Se ours": m42[c][1]} for c in CL])
display(GO.round(2)); print("confusion matrix, rows = true N S V F:"); print(C42)
f1 = lambda p, s: 2 * p * s / (p + s) / 100
print(f"S-F1: paper {PUB_S_F1:.3f}, ours {f1(*m42['S']):.3f}")
assert abs(m42["S"][1] - PUBLISHED["S"][1]) < 0.5 and abs(m42["S"][0] - PUBLISHED["S"][0]) < 0.5
print("PASS on S: Se equal (282 of 1,837 detected), +P within 0.4 points. F does not match (see the note below).")
GO.to_csv(OUT / "39_go_no_go_DS2.csv", index=False)
ALPHA = pd.read_csv(RUNS / "alpha_choice_DS1.csv"); display(ALPHA.round(4))
ALPHA.to_csv(OUT / "39_alpha_choice_DS1.csv", index=False)
""")
md("""
**Note on F and on alpha** (checked before the plan, see the plan).

* **F depends on the XGBoost version.** At seed 42, F Se is 8.3 with XGBoost 3.4.1, 11.3 with 1.7.6 and 15.5 with 2.1.4, against 16.5 in the paper.
  S stays at 15.4 to 15.8 in all three versions. Their README says software versions were not archived.
* **Alpha.** Their selection (same folds and grid) picks alpha = 1.0 here (macro-F1 0.4571 against 0.4547 for 0.85, a near tie).
  The paper used 0.85, and that is the main arm. Alpha = 1.0 is section 7.
""")

md("""
## 2. Per-beat predictions

Same layout as notebook 36: `alforja_sNN_pred` (0..3 = N, S, V, F) and the S, V, F probabilities for seeds 1 to 20 (alpha 0.85).
`pred_Alforja` / `pS_Alforja` come from the mean probability over the 20 seeds. `alforja_a100_sNN_pred` is the alpha = 1.0 sensitivity arm (DS2 and SVDB only).
Their code drops a beat only when its 255-sample window leaves the record.
""")
code("""
def frame(Dx, P, db):
    out = Dx[["record", "sample", "y"]].copy().astype({"record": str}).reset_index(drop=True)
    cols = {}
    for s in SEEDS:
        p = P[f"a085_s{s:02d}"]
        cols[f"alforja_s{s:02d}_pred"] = p.argmax(1).astype(np.int8)
        for k, c in enumerate("SVF", 1):
            cols[f"alforja_s{s:02d}_{c}"] = p[:, k].round(4).astype(np.float32)
    E = np.mean([P[f"a085_s{s:02d}"] for s in SEEDS], 0)
    cols["pred_Alforja"], cols["pS_Alforja"] = E.argmax(1).astype(np.int8), E[:, 1].round(5)
    for s in SEEDS:
        if f"a100_s{s:02d}" in P:
            cols[f"alforja_a100_s{s:02d}_pred"] = P[f"a100_s{s:02d}"].argmax(1).astype(np.int8)
    out = pd.concat([out, pd.DataFrame(cols)], axis=1)
    if db == "INCART":
        out["patient"] = out["record"].map(incart.PATIENT_OF)
    return out

PRED = {"DS2": frame(D[te], PR["ds2"], "DS2")}
for db in ("SVDB", "INCART"):
    PRED[db] = frame(AR.data(RUNS, db.lower())[0], PR[db.lower()], db)
for db, d in PRED.items():
    d.to_parquet(OUT / f"39_{'probs' if db == 'DS2' else 'seeds'}_{db}_alforja.parquet", index=False)
print({db: len(d) for db, d in PRED.items()}, "beats with an Alforja prediction")
""")

md("""
## 3. Pooled S-F1 over the 20 seeds (planned, secondary)

`collapsed` = pooled DS2 S-F1 below half the median over seeds (notebook 33's rule).
""")
code("""
def seed_scores(d, prefix, keep=None):
    m = np.ones(len(d), bool) if keep is None else keep
    yy, rows = d["y"].to_numpy()[m], []
    for s in SEEDS:
        c = f"{prefix}_s{s:02d}_pred"
        if c not in d:
            continue
        p = d[c].to_numpy()[m]
        tp, ps, n = ((yy == 1) & (p == 1)).sum(), (p == 1).sum(), (yy == 1).sum()
        rows.append({"seed": s, "S_Se": 100 * tp / n, "S_+P": 100 * tp / max(ps, 1), "S_F1": 2 * tp / (n + ps)})
    return pd.DataFrame(rows)

subsets = [("DS2", PRED["DS2"], None), ("DS2 without 232", PRED["DS2"], PRED["DS2"]["record"] != "232"), ("SVDB", PRED["SVDB"], None),
           ("INCART", PRED["INCART"], None), ("INCART without P15", PRED["INCART"], PRED["INCART"]["patient"] != "P15")]
SEEDTAB = pd.concat([seed_scores(d, a, k).assign(arm=lab_a, subset=lab) for lab, d, k in subsets
                     for a, lab_a in (("alforja", "alpha 0.85"), ("alforja_a100", "alpha 1.0"))], ignore_index=True)
med = SEEDTAB.query("subset == 'DS2'").groupby("arm")["S_F1"].median()
SEEDTAB["collapsed"] = SEEDTAB.apply(lambda r: r["subset"] == "DS2" and r["S_F1"] < med[r["arm"]] / 2, axis=1)
SEEDTAB.to_csv(OUT / "39_seeds.csv", index=False)
SPREAD = SEEDTAB.groupby(["arm", "subset"], sort=False)[["S_Se", "S_+P", "S_F1"]].agg(["mean", "min", "max"])
SPREAD[("S_F1", "collapsed")] = SEEDTAB.groupby(["arm", "subset"], sort=False)["collapsed"].sum()
display(SPREAD.round(3))
o = SEEDTAB.query("arm == 'alpha 0.85' and subset == 'DS2'")["S_F1"]
print(f"Published S-F1 {PUB_S_F1:.3f}: {(o >= PUB_S_F1).sum()} of 20 seeds at or above it; median {o.median():.3f}, range {o.min():.3f} to {o.max():.3f}")
""")

md("""
## 4. The 6 pairs of the 4 exact reproductions (planned, primary)

Mean per-record S-F1 over the records with S beats, argmax rule, crossed t-test over records and seeds.
Mondéjar-Guerra and Saenz-Cogollo: the fixed models of notebook 31. Wang: 20 strict seeds (notebook 36). Alforja: 20 seeds.
Zhang-style (20 seeds) and our CNN (10 seeds) come from notebooks 33 and 34 and are used in section 5.
A pair uses only beats that every method scored: notebook 36's beats that also have an Alforja prediction.
""")
code("""
def rec_counts(d, pred_cols, records):
    ri = d["record"].astype(str).map({r: i for i, r in enumerate(records)}).to_numpy()
    yS = d["y"].to_numpy() == 1
    return np.stack([np.stack([np.bincount(ri[m], minlength=len(records)) for m in (yS & (d[c].to_numpy() == 1), ~yS & (d[c].to_numpy() == 1), yS & (d[c].to_numpy() != 1))], 1)
                     for c in pred_cols], 1)                     # (records, seeds, TP FP FN) for S

P31 = pd.read_parquet(R31 / "31_predictions.parquet")
P31 = P31[P31[[f"pred_{m}" for m in ("CNN", "Mondejar", "Saenz", "Zhang")]].notna().all(axis=1)].astype({"record": str, "db": str, "label": str})
SEEDED = {"DS2": {"zhang_strict": R33 / "33_probs_DS2_zhang.parquet", "cnn": R33 / "33_probs_DS2_cnn.parquet"},
          "SVDB": {"zhang_strict": R34 / "34_seeds_SVDB.parquet", "cnn": R34 / "34_seeds_SVDB.parquet"}}
W36 = {"DS2": R36 / "36_probs_DS2_wang.parquet", "SVDB": R36 / "36_seeds_SVDB_wang.parquet"}
RECS = {"DS2": DS2, "SVDB": svdb.RECORDS}
M4 = ["Mondéjar", "Saenz", "Wang", "Alforja"]
M5 = M4 + ["Zhang-style"]
M6 = M5 + ["CNN"]
ws = [f"wang_strict_s{s:02d}_pred" for s in range(1, 21)]
al = [f"alforja_s{s:02d}_pred" for s in SEEDS]
a100 = [f"alforja_a100_s{s:02d}_pred" for s in SEEDS]

M, COVER = {}, []
for db in RECS:
    base = P31[P31["db"] == db][["record", "sample", "label", "pred_Mondejar", "pred_Saenz", "pred_Zhang", "pred_CNN"]]
    w = pd.read_parquet(W36[db], columns=["record", "sample", "y", "pred_Wang"] + ws).astype({"record": str})
    m = base.merge(w, on=["record", "sample"], how="inner", validate="one_to_one")
    n36, n36S = len(m), int((m["label"] == "S").sum())
    m = m.merge(PRED[db][["record", "sample", "pred_Alforja"] + al + a100], on=["record", "sample"], how="inner", validate="one_to_one")
    for arm, f in SEEDED[db].items():
        src = pd.read_parquet(f).astype({"record": str})
        c = [x for x in src.columns if x.startswith(arm + "_s") and x.endswith("_pred")]
        m = m.merge(src[["record", "sample"] + c], on=["record", "sample"], how="left", validate="one_to_one")
        assert m[c].notna().all().all(), (db, arm)
    sv = pd.read_parquet(R35 / f"35_saenz_seeds_{db}.parquet").astype({"record": str})
    m = m.merge(sv[["record", "sample"] + [f"k3_s{s:02d}" for s in range(1, 21)]], on=["record", "sample"], how="left", validate="one_to_one")
    assert m[[f"k3_s{s:02d}" for s in range(1, 21)]].notna().all().all()
    assert (m["label"].map(CODE) == m["y"]).all(), "labels differ"
    for c in ("pred_Mondejar", "pred_Saenz", "pred_Zhang", "pred_CNN"):
        m[c] = m[c].astype(str).map(CODE).fillna(9).astype(int)     # a class outside N, S, V, F counts as an error
    COVER.append({"database": db, "beats of notebook 36": n36, "with an Alforja prediction": len(m), "S beats lost": n36S - int((m["label"] == "S").sum())})
    M[db] = m
COVER = pd.DataFrame(COVER); display(COVER)

CNT = {}
for db, m in M.items():
    r = RECS[db]
    CNT[db] = {"Mondéjar": rec_counts(m, ["pred_Mondejar"], r), "Saenz": rec_counts(m, ["pred_Saenz"], r), "Wang": rec_counts(m, ws, r),
               "Alforja": rec_counts(m, al, r), "Zhang-style": rec_counts(m, sorted(x for x in m.columns if x.startswith("zhang_strict_s")), r),
               "CNN": rec_counts(m, sorted(x for x in m.columns if x.startswith("cnn_s")), r), "Alforja alpha 1.0": rec_counts(m, a100, r),
               "Saenz 20 seeds": rec_counts(m, [f"k3_s{s:02d}" for s in range(1, 21)], r),
               "paper Saenz": rec_counts(m, ["pred_Saenz"], r), "paper Zhang": rec_counts(m, ["pred_Zhang"], r), "paper CNN": rec_counts(m, ["pred_CNN"], r),
               "Wang ensemble": rec_counts(m, ["pred_Wang"], r), "Alforja ensemble": rec_counts(m, ["pred_Alforja"], r)}
HAS = {db: CNT[db]["Mondéjar"][:, 0, [0, 2]].sum(1) > 0 for db in RECS}
F = lambda db, k: pooled_f1(CNT[db][k])[HAS[db]]
print({db: int(h.sum()) for db, h in HAS.items()}, "records with S beats")

def pairs(names, fam_label, db_list=RECS, src=None):
    rows = []
    for db in db_list:
        for a, b in combinations(names, 2):
            ka, kb = (src or {}).get(a, a), (src or {}).get(b, b)
            rows.append({"database": db, "family": fam_label, "A": a, "B": b, "new": "Alforja" in (a, b), "mean A": F(db, ka).mean(), "mean B": F(db, kb).mean(), **crossed_t(F(db, ka), F(db, kb))})
    t = pd.DataFrame(rows)
    t[f"p_holm"] = t.groupby("database")["p"].transform(lambda p: holm(p.to_numpy()))
    t["significant"] = t["p_holm"] < 0.05
    return t

SIX = pairs(M4, "6 pairs, exact reproductions")
T36 = pd.read_csv(R36 / "36_ten_pairs.csv")[["database", "A", "B", "p"]].rename(columns={"p": "p (notebook 36)"})
T36 = pd.concat([T36, T36.rename(columns={"A": "B", "B": "A"})])
SIX = SIX.merge(T36, on=["database", "A", "B"], how="left")
SIX.to_csv(OUT / "39_six_pairs_exact.csv", index=False)
display(SIX.drop(columns=["family"]).round(3))
for db in RECS:
    t = SIX[SIX["database"] == db]
    print(f"{db}: {int(t['significant'].sum())} of 6 pairs of exact reproductions separated (new pairs: {int(t[t['new']]['significant'].sum())} of 3)")
""")

md("""
## 5. Without the CNN (10 pairs) and with all six methods (15 pairs) (planned, secondary)

The CNN moves to the supplement, so the 10-pair family is the one for the main text. Holm within each family and database.
""")
code("""
TEN = pairs(M5, "10 pairs, without the CNN"); FIFTEEN = pairs(M6, "15 pairs, all six")
FAM = pd.concat([SIX.drop(columns=["p (notebook 36)"]), TEN, FIFTEEN], ignore_index=True)
FAM.to_csv(OUT / "39_pairs_families.csv", index=False)
display(TEN.round(3))
print(FAM.groupby(["family", "database"], sort=False)["significant"].agg(["sum", "size"]).rename(columns={"sum": "separated", "size": "pairs"}))
""")

md("""
## 6. INCART (planned, secondary)

32 patients, per-patient S-F1 over the patients with S beats. Notebook 27's models have one column each. Wang has 20 seeds (notebook 36).
Holm over the 5 Alforja pairs, and over the 4 without the CNN. A pair uses beats that every model scored.
""")
code("""
P27 = pd.read_parquet(R27 / "27_predictions_INCART.parquet").astype({"record": str, "label": str, "pred": str})
NAME27 = {"Mondejar": "Mondéjar", "Saenz": "Saenz", "Zhang": "Zhang-style", "Ours": "CNN"}
wide = P27.pivot_table(index=["record", "patient", "sample", "label"], columns="method", values="pred", aggfunc="first").dropna().reset_index()
wi = pd.read_parquet(R36 / "36_seeds_INCART_wang.parquet", columns=["record", "sample", "pred_Wang"] + ws).astype({"record": str})
mi = wide.merge(wi, on=["record", "sample"], how="inner", validate="one_to_one").merge(
    PRED["INCART"][["record", "sample", "y", "pred_Alforja"] + al], on=["record", "sample"], how="inner", validate="one_to_one")
assert (mi["label"].map(CODE) == mi["y"]).all()
print(f"INCART beats scored by all six: {len(mi)} (S {int((mi['label'] == 'S').sum())})")
for k in NAME27:
    mi[k] = mi[k].map(CODE).fillna(9).astype(int)
PATS = sorted(mi["patient"].unique())
mp = mi.assign(record=mi["patient"])
CI = {"Alforja": rec_counts(mp, al, PATS), "Wang": rec_counts(mp, ws, PATS), **{v: rec_counts(mp, [k], PATS) for k, v in NAME27.items()},
      "Alforja ensemble": rec_counts(mp, ["pred_Alforja"], PATS), "Wang ensemble": rec_counts(mp, ["pred_Wang"], PATS)}
hasI = CI["Alforja"][:, 0, [0, 2]].sum(1) > 0
FI = {k: pooled_f1(c)[hasI] for k, c in CI.items()}
INC = pd.DataFrame([{"A": "Alforja", "B": b, "patients": int(hasI.sum()), "mean A": FI["Alforja"].mean(), "mean B": FI[b].mean(), **crossed_t(FI["Alforja"], FI[b])}
                    for b in ["Mondéjar", "Saenz", "Wang", "Zhang-style", "CNN"]])
INC["p_holm_5"] = holm(INC["p"].to_numpy())
INC.loc[INC["B"] != "CNN", "p_holm_4 (without CNN)"] = holm(INC.loc[INC["B"] != "CNN", "p"].to_numpy())
INC.to_csv(OUT / "39_incart_pairs.csv", index=False); display(INC.round(3))
pf = lambda c, m=slice(None): pooled_f1(c[m].sum(0))
keep15 = np.array(PATS) != "P15"
INC_POOL = pd.DataFrame([{"model": k, "pooled S-F1 (mean over seeds)": pf(CI[k]).mean(), "min": pf(CI[k]).min(), "max": pf(CI[k]).max(), "without P15": pf(CI[k], keep15).mean()}
                         for k in ["Alforja", "Wang", "Mondéjar", "Saenz", "Zhang-style", "CNN"]])
INC_POOL.to_csv(OUT / "39_incart_pooled.csv", index=False); display(INC_POOL.round(3))

# leave one patient out, Alforja (mean over its 20 seeds), as notebooks 27 and 36
CA = CI["Alforja"]; tot = CA.sum(0)
LA = pd.DataFrame([{"method": "Alforja", "dropped": p, "S_beats_dropped": int(CA[i, 0, [0, 2]].sum()), "S_F1_full": pooled_f1(tot).mean(),
                    "S_F1": np.nanmean(pooled_f1(tot - CA[i])), "S_F1 seed min": np.nanmin(pooled_f1(tot - CA[i])), "S_F1 seed max": np.nanmax(pooled_f1(tot - CA[i]))}
                   for i, p in enumerate(PATS)])
LA["delta"] = LA["S_F1"] - LA["S_F1_full"]; LA["S_share_dropped"] = LA["S_beats_dropped"] / LA["S_beats_dropped"].sum()
LOPO = pd.concat([pd.read_csv(R36 / "36_incart_leave_one_patient_out_with_wang.csv"), LA], ignore_index=True)
LOPO.to_csv(OUT / "39_incart_leave_one_patient_out_with_alforja.csv", index=False)
print(LA.loc[LA["delta"].abs().idxmax(), ["dropped", "S_F1_full", "S_F1", "delta"]].to_dict(), "| largest other |change|:", round(LA[LA["dropped"] != "P15"]["delta"].abs().max(), 3))
""")

md("""
## 7. Alpha = 1.0 (planned, sensitivity)

The 3 new primary pairs with the alpha = 1.0 seeds, Holm over 6 together with the 3 old pairs; and pooled S-F1.
""")
code("""
SENS = pairs(M4, "6 pairs, alpha 1.0", src={"Alforja": "Alforja alpha 1.0"})
SENS.to_csv(OUT / "39_alpha_sensitivity_pairs.csv", index=False)
display(SENS[SENS["new"]].round(3))
display(SPREAD.loc["alpha 1.0"].round(3))
""")

md("""
## 8. Exploratory (as section 8 of notebook 36)

**Everything here is exploratory.**
* "All seeds": Alforja 20, Wang 20, Saenz-Cogollo 20 forest seeds (notebook 35), Zhang-style 20, our CNN 10, Mondéjar-Guerra fixed.
* "Paper's models": the single models of notebook 31 (Zhang-style and CNN are 3-seed ensembles). For Wang and Alforja it is the mean-probability ensemble of their 20 seeds.
* Unlike notebook 36, every method is scored here on the same beats (section 4), so the four old methods' numbers can differ slightly from notebooks 35 and 36.
""")
code("""
ALLSEEDS = {"Mondéjar": "Mondéjar", "Saenz": "Saenz 20 seeds", "Wang": "Wang", "Alforja": "Alforja", "Zhang-style": "Zhang-style", "CNN": "CNN"}
PAPER = {"Mondéjar": "Mondéjar", "Saenz": "paper Saenz", "Wang": "Wang ensemble", "Alforja": "Alforja ensemble", "Zhang-style": "paper Zhang", "CNN": "paper CNN"}
S_ = lambda db, k: CNT[db][k]
NO232 = np.array(DS2) != "232"

def draws(db, names, B=10_000, seed=38):
    rng = np.random.default_rng(seed); R = len(RECS[db])
    w = rng.multinomial(R, [1 / R] * R, B).astype(float)
    out = {k: np.empty((B, len(names))) for k in ("pooled S-F1", "mean per-record S-F1", "median per-record S-F1")}
    wh = w[:, HAS[db]]; n = HAS[db].sum(); pick = rng.integers(0, n, (B, n))
    for j, m in enumerate(names):
        c, f = S_(db, m).astype(float), F(db, m); K = f.shape[1]
        sw = rng.multinomial(K, [1 / K] * K, B) / K
        out["pooled S-F1"][:, j] = (pooled_f1(np.tensordot(w, c, (1, 0))) * sw).sum(1)
        g = f @ sw.T
        out["mean per-record S-F1"][:, j] = (wh * g.T).sum(1) / wh.sum(1)
        out["median per-record S-F1"][:, j] = np.median(np.take_along_axis(g.T, pick, 1), 1)
    return out

rows, RANK = [], {}
for set_name, meths in (("6 methods", M6), ("5 methods, without CNN", M5)):
    for db in RECS:
        for models, names in (("all seeds", ALLSEEDS), ("paper's models", PAPER)):
            Dd = draws(db, [names[m] for m in meths])
            for k, x in Dd.items():
                r = stats.rankdata(-np.round(x, 10), axis=1)
                if models == "all seeds": RANK[set_name, db, k] = r
                est = [pooled_f1(S_(db, names[m]).sum(0)).mean() if k[0] == "p" else (F(db, names[m]).mean() if "mean" in k else np.median(F(db, names[m]).mean(1))) for m in meths]
                er = stats.rankdata(-np.array(est))
                for j, m in enumerate(meths):
                    rows.append({"methods": set_name, "database": db, "models": models, "measure": k, "method": m, "score": est[j], "low": np.nanpercentile(x[:, j], 2.5), "high": np.nanpercentile(x[:, j], 97.5),
                                 "rank": er[j], "rank, low": np.percentile(r[:, j], 2.5), "rank, high": np.percentile(r[:, j], 97.5), "ranked first": (r[:, j] == 1).mean(), "ranked last": (r[:, j] == len(meths)).mean()})
RANKS = pd.DataFrame(rows); RANKS.to_csv(OUT / "39_rank_intervals.csv", index=False)
display(RANKS.query("models == 'all seeds' and methods == '6 methods'").drop(columns=["models", "methods"]).set_index(["measure", "database", "method"]).sort_index(level=[0, 1], sort_remaining=False).round(2))
rows = []
for set_name, meths in (("6 methods", M6), ("5 methods, without CNN", M5)):
    n = len(meths)
    for k in ("pooled S-F1", "mean per-record S-F1", "median per-record S-F1"):
        a, b = RANK[set_name, "DS2", k], RANK[set_name, "SVDB", k]
        con = sum(np.sign(a[:, i] - a[:, j]) * np.sign(b[:, i] - b[:, j]) for i, j in combinations(range(n), 2)) / (n * (n - 1) / 2)
        e = [RANKS.query("methods == @set_name and models == 'all seeds' and measure == @k and database == @db").set_index("method").loc[meths, "score"].to_numpy() for db in RECS]
        rows.append({"methods": set_name, "measure": k, "Kendall tau of the point estimates": stats.kendalltau(e[0], e[1]).statistic, "tau over draws, median": np.median(con),
                     "low": np.percentile(con, 2.5), "high": np.percentile(con, 97.5)})
TAU = pd.DataFrame(rows); TAU.to_csv(OUT / "39_order_agreement.csv", index=False); display(TAU.round(2))
""")
code("""
INK, INK2, BLUE, GREY = "#191919", "#666666", "#257de0", "#b5b5b5"
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True, constrained_layout=True)
COL = {"DS2": "#257de0", "SVDB": "#d9730d"}
for x, k in zip(ax, ("pooled S-F1", "mean per-record S-F1")):
    for off, db in ((.16, "DS2"), (-.16, "SVDB")):
        t = RANKS.query("methods == '6 methods' and models == 'all seeds' and measure == @k and database == @db").set_index("method").loc[M6]
        yy = np.arange(6)[::-1] + off
        x.hlines(yy, t["rank, low"], t["rank, high"], color=COL[db], lw=2)
        x.scatter(t["rank"], yy, s=46, zorder=3, color=COL[db], marker="o" if db == "DS2" else "D", edgecolor="white", linewidth=1, label=db)
    x.set_title(k[0].upper() + k[1:], loc="left", fontsize=10, color=INK); x.set_xlim(.7, 6.3); x.set_xticks(range(1, 7)); x.set_xlabel("Rank (1 = best)", fontsize=9, color=INK2)
    x.grid(axis="x", color="#e6e6e6", lw=.7); x.set_axisbelow(True); x.spines[["top", "right", "left"]].set_visible(False); x.tick_params(length=0, colors=INK2, labelsize=9)
ax[0].set_yticks(np.arange(6)[::-1], ["Mondéjar", "Saenz", "Wang 2020*", "Alforja 2026*", "Zhang-style", "CNN"])
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower left", ncols=2, frameon=False, fontsize=9)
fig.text(.99, .02, "Line: 95% interval over records and seeds. *Added after the other results were known.", ha="right", fontsize=8, color=INK2)
for e in ("pdf", "png"):
    fig.savefig(OUT / f"39_rank_intervals_6.{e}", dpi=300, bbox_inches="tight")
plt.show()
""")

md("""
### 8.2 Exact Wilcoxon on per-record S-F1 (paper's models)
Holm within each family: 6 exact pairs, 10 without the CNN, 15 with all six.
""")
code("""
def signed_rank(d):                                          # exact for any n, ties allowed (as notebooks 31, 34, 35, 36)
    d = np.round(d[~np.isclose(d, 0)], 12)
    if len(d) == 0:
        return 1.0
    r2, pmf = np.rint(2 * stats.rankdata(np.abs(d))).astype(int), np.array([1.0])
    for r in r2:
        nxt = np.zeros(len(pmf) + r); nxt[:len(pmf)] += pmf / 2; nxt[r:] += pmf / 2; pmf = nxt
    t = np.abs(2 * np.arange(len(pmf)) - r2.sum())
    return float(min(1, pmf[t >= abs(2 * r2[d > 0].sum() - r2.sum())].sum()))

rows = []
for db, lab, keep in (("DS2", "DS2", np.ones(HAS["DS2"].sum(), bool)), ("DS2", "DS2 without 232", NO232[HAS["DS2"]]), ("SVDB", "SVDB", np.ones(HAS["SVDB"].sum(), bool))):
    for a, b in combinations(M6, 2):
        d = (F(db, PAPER[a]) - F(db, PAPER[b]))[keep, 0]
        rows.append({"set": lab, "A": a, "B": b, "records": int(keep.sum()), "A higher": int((d > 1e-12).sum()), "B higher": int((d < -1e-12).sum()), "mean diff": d.mean(), "p": signed_rank(d)})
WIL = pd.DataFrame(rows)
for fam, meths in (("Holm, 6 exact", M4), ("Holm, 10 without CNN", M5), ("Holm, 15", M6)):
    m = WIL["A"].isin(meths) & WIL["B"].isin(meths)
    WIL.loc[m, fam] = WIL[m].groupby("set")["p"].transform(lambda p: holm(p.to_numpy()))
WIL.to_csv(OUT / "39_wilcoxon_pairs.csv", index=False)
display(WIL[(WIL["A"] == "Alforja") | (WIL["B"] == "Alforja")].round(4))
print({f: WIL.groupby("set")[f].apply(lambda p: int((p < .05).sum())).to_dict() for f in ("Holm, 6 exact", "Holm, 10 without CNN", "Holm, 15")})
""")

md("""
### 8.3 Confidence intervals for Alforja
Pooled S-F1 with a 95% percentile interval over 10,000 draws of records (INCART: patients) and of the 20 seeds.
""")
code("""
def boot_one(C, n_boot=10_000, seed=38):
    rng = np.random.default_rng(seed); R = len(C); out = []
    for i in range(0, n_boot, 1000):
        k = min(1000, n_boot - i)
        w = rng.multinomial(R, [1 / R] * R, k).astype(float)
        s = rng.integers(0, C.shape[1], (k, C.shape[1]))
        out.append(np.take_along_axis(pooled_f1(np.tensordot(w, C, (1, 0))), s, 1).mean(1))
    return pooled_f1(C.sum(0)).mean(), *np.nanpercentile(np.concatenate(out), [2.5, 97.5])

IPAT = sorted(set(incart.PATIENT_OF.values())); ip = PRED["INCART"]
CI_ALL = rec_counts(ip.assign(record=ip["patient"]), al, IPAT)
no15 = np.array(IPAT) != "P15"
dsall = {db: rec_counts(PRED[db], al, RECS[db]) for db in RECS}          # all beats Alforja scored
WCI = pd.DataFrame([{"Alforja 2026": lab, "pooled S-F1 (mean of 20 seeds)": e, "low": lo, "high": hi}
                    for lab, C in (("DS2", dsall["DS2"]), ("DS2 without 232", dsall["DS2"][NO232]), ("SVDB", dsall["SVDB"]), ("INCART", CI_ALL), ("INCART without P15", CI_ALL[no15]))
                    for e, lo, hi in [boot_one(C.astype(float))]])
WCI.to_csv(OUT / "39_alforja_confidence_intervals.csv", index=False); display(WCI.round(3))
""")

md("""
### 8.4 Mixed models (as notebook 36, section 8.4)
Logistic model with one random effect per record and method, paper's models. Detection: records with S beats. False alarms: all records.
Holm over the 5 Alforja pairs within each outcome and database.
""")
code("""
NS = {db: np.bincount(M[db]["record"].map({r: i for i, r in enumerate(RECS[db])}), minlength=len(RECS[db])) for db in RECS}
def outcome(c, db, which):
    nS = c[:, [0, 2]].sum(1)
    return (c[:, 0], nS) if which == "detection" else (c[:, 1], NS[db] - nS)
rows = []
for db in RECS:
    for w in ("detection", "false alarms"):
        jobs = []
        for b in ["Mondéjar", "Saenz", "Wang", "Zhang-style", "CNN"]:
            (ka, na), (kb, nb) = outcome(S_(db, PAPER["Alforja"])[:, 0], db, w), outcome(S_(db, PAPER[b])[:, 0], db, w)
            jobs.append((b, ka, kb, np.maximum(na, nb)))
        res = Parallel(n_jobs=4)(delayed(glmm.paired_test)(ka, kb, n) for _, ka, kb, n in jobs)
        t = pd.DataFrame([{"set": db, "outcome": w, "A": "Alforja", "B": b, **r} for (b, *_), r in zip(jobs, res)])
        t["p_holm_5"] = holm(t["p"].to_numpy())
        t.loc[t["B"] != "CNN", "p_holm_4 (without CNN)"] = holm(t.loc[t["B"] != "CNN", "p"].to_numpy())
        rows.append(t)
GL = pd.concat(rows, ignore_index=True); GL.to_csv(OUT / "39_mixed_model.csv", index=False)
display(GL[["set", "outcome", "A", "B", "records", "rate_A", "rate_B", "or", "or_lo", "or_hi", "p", "p_holm_5", "p_holm_4 (without CNN)"]].round(3))
""")

md("""
### 8.5 Figure 5 rows with Alforja (as notebook 36, section 8.6)
Pooled difference with notebook 25's record bootstrap; per-record Hodges–Lehmann estimate with the exact signed-rank interval.
Alforja = 20-seed ensemble on its own beats. The other models are notebook 29's, and Wang's rows come from notebook 36.
Holm over the method family, which now has the 10 pairs of notebook 29, 4 Wang pairs and 5 Alforja pairs.
""")
code("""
def hodges_lehmann(d):
    d = np.asarray(d, float); n = len(d)
    i, j = np.triu_indices(n)
    w = np.sort((d[i] + d[j]) / 2)
    pmf = np.array([1.0])
    for r in range(1, n + 1):
        nxt = np.zeros(len(pmf) + r); nxt[:len(pmf)] += pmf / 2; nxt[r:] += pmf / 2; pmf = nxt
    k = int(np.searchsorted(np.cumsum(pmf), 0.025, side="right"))
    return np.median(w), w[max(k - 1, 0)], w[len(w) - max(k, 1)]

S29 = pd.read_parquet(R29 / "29_scores_DS2.parquet").astype({"record": str, "label": str})
inv = {v: k for k, v in CODE.items()}
C29 = {name: T.counts_from_preds(pd.DataFrame({"record": S29["record"], "label": S29["label"], "pred": S29[col].astype(str)}))
       for name, col in (("Mondéjar strict", "pred_Mondejar_strict"), ("Saenz strict", "pred_Saenz_strict"), ("Zhang strict", "pred_Zhang_strict"), ("CNN", "pred_CNN"))}
w36 = pd.read_parquet(R36 / "36_probs_DS2_wang.parquet", columns=["record", "sample", "y", "pred_Wang"]).astype({"record": str})
C29["Wang strict"] = T.counts_from_preds(pd.DataFrame({"record": w36["record"], "label": w36["y"].map(inv), "pred": w36["pred_Wang"].map(inv)}))
d2 = PRED["DS2"]
C29["Alforja"] = T.counts_from_preds(pd.DataFrame({"record": d2["record"], "label": d2["y"].map(inv), "pred": d2["pred_Alforja"].map(inv)}))
PT = T.PairedTester(len(DS2))
SETS29 = {"full": np.ones(len(DS2), bool), "no 232": NO232}
new = []
for s, msk in SETS29.items():
    for b in ("Mondéjar strict", "Saenz strict", "Wang strict", "Zhang strict", "CNN"):
        r = [x for x in PT.test(C29["Alforja"], C29[b], msk, "Alforja", b) if x["metric"] == "S_F1"][0]
        new.append({"family": "methods", "set": s, **r})
NEWA = pd.DataFrame(new)
T29 = pd.read_csv(R29 / "29_tests_S_F1.csv"); T29 = T29[T29["set"].isin(["full", "no 232"])]
F36 = pd.read_csv(R36 / "36_fig5_data_with_wang.csv")
W5 = F36[F36["A"] == "Wang strict"][["family", "set", "A", "B", "p_wilcoxon"]]
ALLP = pd.concat([T29[["family", "set", "A", "B", "p_wilcoxon"]], W5, NEWA[["family", "set", "A", "B", "p_wilcoxon"]]], ignore_index=True)
ALLP["p_holm with Wang and Alforja"] = ALLP.groupby(["family", "set"])["p_wilcoxon"].transform(lambda p: holm(p.to_numpy()))
rows = []
for r in NEWA.itertuples():
    d = (T.f1_from(C29[r.A])[:, 1] - T.f1_from(C29[r.B])[:, 1])[SETS29[r.set]]
    hl, lo, hi = hodges_lehmann(d[np.isfinite(d)])
    rows.append({"family": r.family, "set": r.set, "A": r.A, "B": r.B, "pooled": r.delta, "pooled_lo": r.ci_low, "pooled_hi": r.ci_high,
                 "per_record": hl, "rec_lo": lo, "rec_hi": hi, "records": f"{r.records_A_better}/{r.records_B_better}", "p_wilcoxon": r.p_wilcoxon})
FIG5A = pd.DataFrame(rows)
FIG5 = pd.concat([F36.drop(columns=[c for c in F36.columns if c.startswith("p_holm")]), FIG5A], ignore_index=True)
FIG5 = FIG5.merge(ALLP[["family", "set", "A", "B", "p_holm with Wang and Alforja"]], on=["family", "set", "A", "B"], how="left")
FIG5.to_csv(OUT / "39_fig5_data_with_alforja.csv", index=False)
display(FIG5[FIG5["A"] == "Alforja"].round(3))
""")
code("""
# seed spread: Alforja's 20 seeds, pooled DS2 S-F1 (full, without 232) and per record (rows added to notebook 36's tables)
C = dsall["DS2"]; nS = C[:, 0, [0, 2]].sum(1); fr = pooled_f1(C)
SP = pd.concat([pd.read_csv(R36 / "36_seed_spread_pooled.csv"),
                pd.DataFrame([{"model": "Alforja 2026*", "subset": sub, "seed": s, "pooled S-F1": v} for sub, msk in (("Full DS2", slice(None)), ("Without record 232", NO232))
                              for s, v in enumerate(pooled_f1(C[msk].sum(0)), 1)])], ignore_index=True)
SPR = pd.concat([pd.read_csv(R36 / "36_seed_spread_records.csv"),
                 pd.DataFrame([{"model": "Alforja 2026*", "record": DS2[i], "S beats": int(nS[i]), "median": np.median(fr[i]), "min": fr[i].min(), "max": fr[i].max()} for i in np.flatnonzero(nS > 0)])], ignore_index=True)
SP.to_csv(OUT / "39_seed_spread_pooled_with_alforja.csv", index=False); SPR.to_csv(OUT / "39_seed_spread_records_with_alforja.csv", index=False)
display(SP.groupby(["model", "subset"])["pooled S-F1"].agg(["median", "min", "max"]).round(3))
""")
code("""
# figure: Alforja's seeds on DS2 against the published value, and the 3 new primary pairs on DS2 and SVDB
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True, gridspec_kw={"width_ratios": [0.8, 1.2, 1.2]})
x = ax[0]
for j, sub in enumerate(["DS2", "SVDB"]):
    v = SEEDTAB.query("arm == 'alpha 0.85' and subset == @sub")["S_F1"].to_numpy()
    x.scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-.12, .12, len(v)), v, s=16, color=BLUE, alpha=.8, lw=0)
x.scatter([0], [PUB_S_F1], marker="_", s=400, color=INK2, lw=2); x.text(0.2, PUB_S_F1, "published", va="center", fontsize=8, color=INK2)
x.set_xticks([0, 1], ["DS2", "SVDB"]); x.set_xlim(-.5, 1.5); x.set_ylim(0, 0.5); x.set_ylabel("Pooled S-F1 (one dot = one seed)", fontsize=8, color=INK2)
x.set_title("Alforja 2026, 20 seeds", loc="left", fontsize=10, color=INK)
for x, db in zip(ax[1:], ["DS2", "SVDB"]):
    t = SIX[(SIX["database"] == db) & SIX["new"]].reset_index(drop=True)
    sign = np.where(t["A"] == "Alforja", 1, -1)
    other = np.where(t["A"] == "Alforja", t["B"], t["A"])
    yy = np.arange(len(t))[::-1]
    x.axvline(0, color=GREY, lw=1)
    for i, r in t.iterrows():
        lo, hi = sorted([sign[i] * r["ci_low"], sign[i] * r["ci_high"]])
        x.hlines(yy[i], lo, hi, color=BLUE, lw=2)
        x.scatter(sign[i] * r["diff"], yy[i], s=40, zorder=3, edgecolor=BLUE, linewidth=1.6, color=BLUE if r["significant"] else "white")
    x.set_yticks(yy, [f"Alforja − {b}" for b in other]); x.set_xlim(-.6, .6)
    x.set_title(f"{db}: {int(t['significant'].sum())} of 3 new pairs separated", loc="left", fontsize=10, color=INK)
    x.set_xlabel("Difference in mean per-record S-F1", fontsize=8, color=INK2)
for x in ax:
    x.spines[["top", "right"]].set_visible(False); x.tick_params(length=0, colors=INK2, labelsize=8)
fig.text(.99, -.05, "Filled: Holm p < 0.05 over the 6 pairs of exact reproductions. Line: 95% interval over records and seeds, not Holm-corrected.", ha="right", fontsize=8, color=INK2)
for e in ("pdf", "png"):
    fig.savefig(OUT / f"39_alforja.{e}", dpi=300, bbox_inches="tight")
plt.show()
json.dump({"alforja_commit": ALFORJA_COMMIT, "alpha_main": 0.85, "seeds": SEEDS, "xgboost": xgboost.__version__,
           "go_no_go_seed42_DS2": {"S_Se": round(m42["S"][1], 2), "S_+P": round(m42["S"][0], 2)}, "published": {"S_Se": 15.35, "S_+P": 28.31, "S_F1": PUB_S_F1}},
          open(OUT / "39_run_summary.json", "w"), indent=1)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "39_alforja_reproduction.ipynb")
print("written")
