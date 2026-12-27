"""Builds notebooks/36_wang_reproduction.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 36 — Wang et al. 2020 as a fifth method: exact reproduction, original vs strict protocol, DS2, SVDB, INCART

**Plan:** `docs/PLAN_36_wang_reproduction.md`, committed before any strict, SVDB or INCART score of Wang existed.
Answers major comment 1 of the practice referee report (too few faithfully reproduced methods).

| Section | Question | Status |
|---|---|---|
| 1 | Does our port give exactly the paper's numbers with the authors' own trained model? | go/no-go |
| 2 | Strict step: focal loss or cross-entropy, chosen on DS1 patients | planned |
| 3 | Per-beat predictions, same format as notebooks 33 and 34 | planned |
| 4 | Original protocol retrained with 20 seeds; protocol steps; protocol effect | planned, secondary |
| 5 | **Wang against the four other strict methods on DS2 and SVDB (10 pairs, Holm)** | **planned, primary** |
| 6 | INCART | planned, secondary |
| 7 | Order of the five methods | exploratory |
| 8 | Rank intervals, Wilcoxon, CIs, mixed models, INCART per patient, figure data with Wang | exploratory, asked for after the results |

**How to run.** Training: `python -m src.wang_runs RUNS_DIR choice`, then `main`, then `external` (about 3 hours on a 4-core CPU,
or set `RUN_TRAINING = True` below). After that, *Run all* takes a few minutes.
""")
md("## 0. Setup")
code("""
import os, sys, subprocess, hashlib, json, urllib.request, warnings
from pathlib import Path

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
from IPython.display import display
from sklearn.preprocessing import RobustScaler
from src import config as cfg, svdb, incart
from src import paired_tests as T
from src.crossed_tests import crossed_t, pooled_f1
from src.paired_tests import DS2, holm
from src.repro import wang as W
from src import wang_runs as WR

# ===================== USER SETTINGS =====================
RUN_TRAINING = False                       # True: train every missing model here (about 3 hours on 4 CPU cores)
RUNS = Path(os.environ.get("WANG36_DIR", cfg.DATA_DIR / "wang36"))      # weights + probabilities of src.wang_runs
# =========================================================

pd.set_option("display.width", 220, "display.max_columns", 40)
RES = REPO_ROOT / "results"
OUT = Path(os.environ.get("NB36_OUT", RES / "2026-12-26_wang_36")); OUT.mkdir(parents=True, exist_ok=True)
R31, R33, R34, R27 = (RES / d for d in ("2026-12-25_svdb_strict_31", "2026-12-25_seed_stability_33", "2026-12-26_round2_34", "2026-12-18_incart_strict_27"))
CL = list("NSVF")
REPORTED = {"S_Se": 81.37, "S_+P": 68.34}
REPORTED["S_F1"] = 2 * REPORTED["S_Se"] * REPORTED["S_+P"] / (REPORTED["S_Se"] + REPORTED["S_+P"]) / 100
WANG_COMMIT = "45663e94276572212d47ec567920aa528602e919"
H5 = {"model_focalloss": "a68ed3bca96fb43040091230b6fe46c86ce7fad1f2bda468cec308bbddf645a4",
      "model_crossentropy": "6ae76f8a2c777144c149cd4492521d95d1b66c2726f8d8048f31077c51dd9aeb"}

if RUN_TRAINING:
    for stage in ("choice", "main", "external"):
        subprocess.run([sys.executable, "-m", "src.wang_runs", str(RUNS), stage], cwd=REPO_ROOT, check=True)
print("runs:", RUNS, "| results:", OUT)
""")

md("""
## 1. Go/no-go: the authors' trained model through our port

Their Keras weights (`models/*.h5` at commit 45663e9, checked by SHA-256) are loaded into `src/repro/wang.py`, and DS2 is
preprocessed by our port of their `preprocessing.py`. The RobustScaler is refitted on DS1, as their `main.py` does.
""")
code("""
D, X = WR.data(RUNS)                                   # MIT-BIH beats of Wang's code (44 records)
rec, y = D["record"].to_numpy().astype(str), D["y"].to_numpy()
tr, te = np.isin(rec, [str(r) for r in cfg.DS1]), np.isin(rec, DS2)
print("beats DS1", np.bincount(y[tr]), "DS2", np.bincount(y[te]), "(N, S, V, F)")
R = RobustScaler().fit(W.rr_matrix(D, "global")[tr]).transform(W.rr_matrix(D, "global"))
GO = {}
for name, sha in H5.items():
    f = RUNS / f"{name}.h5"
    if not f.exists():
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/JackAndCole/Deep-Neural-Network-For-Heartbeat-Classification/{WANG_COMMIT}/models/{name}.h5", f)
    assert hashlib.sha256(f.read_bytes()).hexdigest() == sha, name
    p = W.predict_proba(W.load_keras(f), X[te], R[te]).argmax(1)
    C = pd.crosstab(pd.Categorical(y[te], range(4)), pd.Categorical(p, range(4)), dropna=False).to_numpy()
    GO[name] = {"S_Se": 100 * C[1, 1] / C[1].sum(), "S_+P": 100 * C[1, 1] / C[:, 1].sum(), "accuracy": C.trace() / C.sum(), "S row (N S V F)": C[1].tolist()}
GO = pd.DataFrame(GO).T; display(GO)
assert round(GO.loc["model_focalloss", "S_Se"], 2) == REPORTED["S_Se"] and round(GO.loc["model_focalloss", "S_+P"], 2) == REPORTED["S_+P"]
print("PASS: exactly the paper's S Se/+P 81.37/68.34.")
GO.to_csv(OUT / "36_authors_model_DS2.csv")
""")

md("""
## 2. Strict step: loss chosen on DS1 patients

Causal RR, the 4 DS1 patient folds of notebook 24, seeds 1 to 3, pooled S-F1 of the out-of-fold predictions. Ties within 0.01 keep focal loss.
""")
code("""
CHOICE = pd.read_csv(RUNS / "loss_choice.csv"); LOSS = WR.chosen_loss(RUNS)
display(CHOICE.groupby("loss")[["DS1_val_S_F1", "DS1_val_S_Se", "DS1_val_S_PPV", "DS1_val_macro_F1"]].agg(["mean", "min", "max"]).round(3))
print("strict loss:", LOSS)
CHOICE.to_csv(OUT / "36_loss_choice_DS1.csv", index=False)
ARMS = WR.arms(RUNS)                                   # arm -> (RR kind, loss)
print(ARMS)
""")

md("""
## 3. Per-beat predictions

Same layout as notebooks 33 and 34: `wang_{arm}_sNN_pred` (0..3 = N, S, V, F) and the S, V, F probabilities. `pred_Wang` / `pS_Wang` use the
mean probability of the 20 strict seeds. Wang's code gives no prediction for the first and last beat of a record and for Q beats.
""")
code("""
def frame(Dx, cols):
    out = Dx[["record", "sample", "y"]].copy().astype({"record": str})
    return pd.concat([out, pd.DataFrame(cols, index=Dx.index)], axis=1)

cols, Pst, ENS = {}, [], {}
for s in WR.SEEDS:
    for arm in ARMS:
        z = np.load(RUNS / "runs" / (WR.name(("main", arm, s, None)) + ".npz"))
        assert (z["te"] == np.flatnonzero(te)).all()
        cols[f"wang_{arm}_s{s:02d}_pred"] = z["P"].argmax(1).astype(np.int8)
        for k, c in enumerate("SVF", 1):
            cols[f"wang_{arm}_s{s:02d}_{c}"] = z["P"][:, k].round(4).astype(np.float32)
        ENS.setdefault(arm, []).append(z["P"])
        if arm == "strict":
            Pst.append(z["P"])
ENS = {a: np.mean(v, 0) for a, v in ENS.items()}            # mean probability over the 20 seeds of each arm
cols["pred_Wang"] = np.mean(Pst, 0).argmax(1).astype(np.int8); cols["pS_Wang"] = np.mean(Pst, 0)[:, 1].round(5)
PRED = {"DS2": frame(D[te].reset_index(drop=True), cols)}
PRED["DS2"].to_parquet(OUT / "36_probs_DS2_wang.parquet", index=False)

for db, mod in (("SVDB", svdb), ("INCART", incart)):
    Dx, _ = WR.data(RUNS, db.lower())
    z = np.load(RUNS / f"probs_{db.lower()}.npz")
    cols = {}
    for k in z.files:                                  # strict_sNN (and step2_sNN)
        cols[f"wang_{k}_pred"] = z[k].argmax(1).astype(np.int8)
        for j, c in enumerate("SVF", 1):
            cols[f"wang_{k}_{c}"] = z[k][:, j].round(4).astype(np.float32)
    P = np.mean([z[f"strict_s{s:02d}"] for s in WR.SEEDS], 0)
    cols["pred_Wang"], cols["pS_Wang"] = P.argmax(1).astype(np.int8), P[:, 1].round(5)
    PRED[db] = frame(Dx, cols)
    if db == "INCART":
        PRED[db]["patient"] = PRED[db]["record"].map(incart.PATIENT_OF)
    PRED[db].to_parquet(OUT / f"36_seeds_{db}_wang.parquet", index=False)
print({db: len(d) for db, d in PRED.items()}, "beats with a Wang prediction")
""")

md("""
## 4. Original protocol with 20 seeds, protocol steps, protocol effect (planned, secondary)

Pooled DS2 S-F1 of each seed, with and without record 232. `collapsed` = pooled DS2 S-F1 below half of the arm's median (notebook 33's label).
""")
code("""
def seed_scores(d, arm, keep=None):
    m = np.ones(len(d), bool) if keep is None else keep
    yy, rows = d["y"].to_numpy()[m], []
    for s in WR.SEEDS:
        p = d[f"wang_{arm}_s{s:02d}_pred"].to_numpy()[m]
        tp, ps, n = ((yy == 1) & (p == 1)).sum(), (p == 1).sum(), (yy == 1).sum()
        rows.append({"seed": s, "S_Se": 100 * tp / n, "S_+P": 100 * tp / max(ps, 1), "S_F1": 2 * tp / (n + ps)})
    return pd.DataFrame(rows)

d2 = PRED["DS2"]; no232 = d2["record"] != "232"
SEEDTAB = pd.concat([seed_scores(d2, a).assign(arm=a, subset="DS2") for a in ARMS] +
                    [seed_scores(d2, a, no232).assign(arm=a, subset="DS2 without 232") for a in ARMS], ignore_index=True)
COLL = {a: (lambda f: f < np.median(f) / 2)(SEEDTAB.query("arm == @a and subset == 'DS2'")["S_F1"].to_numpy()) for a in ARMS}
SEEDTAB["collapsed"] = np.concatenate([COLL[a] for a in ARMS] * 2)
SEEDTAB.to_csv(OUT / "36_seeds_DS2.csv", index=False)
SPREAD = SEEDTAB.groupby(["subset", "arm"])["S_F1"].agg(["mean", "std", "min", "median", "max"])
SPREAD["collapsed"] = SEEDTAB.groupby(["subset", "arm"])["collapsed"].sum()
display(SPREAD.round(3))
o = SEEDTAB.query("arm == 'original' and subset == 'DS2'")["S_F1"]
print(f"Reported S-F1 {REPORTED['S_F1']:.3f}; retrained original seeds: {(o >= REPORTED['S_F1']).sum()} of 20 at or above it, "
      f"median {o.median():.3f}, range {o.min():.3f} to {o.max():.3f}")

# cumulative steps (as notebook 24): mean over seeds of pooled S Se, +P, S-F1
order = ["original"] + (["step2"] if "step2" in ARMS else []) + ["strict"]
label = {"original": "original: whole-record RR, focal loss", "step2": "+ causal RR (focal loss)",
         "strict": "+ loss chosen on DS1 (cross-entropy)" if "step2" in ARMS else "+ causal RR (loss chosen on DS1 = focal, no change)"}
STEPS = pd.DataFrame([{"step": label[a], **SEEDTAB.query("arm == @a and subset == 'DS2'")[["S_Se", "S_+P", "S_F1"]].mean().to_dict(),
                       "S_F1 without 232": SEEDTAB.query("arm == @a and subset == 'DS2 without 232'")["S_F1"].mean()} for a in order])
STEPS.loc[len(STEPS)] = {"step": "reported in the paper", "S_Se": REPORTED["S_Se"], "S_+P": REPORTED["S_+P"], "S_F1": REPORTED["S_F1"], "S_F1 without 232": np.nan}
STEPS.to_csv(OUT / "36_steps.csv", index=False); display(STEPS.round(3))
""")
code("""
# per-record S-F1 of the Wang arms, DS2 records with S beats; protocol effect = crossed t-test (one test, planned)
def rec_f1(d, pred_cols, records):
    ri = d["record"].astype(str).map({r: i for i, r in enumerate(records)}).to_numpy()
    yS = d["y"].to_numpy() == 1
    C = np.stack([np.stack([np.bincount(ri[m], minlength=len(records)) for m in (yS & (d[c].to_numpy() == 1), ~yS & (d[c].to_numpy() == 1), yS & (d[c].to_numpy() != 1))], 1)
                  for c in pred_cols], 1)                  # (records, seeds, 3)
    return C

CW = {a: rec_f1(d2, [f"wang_{a}_s{s:02d}_pred" for s in WR.SEEDS], DS2) for a in ARMS}
HAS2 = CW["strict"][:, 0, [0, 2]].sum(1) > 0
FW = {a: pooled_f1(c)[HAS2] for a, c in CW.items()}
PROT = pd.DataFrame([{"comparison": f"{a} minus original", "records": int(HAS2.sum()), "mean A": FW[a].mean(), "mean original": FW["original"].mean(), **crossed_t(FW[a], FW["original"])}
                     for a in order[1:]])
PROT.to_csv(OUT / "36_protocol_effect.csv", index=False); display(PROT.round(3))
""")

md("""
## 5. Wang against the four other strict methods (planned, primary)

Mean per-record S-F1 over the records with S beats (DS2 16, SVDB 73), argmax rule, crossed t-test over records and seeds.
Mondéjar-Guerra and Saenz-Cogollo: the fixed models of notebook 31. Zhang-style (20 seeds) and our CNN (10 seeds): notebooks 33 and 34.
A pair uses only beats that both methods scored: here, the beats of notebook 34 that also have a Wang prediction.
Holm over the 10 pairs of the 5 methods within each database; the 6 old pairs keep their raw p-values from notebook 34.
""")
code("""
P31 = pd.read_parquet(R31 / "31_predictions.parquet")
P31 = P31[P31[[f"pred_{m}" for m in ("CNN", "Mondejar", "Saenz", "Zhang")]].notna().all(axis=1)].astype({"record": str, "db": str, "label": str})
SEEDED_SRC = {"DS2": {"Zhang-style": (pd.read_parquet(R33 / "33_probs_DS2_zhang.parquet"), "zhang_strict"), "CNN": (pd.read_parquet(R33 / "33_probs_DS2_cnn.parquet"), "cnn")},
              "SVDB": {"Zhang-style": (pd.read_parquet(R34 / "34_seeds_SVDB.parquet"), "zhang_strict"), "CNN": (pd.read_parquet(R34 / "34_seeds_SVDB.parquet"), "cnn")}}
RECS = {"DS2": DS2, "SVDB": svdb.RECORDS}
METHODS = ["Wang", "Mondéjar", "Saenz", "Zhang-style", "CNN"]
OLD = ["Mondéjar", "Saenz", "Zhang-style", "CNN"]
L2I = {c: i for i, c in enumerate(CL)}

F5, COVER = {}, []
for db in RECS:
    base = P31[P31["db"] == db][["record", "sample", "label", "pred_Mondejar", "pred_Saenz"]]
    w = PRED[db][["record", "sample", "y"] + [f"wang_strict_s{s:02d}_pred" for s in WR.SEEDS]]
    m = base.merge(w, on=["record", "sample"], how="inner", validate="one_to_one")
    for name, (src, arm) in SEEDED_SRC[db].items():
        c = [x for x in src.columns if x.startswith(arm + "_s") and x.endswith("_pred")]
        m = m.merge(src[["record", "sample"] + c].astype({"record": str}), on=["record", "sample"], how="left", validate="one_to_one")
        assert m[c].notna().all().all(), (db, name)
    assert (m["label"].map(L2I) == m["y"]).all(), "Wang labels differ from the reference labels"
    COVER.append({"database": db, "beats of notebook 34": len(base), "with a Wang prediction": len(m), "S beats lost": int((base["label"] == "S").sum() - (m["label"] == "S").sum())})
    for c in ("pred_Mondejar", "pred_Saenz"):
        m[c] = m[c].astype(str).map(L2I).fillna(4).astype(int)       # any class outside N, S, V, F counts as an error
    cnt = lambda cols: rec_f1(m, cols, RECS[db])
    C = {"Wang": cnt([f"wang_strict_s{s:02d}_pred" for s in WR.SEEDS]), "Mondéjar": cnt(["pred_Mondejar"]), "Saenz": cnt(["pred_Saenz"]),
         "Zhang-style": cnt(sorted(x for x in m.columns if x.startswith("zhang_strict_s"))), "CNN": cnt(sorted(x for x in m.columns if x.startswith("cnn_s")))}
    has = C["Wang"][:, 0, [0, 2]].sum(1) > 0
    for k, c in C.items():
        F5[db, k] = pooled_f1(c)[has]
        F5[db, k, "pooled"] = pooled_f1(c.sum(0))             # pooled S-F1 of each seed
    F5[db, "has"] = has
COVER = pd.DataFrame(COVER); display(COVER)
print({db: int(F5[db, "has"].sum()) for db in RECS}, "records with S beats")

OLD6 = pd.read_csv(R34 / "34_six_pairs.csv").query("step == 'd'")
rows = []
for db in RECS:
    for b in OLD:
        rows.append({"database": db, "A": "Wang", "B": b, "new": True, "mean A": F5[db, "Wang"].mean(), "mean B": F5[db, b].mean(), **crossed_t(F5[db, "Wang"], F5[db, b])})
    for _, r in OLD6[OLD6["database"] == db].iterrows():
        rows.append({"database": db, "A": r["A"], "B": r["B"], "new": False, **{k: r[k] for k in ("mean A", "mean B", "diff", "ci_low", "ci_high", "t", "df", "p", "seed_share")}})
TEN = pd.DataFrame(rows)
TEN["p_holm_10"] = TEN.groupby("database")["p"].transform(lambda p: holm(p.to_numpy()))
TEN["significant"] = TEN["p_holm_10"] < 0.05
TEN = TEN.merge(OLD6[["database", "A", "B", "p_holm"]].rename(columns={"p_holm": "p_holm_6 (notebook 34)"}), on=["database", "A", "B"], how="left")
TEN.to_csv(OUT / "36_ten_pairs.csv", index=False)
display(TEN.round(3))
FAITHFUL = [("Wang", "Mondéjar"), ("Wang", "Saenz"), ("Mondéjar", "Saenz")]
for db in RECS:
    t = TEN[TEN["database"] == db]
    f = t[[(a, b) in FAITHFUL for a, b in zip(t["A"], t["B"])]]
    print(f"{db}: {int(t['significant'].sum())} of 10 pairs separated; pairs of two exact reproductions separated: {int(f['significant'].sum())} of 3")
""")
code("""
# check: the old pairs recomputed on the beats that also have a Wang prediction (should be close to notebook 34)
chk = pd.DataFrame([{"database": db, "pair": f"{a} vs {b}", **crossed_t(F5[db, a], F5[db, b])} for db in RECS for i, a in enumerate(OLD) for b in OLD[i + 1:]])
display(chk.merge(OLD6.assign(pair=OLD6["A"] + " vs " + OLD6["B"])[["database", "pair", "diff", "p"]], on=["database", "pair"], suffixes=("", " (nb34)"))[["database", "pair", "diff", "diff (nb34)", "p", "p (nb34)"]].round(3))
""")

md("""
## 6. INCART (planned, secondary)

32 patients, per-patient S-F1 over the patients with S beats. Notebook 27's models have one column each (their CNN and Zhang-style are
3-seed ensembles). Holm over the 4 Wang pairs. A pair uses beats that every model scored.
""")
code("""
P27 = pd.read_parquet(R27 / "27_predictions_INCART.parquet").astype({"record": str, "label": str, "pred": str})
NAME27 = {"Mondejar": "Mondéjar", "Saenz": "Saenz", "Zhang": "Zhang-style", "Ours": "CNN"}
wide = P27.pivot_table(index=["record", "patient", "sample", "label"], columns="method", values="pred", aggfunc="first").dropna().reset_index()
wi = PRED["INCART"][["record", "sample", "y", "pred_Wang"] + [f"wang_strict_s{s:02d}_pred" for s in WR.SEEDS]]
mi = wide.merge(wi, on=["record", "sample"], how="inner", validate="one_to_one")
assert (mi["label"].map(L2I) == mi["y"]).all()
print(f"INCART beats scored by all five: {len(mi)} of {P27.groupby('method').size().max()} (S {int((mi['label'] == 'S').sum())})")
for k in NAME27:
    mi[k] = mi[k].map(L2I).fillna(4).astype(int)
PATS = sorted(mi["patient"].unique())
cntp = lambda cols: rec_f1(mi.rename(columns={"patient": "record_p"}).assign(record=mi["patient"]), cols, PATS)
CI = {"Wang": cntp([f"wang_strict_s{s:02d}_pred" for s in WR.SEEDS]), **{v: cntp([k]) for k, v in NAME27.items()}}
hasI = CI["Wang"][:, 0, [0, 2]].sum(1) > 0
FI = {k: pooled_f1(c)[hasI] for k, c in CI.items()}
INC = pd.DataFrame([{"A": "Wang", "B": b, "patients": int(hasI.sum()), "mean A": FI["Wang"].mean(), "mean B": FI[b].mean(), **crossed_t(FI["Wang"], FI[b])} for b in OLD])
INC["p_holm_4"] = holm(INC["p"].to_numpy()); INC.to_csv(OUT / "36_incart_pairs.csv", index=False); display(INC.round(3))

# pooled S-F1 per seed, with and without the dominant patient P15 (as notebook 27)
pf = lambda c, m=slice(None): pooled_f1(c[m].sum(0))
top = PATS.index("P15")
keep = np.arange(len(PATS)) != top
INC_POOL = pd.DataFrame([{"model": k, "pooled S-F1 (mean over seeds)": pf(c).mean(), "min": pf(c).min(), "max": pf(c).max(), "without P15": pf(c, keep).mean()} for k, c in CI.items()])
INC_POOL.to_csv(OUT / "36_incart_pooled.csv", index=False); display(INC_POOL.round(3))
""")

md("## 7. All five strict methods side by side (exploratory)")
code("""
rows = []
for db in RECS:
    for k in METHODS:
        rows.append({"database": db, "method": k, "seeds": F5[db, k].shape[1], "pooled S-F1 (mean over seeds)": F5[db, k, "pooled"].mean(),
                     "mean per-record S-F1": F5[db, k].mean(), "median per-record S-F1": np.median(F5[db, k].mean(1))})
for k in METHODS:
    rows.append({"database": "INCART", "method": k, "seeds": FI[k].shape[1], "pooled S-F1 (mean over seeds)": pf(CI[k]).mean(),
                 "mean per-record S-F1": FI[k].mean(), "median per-record S-F1": np.median(FI[k].mean(1))})
ORDER = pd.DataFrame(rows)
for c in ("pooled S-F1 (mean over seeds)", "mean per-record S-F1"):
    ORDER["rank, " + c.split(" (")[0]] = ORDER.groupby("database")[c].rank(ascending=False).astype(int)
ORDER.to_csv(OUT / "36_five_methods.csv", index=False); display(ORDER.round(3))

""")
code("""
INK, INK2, BLUE, GREY = "#191919", "#666666", "#257de0", "#b5b5b5"
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
x = ax[0]
for j, a in enumerate(["original", "strict"]):
    v = SEEDTAB.query("arm == @a and subset == 'DS2'")["S_F1"].to_numpy()
    x.scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-.12, .12, len(v)), v, s=16, color=BLUE, alpha=.8, lw=0)
x.axhline(REPORTED["S_F1"], color=INK2, ls="--", lw=1); x.text(1.45, REPORTED["S_F1"] + .03, "reported", ha="right", va="bottom", fontsize=8, color=INK2)
x.set_xticks([0, 1], ["original", "strict"]); x.set_xlim(-.5, 1.5); x.set_ylim(0, 1); x.set_ylabel("Pooled DS2 S-F1 (one dot = one seed)", fontsize=8, color=INK2)
x.set_title("Wang 2020, 20 seeds each", loc="left", fontsize=10, color=INK)
for x, db in zip(ax[1:], ["DS2", "SVDB"]):
    t = TEN[(TEN["database"] == db) & TEN["new"]].reset_index(drop=True)
    yy = np.arange(len(t))[::-1]
    x.axvline(0, color=GREY, lw=1)
    for i, r in t.iterrows():
        x.hlines(yy[i], r["ci_low"], r["ci_high"], color=BLUE, lw=2)
        x.scatter(r["diff"], yy[i], s=40, zorder=3, edgecolor=BLUE, linewidth=1.6, color=BLUE if r["significant"] else "white")
    x.set_yticks(yy, [f"Wang − {b}" for b in t["B"]]); x.set_xlim(-.5, .5)
    x.set_title(f"{db}: {int(t['significant'].sum())} of 4 new pairs separated", loc="left", fontsize=10, color=INK)
    x.set_xlabel("Difference in mean per-record S-F1", fontsize=8, color=INK2)
for x in ax:
    x.spines[["top", "right"]].set_visible(False); x.tick_params(length=0, colors=INK2, labelsize=8)
fig.text(.99, -.05, "Filled: Holm p < 0.05 over 10 pairs. Line: 95% interval over records and seeds, not Holm-corrected.", ha="right", fontsize=8, color=INK2)
for e in ("pdf", "png"):
    fig.savefig(OUT / f"36_wang.{e}", dpi=300, bbox_inches="tight")
plt.show()
json.dump({"loss": LOSS, "arms": {k: list(v) for k, v in ARMS.items()}, "seeds": list(WR.SEEDS), "wang_commit": WANG_COMMIT,
           "authors_model_DS2": GO.loc["model_focalloss", ["S_Se", "S_+P"]].round(2).to_dict()}, open(OUT / "36_run_summary.json", "w"), indent=1)
""")


md("""
## 8. Five-method results for the manuscript (exploratory)

**Everything in this section is exploratory.** It was asked for after the results above were known, to give Wang 2020 the
same analyses that notebooks 29, 32, 34 and 35 gave the other four methods. Methods and code follow those notebooks.

* "All seeds": Wang strict 20, Zhang-style 20, our CNN 10, Saenz-Cogollo 20 forest seeds (notebook 35), Mondéjar-Guerra fixed.
* "Paper's models": the single models of notebooks 27/31 (Zhang-style and CNN are 3-seed ensembles), and for Wang the
  **mean-probability ensemble of its 20 seeds** (Wang has no other single model).
* Each method is scored on the beats it predicts (as notebook 35). Wang misses one S beat on DS2 and one on SVDB.
""")
code("""
from itertools import combinations
from joblib import Parallel, delayed
from scipy import stats
from src import glmm
from src.crossed_tests import crossed_boot_pooled
R29, R35 = RES / "2026-12-25_referee_29", RES / "2026-12-26_third_report_35"
CODE = {"N": 0, "S": 1, "V": 2, "F": 3}
HOURS = 0.5
M5 = ["Wang", "Mondéjar", "Saenz", "Zhang-style", "CNN"]
P10 = list(combinations(M5, 2))

def counts(pred, y, rec, R):
    f = lambda m: np.bincount(rec[m], minlength=R)
    return np.stack([np.stack([f((y == c) & (pred == c)), f((y != c) & (pred == c)), f((y == c) & (pred != c))], 1) for c in range(4)], 1)

CNT = {}                                                     # CNT[db, model] = (records, seeds, 4 classes, TP FP FN)
def add(db, name, preds, y, rec):
    ix = pd.Series(rec).astype(str).map({r: i for i, r in enumerate(RECS[db])}).to_numpy(int)
    CNT[db, name] = np.stack([counts(np.asarray(p), np.asarray(y), ix, len(RECS[db])) for p in preds], 1)

for db, files in (("DS2", [R33 / "33_probs_DS2_zhang.parquet", R33 / "33_probs_DS2_cnn.parquet"]), ("SVDB", [R34 / "34_seeds_SVDB.parquet"])):
    for f in files:
        d = pd.read_parquet(f)
        for a in ("zhang_original", "zhang_strict", "cnn"):
            s = sorted(c[:-5] for c in d.columns if c.startswith(a + "_s") and c.endswith("_pred"))
            if s:
                add(db, a, [d[f"{x}_pred"].to_numpy() for x in s], d["y"].to_numpy(), d["record"])
P31r = pd.read_parquet(R31 / "31_predictions.parquet").astype({"record": str, "db": str, "label": str})
P31r = P31r[(P31r["db"] == "DS2") | P31r[["pred_CNN", "pred_Mondejar", "pred_Saenz", "pred_Zhang"]].notna().all(axis=1)]
for db in RECS:
    g = P31r[P31r["db"] == db]
    for k in ("CNN", "Mondejar", "Saenz", "Zhang"):
        h = g[g[f"pred_{k}"].notna()]
        add(db, f"paper {k}", [h[f"pred_{k}"].astype(str).map(CODE).fillna(9).to_numpy(int)], h["label"].map(CODE).to_numpy(), h["record"])
Y29 = pd.read_parquet(R29 / "29_scores_DS2.parquet", columns=["record", "sample", "label"]).astype({"record": str, "label": str})
TRUTH = {"DS2": Y29, "SVDB": P31r[P31r["db"] == "SVDB"][["record", "sample", "label"]]}
for db in RECS:
    d = TRUTH[db].merge(pd.read_parquet(R35 / f"35_saenz_seeds_{db}.parquet").astype({"record": str}), on=["record", "sample"], validate="one_to_one")
    assert len(d) == len(TRUTH[db])
    for k, name in ((6, "saenz_original"), (3, "saenz_strict")):
        add(db, name, [d[f"k{k}_s{s:02d}"].to_numpy() for s in range(1, 21)], d["label"].map(CODE).to_numpy(), d["record"])
for arm in ARMS:
    add("DS2", f"wang_{arm}", [d2[f"wang_{arm}_s{s:02d}_pred"].to_numpy() for s in WR.SEEDS], d2["y"], d2["record"])
    add("DS2", f"wang ens {arm}", [ENS[arm].argmax(1)], d2["y"], d2["record"])
sv = PRED["SVDB"]
add("SVDB", "wang_strict", [sv[f"wang_strict_s{s:02d}_pred"].to_numpy() for s in WR.SEEDS], sv["y"], sv["record"])
add("SVDB", "wang ens strict", [sv["pred_Wang"].to_numpy()], sv["y"], sv["record"])

S = lambda db, m: CNT[db, m][:, :, 1]                        # S counts (records, seeds, 3)
HAS = {db: S(db, "cnn")[:, 0, [0, 2]].sum(1) > 0 for db in RECS}
F = lambda db, m: pooled_f1(S(db, m))[HAS[db]]
NEW = {"Wang": "wang_strict", "Mondéjar": "paper Mondejar", "Saenz": "saenz_strict", "Zhang-style": "zhang_strict", "CNN": "cnn"}
OLD = {"Wang": "wang ens strict", "Mondéjar": "paper Mondejar", "Saenz": "paper Saenz", "Zhang-style": "paper Zhang", "CNN": "paper CNN"}
NO232 = (np.array(DS2) != "232")
for name, v in (("paper Mondejar", .551), ("paper Saenz", .642), ("paper Zhang", .633), ("paper CNN", .469)):
    assert abs(pooled_f1(S("DS2", name).sum(0))[0] - v) < 6e-4, name
assert abs(pooled_f1(S("DS2", "wang_strict").sum(0)).mean() - SEEDTAB.query("arm == 'strict' and subset == 'DS2'")["S_F1"].mean()) < 1e-9
print("PASS: the paper's models give the printed DS2 S-F1; Wang counts equal section 4.", {db: int(h.sum()) for db, h in HAS.items()}, "records with S beats")
print("Wang 20-seed ensemble, pooled S-F1:", {f"{db}, {k}": round(float(pooled_f1(S(db, k).sum(0))[0]), 3) for db, k in (("DS2", "wang ens strict"), ("DS2", "wang ens original"), ("SVDB", "wang ens strict"))})

def signed_rank(d):                                          # exact for any n, ties allowed (as notebooks 31, 34, 35)
    d = np.round(d[~np.isclose(d, 0)], 12)
    if len(d) == 0:
        return 1.0
    r2, pmf = np.rint(2 * stats.rankdata(np.abs(d))).astype(int), np.array([1.0])
    for r in r2:
        nxt = np.zeros(len(pmf) + r); nxt[:len(pmf)] += pmf / 2; nxt[r:] += pmf / 2; pmf = nxt
    t = np.abs(2 * np.arange(len(pmf)) - r2.sum())
    return float(min(1, pmf[t >= abs(2 * r2[d > 0].sum() - r2.sum())].sum()))
""")

md("""
### 8.1 Rank intervals, five methods (as notebook 35, section 7)
10,000 draws of records (and of seeds for methods with seeds); ties share a rank.
""")
code("""
def draws(db, names, B=10_000, seed=36):
    rng = np.random.default_rng(seed); R = len(RECS[db])
    w = rng.multinomial(R, [1 / R] * R, B).astype(float)
    out = {k: np.empty((B, len(names))) for k in ("pooled S-F1", "mean per-record S-F1", "median per-record S-F1")}
    wh = w[:, HAS[db]]
    n = HAS[db].sum(); pick = rng.integers(0, n, (B, n))
    for j, m in enumerate(names):
        c, f = S(db, m).astype(float), F(db, m); K = f.shape[1]
        sw = rng.multinomial(K, [1 / K] * K, B) / K
        out["pooled S-F1"][:, j] = (pooled_f1(np.tensordot(w, c, (1, 0))) * sw).sum(1)
        g = f @ sw.T
        out["mean per-record S-F1"][:, j] = (wh * g.T).sum(1) / wh.sum(1)
        out["median per-record S-F1"][:, j] = np.median(np.take_along_axis(g.T, pick, 1), 1)
    return out
rows, RANK = [], {}
for db in RECS:
    for models, names in (("all seeds", NEW), ("paper's models", OLD)):
        D = draws(db, [names[m] for m in M5])
        for k, x in D.items():
            r = stats.rankdata(-np.round(x, 10), axis=1)
            if models == "all seeds": RANK[db, k] = r
            est = [pooled_f1(S(db, names[m]).sum(0)).mean() if k[0] == "p" else (F(db, names[m]).mean() if "mean" in k else np.median(F(db, names[m]).mean(1))) for m in M5]
            er = stats.rankdata(-np.array(est))
            for j, m in enumerate(M5):
                rows.append({"database": db, "models": models, "measure": k, "method": m, "score": est[j], "low": np.nanpercentile(x[:, j], 2.5), "high": np.nanpercentile(x[:, j], 97.5), "rank": er[j],
                             "rank, low": np.percentile(r[:, j], 2.5), "rank, high": np.percentile(r[:, j], 97.5), "ranked first": (r[:, j] == 1).mean(), "ranked last": (r[:, j] == 5).mean()})
RANKS5 = pd.DataFrame(rows); RANKS5.to_csv(OUT / "36_rank_intervals_5.csv", index=False)
chk = pd.read_csv(R35 / "35_rank_intervals.csv").merge(RANKS5, on=["database", "models", "measure", "method"], suffixes=("_35", ""))
assert np.allclose(chk["score_35"], chk["score"]), "the four methods' scores differ from notebook 35"
print("Point scores of the four methods equal notebook 35.")
display(RANKS5[RANKS5["models"] == "all seeds"].drop(columns="models").set_index(["measure", "database", "method"]).sort_index(level=[0, 1], sort_remaining=False).round(2))
rows = []
for k in ("pooled S-F1", "mean per-record S-F1", "median per-record S-F1"):
    a, b = RANK["DS2", k], RANK["SVDB", k]
    con = sum(np.sign(a[:, i] - a[:, j]) * np.sign(b[:, i] - b[:, j]) for i, j in combinations(range(5), 2)) / 10
    e = [RANKS5.query("models == 'all seeds' and measure == @k and database == @db").set_index("method").loc[M5, "score"].to_numpy() for db in RECS]
    rows.append({"measure": k, "Kendall tau of the point estimates": stats.kendalltau(e[0], e[1]).statistic, "tau over draws, median": np.median(con), "low": np.percentile(con, 2.5), "high": np.percentile(con, 97.5)})
TAU5 = pd.DataFrame(rows); TAU5.to_csv(OUT / "36_order_agreement_5.csv", index=False); display(TAU5.round(2))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, constrained_layout=True)
COL = {"DS2": "#257de0", "SVDB": "#d9730d"}
for x, k in zip(ax, ("pooled S-F1", "mean per-record S-F1")):
    for off, db in ((.16, "DS2"), (-.16, "SVDB")):
        t = RANKS5[(RANKS5["models"] == "all seeds") & (RANKS5["measure"] == k) & (RANKS5["database"] == db)].set_index("method").loc[M5]
        y = np.arange(5)[::-1] + off
        x.hlines(y, t["rank, low"], t["rank, high"], color=COL[db], lw=2)
        x.scatter(t["rank"], y, s=46, zorder=3, color=COL[db], marker="o" if db == "DS2" else "D", edgecolor="white", linewidth=1, label=db)
    x.set_title(k[0].upper() + k[1:], loc="left", fontsize=10, color=INK); x.set_xlim(.7, 5.3); x.set_xticks([1, 2, 3, 4, 5]); x.set_xlabel("Rank (1 = best)", fontsize=9, color=INK2)
    x.grid(axis="x", color="#e6e6e6", lw=.7); x.set_axisbelow(True); x.spines[["top", "right", "left"]].set_visible(False); x.tick_params(length=0, colors=INK2, labelsize=9)
ax[0].set_yticks(np.arange(5)[::-1], ["Wang 2020*"] + M5[1:])
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower left", ncols=2, frameon=False, fontsize=9)
fig.text(.99, .02, "Line: 95% interval over records and seeds. *Added after a review.", ha="right", fontsize=8, color=INK2)
for e in ("pdf", "png"):
    fig.savefig(OUT / f"36_rank_intervals_5.{e}", dpi=300, bbox_inches="tight")
plt.show()
""")

md("""
### 8.2 Per-record Wilcoxon tests with Wang (the paper's test and models)
Exact signed-rank test on per-record S-F1, paper's models (Wang = 20-seed ensemble), Holm over the 10 pairs; the Holm over the
6 old pairs must equal notebook 35. Plus Wang's protocol effect with the same test (ensemble strict against ensemble original).
""")
code("""
rows = []
for db, lab, keep in (("DS2", "DS2", np.ones(HAS["DS2"].sum(), bool)), ("DS2", "DS2 without 232", NO232[HAS["DS2"]]), ("SVDB", "SVDB", np.ones(HAS["SVDB"].sum(), bool))):
    for a, b in P10:
        d = (F(db, OLD[a]) - F(db, OLD[b]))[keep, 0]
        rows.append({"set": lab, "A": a, "B": b, "records": int(keep.sum()), "A higher": int((d > 1e-12).sum()), "B higher": int((d < -1e-12).sum()), "mean diff": d.mean(), "p": signed_rank(d)})
WIL5 = pd.DataFrame(rows)
WIL5["Holm, 10 pairs"] = WIL5.groupby("set")["p"].transform(lambda p: holm(p.to_numpy()))
old = WIL5["A"] != "Wang"
WIL5.loc[old, "Holm, 6 old pairs"] = WIL5[old].groupby("set")["p"].transform(lambda p: holm(p.to_numpy()))
ref = pd.read_csv(R35 / "35_pairs_wilcoxon.csv")
ref = ref.assign(A=ref["pair"].str.split(" vs ").str[0], B=ref["pair"].str.split(" vs ").str[1])
chk = WIL5[old].merge(ref, on=["set", "A", "B"], suffixes=("", "_35"))
assert len(chk) == 18 and np.allclose(chk["p"], chk["p_35"]) and np.allclose(chk["Holm, 6 old pairs"], chk["Holm, 6 pairs"])
print("PASS: the 6 old pairs equal notebook 35.")
WIL5.to_csv(OUT / "36_wilcoxon_10_pairs.csv", index=False)
display(WIL5.round(4))
print("Pairs with Holm p < 0.05 over 10:", WIL5.groupby("set")["Holm, 10 pairs"].apply(lambda p: int((p < .05).sum())).to_dict())
rows = []
for lab, keep in (("DS2", np.ones(HAS["DS2"].sum(), bool)), ("DS2 without 232", NO232[HAS["DS2"]])):
    d = (F("DS2", "wang ens strict") - F("DS2", "wang ens original"))[keep, 0]
    rows.append({"set": lab, "comparison": "Wang ensemble, strict minus original", "records": int(keep.sum()), "strict higher": int((d > 1e-12).sum()), "original higher": int((d < -1e-12).sum()), "mean diff": d.mean(), "p (raw)": signed_rank(d)})
WPROT = pd.DataFrame(rows); WPROT.to_csv(OUT / "36_wilcoxon_wang_protocol.csv", index=False); display(WPROT.round(4))
""")

md("""
### 8.3 Confidence intervals for Wang
Pooled S-F1: 95% percentile interval, 10,000 draws of records (INCART: patients) and of the 20 seeds. Protocol effect:
`crossed_boot_pooled` (as notebooks 33 and 35) and the crossed t-test on per-record S-F1 without record 232.
""")
code("""
def boot_one(C, n_boot=10_000, seed=36):
    rng = np.random.default_rng(seed); R = len(C); out = []
    for i in range(0, n_boot, 1000):
        k = min(1000, n_boot - i)
        w = rng.multinomial(R, [1 / R] * R, k).astype(float)
        s = rng.integers(0, C.shape[1], (k, C.shape[1]))
        out.append(np.take_along_axis(pooled_f1(np.tensordot(w, C, (1, 0))), s, 1).mean(1))
    out = np.concatenate(out)
    return pooled_f1(C.sum(0)).mean(), *np.nanpercentile(out, [2.5, 97.5])

ip = PRED["INCART"]; IPAT = sorted(set(incart.PATIENT_OF.values()))
ipi = ip["patient"].map({p: i for i, p in enumerate(IPAT)}).to_numpy(int)
CI_INC = np.stack([counts(ip[f"wang_strict_s{s:02d}_pred"].to_numpy(), ip["y"].to_numpy(), ipi, len(IPAT))[:, 1] for s in WR.SEEDS], 1)
no15 = np.array(IPAT) != "P15"
rows = []
for lab, C in (("DS2, strict", S("DS2", "wang_strict")), ("DS2 without 232, strict", S("DS2", "wang_strict")[NO232]),
               ("DS2, original", S("DS2", "wang_original")), ("DS2 without 232, original", S("DS2", "wang_original")[NO232]),
               ("SVDB, strict", S("SVDB", "wang_strict")), ("INCART, strict", CI_INC), ("INCART without P15, strict", CI_INC[no15])):
    e, lo, hi = boot_one(C.astype(float))
    rows.append({"Wang 2020": lab, "pooled S-F1 (mean of 20 seeds)": e, "low": lo, "high": hi})
WCI = pd.DataFrame(rows)
for lab, m in (("DS2", slice(None)), ("DS2 without 232", NO232)):
    r = crossed_boot_pooled(S("DS2", "wang_strict")[m].astype(float), S("DS2", "wang_original")[m].astype(float), seed=36)
    WCI.loc[len(WCI)] = {"Wang 2020": f"{lab}, strict minus original", "pooled S-F1 (mean of 20 seeds)": r["diff"], "low": r["ci_low"], "high": r["ci_high"]}
WCI.to_csv(OUT / "36_wang_confidence_intervals.csv", index=False); display(WCI.round(3))
k = NO232[HAS["DS2"]]
t = crossed_t(F("DS2", "wang_strict")[k], F("DS2", "wang_original")[k])
print(f"Per-record S-F1 without 232, strict minus original (crossed t-test): {t['diff']:+.3f} [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}], p = {t['p']:.3f}")
pd.DataFrame([{"set": "DS2 without 232", **t}]).to_csv(OUT / "36_protocol_effect_without_232.csv", index=False)
""")

md("""
### 8.4 Mixed models with Wang (as notebook 32, section 5)
Logistic model with one random effect per record and method. Detection: records with S beats. False alarms: all records.
Paper's models (CNN of notebook 27), Wang = 20-seed ensemble. Holm over the 10 pairs within each outcome and database;
the old pairs must agree with notebook 32 ("methods, CNN of nb27").
""")
code("""
def outcome(c, which):
    nS, n = c[:, 1, [0, 2]].sum(1), c[:, :, [0, 2]].sum((1, 2))
    return (c[:, 1, 0], nS) if which == "detection" else (c[:, 1, 1], n - nS)

def mixed(db, pairs, names, mask=None, **info):
    mask = slice(None) if mask is None else mask
    out = []
    for w in ("detection", "false alarms"):
        jobs = []
        for a, b in pairs:
            (ka, na), (kb, nb) = outcome(CNT[db, names[a]][:, 0], w), outcome(CNT[db, names[b]][:, 0], w)
            jobs.append((ka[mask], kb[mask], np.maximum(na, nb)[mask]))
        r = Parallel(n_jobs=4)(delayed(glmm.paired_test)(*j) for j in jobs)
        t = pd.DataFrame([{**info, "outcome": w, "A": a, "B": b, **x} for (a, b), x in zip(pairs, r)])
        t["p_holm"] = holm(t["p"].to_numpy()); out.append(t)
    return pd.concat(out, ignore_index=True)

GL5 = pd.concat([mixed(db, P10, OLD, set=db, family="10 pairs") for db in RECS] +
                [mixed("DS2", [("Wang strict", "Wang original")], {"Wang strict": "wang ens strict", "Wang original": "wang ens original"}, m, set=lab, family="Wang protocol")
                 for lab, m in (("DS2", None), ("DS2 without 232", NO232))], ignore_index=True)
GL5.to_csv(OUT / "36_mixed_model.csv", index=False)
ref = pd.read_csv(RES / "2026-12-25_referee2_32" / "32_mixed_model.csv").query("family == 'methods, CNN of nb27'").replace({"Mondéjar strict": "Mondéjar", "Saenz strict": "Saenz", "Zhang strict": "Zhang-style", "CNN (nb27)": "CNN"})
chk = GL5.merge(ref, on=["set", "outcome", "A", "B"], suffixes=("", "_32"))
dd = (chk["log_or"] - chk["log_or_32"]).abs()
assert len(chk) == 24 and dd[chk["set"] == "DS2"].max() < 1e-3 and dd.max() < 0.005, "old pairs differ from notebook 32"
print(f"PASS: the 12 old DS2 rows equal notebook 32; SVDB within {dd[chk['set'] == 'SVDB'].max():.4f} in log OR "
      "(notebook 32 scored all SVDB beats, here the 184,388 that every method covers, as notebooks 34 and 35).")
display(GL5[["set", "family", "outcome", "A", "B", "records", "rate_A", "rate_B", "or", "or_lo", "or_hi", "p", "p_holm"]].round(3))
""")

md("""
### 8.5 INCART per patient with Wang (as notebook 35, section 9)
19 of 32 patients have S beats. Paper's models of notebook 27; Wang = 20-seed ensemble. Exact Wilcoxon, Holm over 10 pairs.
""")
code("""
I = pd.read_parquet(R27 / "27_predictions_INCART.parquet")
IC = {}
for m, k in zip(M5[1:], ("Mondejar", "Saenz", "Zhang", "Ours")):
    g = I[I["method"].astype(str) == k]
    IC[m] = counts(g["pred"].astype(str).map(CODE).fillna(9).to_numpy(int), g["label"].astype(str).map(CODE).to_numpy(), g["patient"].astype(str).map({p: i for i, p in enumerate(IPAT)}).to_numpy(int), len(IPAT))[:, 1]
IC["Wang"] = counts(ip["pred_Wang"].to_numpy(), ip["y"].to_numpy(), ipi, len(IPAT))[:, 1]
for m, v in {"CNN": .435, "Mondéjar": .202, "Saenz": .208, "Zhang-style": .093}.items():
    assert abs(pooled_f1(IC[m].sum(0)) - v) < 6e-4, m
hrs = I[I["method"].astype(str) == "Ours"].groupby(I["patient"].astype(str))["record"].nunique().loc[IPAT].to_numpy() * HOURS
nI = IC["CNN"][:, [0, 2]].sum(1); hI = nI > 0
rows = []
for lab, keep in (("all patients", np.ones(len(IPAT), bool)), ("without P15", no15), (">= 8 S beats", nI >= 8)):
    for a, b in P10:
        for o in ("S-F1", "detection", "false alarms"):
            if o == "false alarms":
                if lab == ">= 8 S beats":
                    continue
                d = (np.log1p(IC[a][:, 1] / hrs) - np.log1p(IC[b][:, 1] / hrs))[keep]
            else:
                f = pooled_f1 if o == "S-F1" else (lambda c: c[..., 0] / np.maximum(c[..., [0, 2]].sum(-1), 1))
                d = f(IC[a][keep & hI]) - f(IC[b][keep & hI])
            rows.append({"set": lab, "outcome": o, "A": a, "B": b, "patients": len(d), "A higher": int((d > 1e-12).sum()), "B higher": int((d < -1e-12).sum()),
                         "diff": np.exp(d.mean()) if o == "false alarms" else d.mean(), "p Wilcoxon": signed_rank(d)})
INC5 = pd.DataFrame(rows)
INC5["Holm, 10 pairs"] = INC5.groupby(["set", "outcome"])["p Wilcoxon"].transform(lambda p: holm(p.to_numpy()))
INC5.to_csv(OUT / "36_incart_patients_wilcoxon.csv", index=False)
print("Wang ensemble on INCART: pooled S-F1", round(float(pooled_f1(IC["Wang"].sum(0))), 3), "| without P15", round(float(pooled_f1(IC["Wang"][no15].sum(0))), 3))
display(INC5[INC5["A"] == "Wang"].round(3))
print("Pairs with Holm p < 0.05:", INC5.groupby(["set", "outcome"])["Holm, 10 pairs"].apply(lambda p: int((p < .05).sum())).to_dict())
""")

md("""
### 8.6 Data and drafts of the three figures that still showed four methods
1. **Figure 5, two estimates** (notebook 29, section 6): Wang rows added. Pooled difference with the record bootstrap of notebook 25;
   per-record Hodges–Lehmann estimate with the exact signed-rank interval. Holm over the protocol family (now 4) and the method
   family of notebook 29 (10 pairs with XGBoost, now 14). Wang = 20-seed ensembles; the other models are notebook 29's.
2. **Seed spread** (notebook 33): Wang's 20 seeds per protocol beside Zhang-style and our CNN.
3. **INCART leave one patient out** (notebook 27): Wang as mean over its 20 seeds.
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
C29 = {name: T.counts_from_preds(pd.DataFrame({"record": S29["record"], "label": S29["label"], "pred": S29[col].astype(str)}))
       for name, col in (("Mondéjar strict", "pred_Mondejar_strict"), ("Saenz strict", "pred_Saenz_strict"), ("Zhang strict", "pred_Zhang_strict"), ("CNN", "pred_CNN"),
                           ("Mondéjar original", "pred_Mondejar_original"), ("Saenz original", "pred_Saenz_original"), ("Zhang original", "pred_Zhang_original"))}
inv = {v: k for k, v in CODE.items()}
for arm, name in (("strict", "Wang strict"), ("original", "Wang original")):
    C29[name] = T.counts_from_preds(pd.DataFrame({"record": d2["record"], "label": d2["y"].map(inv), "pred": pd.Series(ENS[arm].argmax(1)).map(inv)}))
PT = T.PairedTester(len(DS2))
SETS29 = {"full": np.ones(len(DS2), bool), "no 232": NO232}
T29 = pd.read_csv(R29 / "29_tests_S_F1.csv")
# check: the tester reproduces notebook 29 (Zhang strict vs CNN, full DS2)
r = [x for x in PT.test(C29["Zhang strict"], C29["CNN"], SETS29["full"]) if x["metric"] == "S_F1"][0]
ref = T29.query("family == 'methods' and set == 'full' and A == 'Zhang strict' and B == 'CNN'").iloc[0]
assert abs(r["delta"] - ref["delta"]) < 1e-9 and abs(r["ci_low"] - ref["ci_low"]) < 1e-9 and abs(r["p_wilcoxon"] - ref["p_wilcoxon"]) < 1e-9
print("PASS: the paired tester reproduces notebook 29.")
new = []
for s, m in SETS29.items():
    for fam, a, b in [("protocol", "Wang strict", "Wang original")] + [("methods", "Wang strict", x) for x in ("Mondéjar strict", "Saenz strict", "Zhang strict", "CNN")]:
        r = [x for x in PT.test(C29[a], C29[b], m, a, b) if x["metric"] == "S_F1"][0]
        new.append({"family": fam, "set": s, **r})
NEW29 = pd.DataFrame(new)
ALL29 = pd.concat([T29[T29["set"].isin(["full", "no 232"])], NEW29], ignore_index=True)
ALL29["p_wilcoxon_holm_with_wang"] = ALL29.groupby(["family", "set"])["p_wilcoxon"].transform(lambda p: holm(p.to_numpy()))
rows = []
for r in ALL29[ALL29["B"] != "XGBoost"].itertuples():
    fa, fb = T.f1_from(C29[r.A])[:, 1], T.f1_from(C29[r.B])[:, 1]
    d = (fa - fb)[SETS29[r.set]]
    hl, lo, hi = hodges_lehmann(d[np.isfinite(d)])
    rows.append({"family": r.family, "set": r.set, "A": r.A, "B": r.B, "pooled": r.delta, "pooled_lo": r.ci_low, "pooled_hi": r.ci_high,
                 "per_record": hl, "rec_lo": lo, "rec_hi": hi, "records": f"{r.records_A_better}/{r.records_B_better}", "p_wilcoxon": r.p_wilcoxon,
                 "p_holm (notebook 29)": getattr(r, "p_wilcoxon_holm"), "p_holm with Wang": r.p_wilcoxon_holm_with_wang})
FIG5 = pd.DataFrame(rows); FIG5.to_csv(OUT / "36_fig5_data_with_wang.csv", index=False)
old5 = pd.read_csv(R29 / "29_fig5_data.csv")
chk = FIG5.merge(old5, on=["family", "set", "A", "B"], suffixes=("", "_29"))
assert len(chk) == 18 and np.allclose(chk["per_record"], chk["per_record_29"]) and np.allclose(chk["pooled_lo"], chk["pooled_lo_29"])
print("PASS: the 18 old rows of Figure 5 equal notebook 29.")
display(FIG5.round(3))
""")
code("""
PROTO = [("Mondéjar strict", "Mondéjar original"), ("Saenz strict", "Saenz original"), ("Zhang strict", "Zhang original"), ("Wang strict", "Wang original")]
PAIRS14 = [(a, b) for a, b in zip(FIG5.query("family == 'methods' and set == 'full'")["A"], FIG5.query("family == 'methods' and set == 'full'")["B"])]
order = PROTO + PAIRS14
lab = lambda s: s.replace("Zhang", "Zhang-style").replace("Wang", "Wang*")
fig, axes = plt.subplots(1, 2, figsize=(7.6, 6.4), sharey=True)
for ax, (c, lo, hi), title in ((axes[0], ("pooled", "pooled_lo", "pooled_hi"), "Pooled S-F1\\n(large records dominate)"),
                               (axes[1], ("per_record", "rec_lo", "rec_hi"), "Per-record S-F1\\n(each record counts once)")):
    for s, col, mk, dy in (("full", "#1f6fd1", "o", 0.17), ("no 232", "#e8692a", "D", -0.17)):
        t = FIG5[FIG5["set"] == s].set_index(["A", "B"]).loc[order]
        y = np.arange(len(order))[::-1] + dy
        ax.hlines(y, t[lo], t[hi], color=col, lw=1.8)
        filled = (t["p_holm with Wang"] < 0.05).to_numpy() if c == "per_record" else np.zeros(len(t), bool)
        for f in (True, False):
            ax.scatter(t[c][filled == f], y[filled == f], s=34, marker=mk, facecolor=col if f else "white", edgecolor=col, lw=1.5, zorder=3)
    ax.axvline(0, color="0.35", lw=0.9); ax.axhline(len(PAIRS14) - 0.5, color="0.6", lw=0.7, ls="--")
    ax.set_title(title, fontsize=9.5); ax.set_xlabel("difference in S-F1 (A − B)", fontsize=9)
    ax.grid(axis="x", color="0.9", lw=0.7); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0, labelsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
axes[0].set_yticks(np.arange(len(order))[::-1], [f"{lab(a)} − {lab(b)}" for a, b in order], fontsize=8)
H = lambda **k: plt.Line2D([], [], ls="", markersize=6, markeredgewidth=1.5, **k)
fig.legend(handles=[H(marker="o", markerfacecolor="white", markeredgecolor="#1f6fd1", label="full DS2"), H(marker="D", markerfacecolor="white", markeredgecolor="#e8692a", label="without record 232"),
                    H(marker="o", markerfacecolor="0.25", markeredgecolor="0.25", label="filled: significant (Wilcoxon, Holm)")], loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.text(.99, -.02, "*Wang 2020, added after a review: 20-seed ensemble.", ha="right", fontsize=7.5, color="0.4")
fig.tight_layout(rect=(0, 0.05, 1, 1))
for e in ("pdf", "png"):
    fig.savefig(OUT / f"36_fig5_two_estimates_with_wang.{e}", dpi=300, bbox_inches="tight")
plt.show()
""")
code("""
# seed spread: per-seed pooled S-F1 (full DS2, without 232) and per-record median and range over seeds
ARMS_SP = {"Zhang-style, original": "zhang_original", "Zhang-style, strict": "zhang_strict", "Our CNN": "cnn", "Wang 2020*, original": "wang_original", "Wang 2020*, strict": "wang_strict"}
rows, rrows = [], []
nS = S("DS2", "cnn")[:, 0, [0, 2]].sum(1)
for lab, a in ARMS_SP.items():
    C = S("DS2", a)
    for sub, m in (("Full DS2", slice(None)), ("Without record 232", NO232)):
        for s, v in enumerate(pooled_f1(C[m].sum(0)), 1):
            rows.append({"model": lab, "subset": sub, "seed": s, "pooled S-F1": v})
    f = pooled_f1(C)
    for i in np.flatnonzero(HAS["DS2"]):
        rrows.append({"model": lab, "record": DS2[i], "S beats": int(nS[i]), "median": np.median(f[i]), "min": f[i].min(), "max": f[i].max()})
SP = pd.DataFrame(rows); SPR = pd.DataFrame(rrows)
SP.to_csv(OUT / "36_seed_spread_pooled.csv", index=False); SPR.to_csv(OUT / "36_seed_spread_records.csv", index=False)
chk = SP[SP["model"].str.startswith(("Zhang", "Our"))].groupby(["model", "subset"])["pooled S-F1"].median()
display(chk.round(3))
CS = {"Zhang-style, original": "#257de0", "Zhang-style, strict": "#ef6c2f", "Our CNN": "#12b886", "Wang 2020*, original": "#8d6cd9", "Wang 2020*, strict": "#c2255c"}
fig, ax = plt.subplots(1, 2, figsize=(9.5, 8.2), gridspec_kw={"width_ratios": [1, 1.5]}, constrained_layout=True)
x = ax[0]
for g, sub in enumerate(("Full DS2", "Without record 232")):
    for j, (lab, col) in enumerate(CS.items()):
        v = SP.query("model == @lab and subset == @sub")["pooled S-F1"].to_numpy(); c = g * 6 + j
        x.scatter(c + np.random.default_rng(c).uniform(-.25, .25, len(v)), v, s=22, color=col, edgecolor="white", lw=.5, zorder=3)
        x.hlines(np.median(v), c - .35, c + .35, color=INK, lw=2.5, zorder=4)
x.set_xticks([2, 8], ["Full DS2", "Without\\nrecord 232"]); x.set_ylim(0, 1); x.set_ylabel("Pooled S-F1, one dot per seed", color=INK2)
x.set_title("(a) Pooled score", loc="left", fontsize=11); x.grid(axis="y", color="#e6e6e6")
x = ax[1]
recs = SPR.drop_duplicates("record").sort_values("S beats", ascending=False)["record"].tolist()
for i, r in enumerate(recs):
    for j, (lab, col) in enumerate(CS.items()):
        t = SPR.query("model == @lab and record == @r").iloc[0]; y = len(recs) - i - 1 + (2 - j) * .16
        x.hlines(y, t["min"], t["max"], color=col, alpha=.55, lw=2); x.scatter(t["median"], y, s=24, color=col, edgecolor="white", lw=.6, zorder=3)
x.set_yticks(range(len(recs))[::-1], [f"{r} ({int(SPR.query('record == @r')['S beats'].iloc[0]):,})" for r in recs]); x.set_xlim(-.02, 1.02)
x.set_xlabel("S-F1 in the record: median and range over seeds", color=INK2); x.set_ylabel("Record (number of S beats)", color=INK2)
x.set_title("(b) Each record", loc="left", fontsize=11); x.grid(axis="x", color="#e6e6e6")
for a in ax: a.spines[["top", "right"]].set_visible(False); a.tick_params(length=0, colors=INK2)
fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=c, label=l) for l, c in CS.items()], loc="outside lower center", ncols=5, frameon=False, fontsize=8.5)
for e in ("pdf", "png"):
    fig.savefig(OUT / f"36_seed_spread_with_wang.{e}", dpi=300, bbox_inches="tight")
plt.show()
""")
code("""
# INCART leave one patient out: notebook 27's models, and Wang (each seed, then the mean over seeds)
L27 = pd.read_csv(R27 / "27_leave_one_patient_out_S_F1.csv")
tot = CI_INC.sum(0)                                                      # (seeds, 3) for Wang
full_w = pooled_f1(tot)
rows = []
for i, p in enumerate(IPAT):
    rest = tot - CI_INC[i]
    rows.append({"method": "Wang", "dropped": p, "S_beats_dropped": int(CI_INC[i, 0, [0, 2]].sum()), "S_F1_full": full_w.mean(), "S_F1": np.nanmean(pooled_f1(rest)),
                 "S_F1 seed min": np.nanmin(pooled_f1(rest)), "S_F1 seed max": np.nanmax(pooled_f1(rest))})
LW = pd.DataFrame(rows); LW["delta"] = LW["S_F1"] - LW["S_F1_full"]; LW["S_share_dropped"] = LW["S_beats_dropped"] / LW["S_beats_dropped"].sum()
LOPO5 = pd.concat([L27, LW], ignore_index=True); LOPO5.to_csv(OUT / "36_incart_leave_one_patient_out_with_wang.csv", index=False)
print(LW.loc[LW["delta"].abs().idxmax(), ["dropped", "S_F1_full", "S_F1", "delta"]].to_dict(), "| largest other |change|:",
      round(LW[LW["dropped"] != "P15"]["delta"].abs().max(), 3))
NAMES = {"Ours": "Ours, CNN + causal RR", "Wang": "Wang 2020* (strict, mean of 20 seeds)", "Mondejar": "Mondéjar-Guerra 2019 (strict)", "Saenz": "Saenz-Cogollo 2020 (strict)", "Zhang": "Zhang-style (strict)"}
fig, x = plt.subplots(figsize=(6.8, 4.3))
for i, m in enumerate(NAMES):
    t = LOPO5[LOPO5["method"] == m]; y = len(NAMES) - 1 - i
    o = t[t["dropped"] != "P15"]; p15 = t[t["dropped"] == "P15"].iloc[0]
    x.scatter(o["S_F1"], y + np.random.default_rng(i).uniform(-.12, .12, len(o)), s=14, color="0.55", zorder=2)
    x.vlines(t["S_F1_full"].iloc[0], y - .3, y + .3, color="k", lw=2.5, zorder=3)
    x.annotate("", (p15["S_F1"], y), (t["S_F1_full"].iloc[0], y), arrowprops=dict(arrowstyle="->", color="#e8964a", lw=1.2))
    x.scatter(p15["S_F1"], y, marker="D", s=70, color="#d35400", edgecolor="k", lw=.6, zorder=4)
x.set_yticks(range(len(NAMES))[::-1], list(NAMES.values()), fontsize=9); x.set_xlim(0, 1); x.grid(axis="x", color="0.9")
x.set_xlabel("Pooled S-F1 on INCART (trained on MIT-BIH DS1, no retraining)", fontsize=9)
x.legend(handles=[plt.Line2D([], [], ls="", marker="o", color="0.55", label="any other patient removed"), plt.Line2D([], [], color="k", lw=2.5, label="all 32 patients"),
                  plt.Line2D([], [], ls="", marker="D", color="#d35400", markeredgecolor="k", label="P15 removed (57% of S beats)")], loc="lower right", fontsize=8)
fig.text(.99, -.01, "*Added after a review.", ha="right", fontsize=7.5, color="0.4")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(OUT / f"36_incart_leave_one_patient_out_with_wang.{e}", dpi=300, bbox_inches="tight")
plt.show()
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "36_wang_reproduction.ipynb")
print("written")
