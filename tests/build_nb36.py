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

cols, Pst = {}, []
for s in WR.SEEDS:
    for arm in ARMS:
        z = np.load(RUNS / "runs" / (WR.name(("main", arm, s, None)) + ".npz"))
        assert (z["te"] == np.flatnonzero(te)).all()
        cols[f"wang_{arm}_s{s:02d}_pred"] = z["P"].argmax(1).astype(np.int8)
        for k, c in enumerate("SVF", 1):
            cols[f"wang_{arm}_s{s:02d}_{c}"] = z["P"][:, k].round(5)
        if arm == "strict":
            Pst.append(z["P"])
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
            cols[f"wang_{k}_{c}"] = z[k][:, j].round(5)
    P = np.mean([z[f"strict_s{s:02d}"] for s in WR.SEEDS], 0)
    cols["pred_Wang"], cols["pS_Wang"] = P.argmax(1).astype(np.int8), P[:, 1].round(5)
    PRED[db] = frame(Dx, cols)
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
         "strict": "+ causal RR" + ("" if "step2" in ARMS else ", loss chosen on DS1 = focal (no change)") if "step2" not in ARMS else "+ loss chosen on DS1 (cross-entropy)"}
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

# DS2 pooled S-F1 without record 232, mean over seeds, on the common beats
i232 = DS2.index("232"); k232 = np.flatnonzero(F5["DS2", "has"])
print("DS2 without 232 (pooled, mean over seeds) — Wang strict:",
      round(float(np.mean(SEEDTAB.query("arm == 'strict' and subset == 'DS2 without 232'")["S_F1"])), 3))
""")
code("""
INK, INK2, BLUE, GREY = "#191919", "#666666", "#257de0", "#b5b5b5"
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
x = ax[0]
for j, a in enumerate(["original", "strict"]):
    v = SEEDTAB.query("arm == @a and subset == 'DS2'")["S_F1"].to_numpy()
    x.scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-.12, .12, len(v)), v, s=16, color=BLUE, alpha=.8, lw=0)
x.axhline(REPORTED["S_F1"], color=INK2, ls="--", lw=1); x.text(1.45, REPORTED["S_F1"], "reported", va="center", fontsize=8, color=INK2)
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

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "36_wang_reproduction.ipynb")
print("written")
