"""Builds notebooks/16_record213_f_diagnosis.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))
HERE = Path(__file__).resolve().parent

md(r"""
# 16 — Why does patient adaptation not fix F beats in record 213?

**Background.** In notebook 15 (DS1→DS2), 200 labeled beats of each DS2 record raised S-F1 0.21 → 0.71 but left F-F1 ≈ 0. DS2's F beats are almost all in record 213 (362 of 388). Notebook 13's per-patient file shows the same thing under LOSO: F-F1 on 213 stayed at 0.32–0.37 for every k, while 208 went 0.02 → 0.93. So the problem is record 213, not the split.

**Hypotheses, each with one test (fixed before any result).**

| # | Hypothesis | Test (section) |
|---|---|---|
| H1 | 213's first 200 beats hold few or no F beats, so adaptation can only teach its N and V beats | Count F per window and plot where F beats fall in time (4) |
| H2 | The F labels of 213 would fix it if the window contained them | Same k, but the window starts at 213's **first F beat** (label-guided, an upper bound, not deployable) (6) |
| H3 | The training set matters: DS1 (22 records) vs all 43 subjects except 213 (LOSO) | Every arm with both training sets (6) |
| H4 | The model ranks F correctly but the argmax decision misses it (a threshold problem, as S in notebook 14) | F-AUROC / F-AP within 213 and the F1 at the best F threshold for 213 (oracle) (7) |
| H5 | 213's F beats look like its V beats (they span N to V morphology), so F is confused with V more than with N | Where 213's F beats go (N / S / V) in each arm (7) |

**Design.** Model `M3_XGB` with patient-relative features (notebook 13 `norm_add_w20`, weight ×20), same hyperparameters, temperature and V threshold rule as notebooks 06/13/15. T and τ come from 5-fold inner CV over the **training subjects only** (separately for each training set). Every arm is scored on the **same 213 test beats**: everything after both adaptation windows plus a 10-beat gap.

**How to run.** `MODE = "quick"` (seed 42, k = 0/200, about 3 min on an M3), then `MODE = "full"` (seeds 42/123/2026, k = 0/25/50/100/200, about 15 min). Fits are cached.
""")

md("## 1. Settings")
code(r"""
from pathlib import Path

# ===================== USER SETTINGS =====================
MODE = "quick"            # "quick" (seed 42, k = 0/200) or "full" (3 seeds, k = 0/25/50/100/200)
FEATURE_FILE = None       # None = search. Or e.g. Path("v6/mitdb_features_v6.pkl") or Path("artifacts/v6")
N_JOBS = -1
# =========================================================

import os, sys, json, time, hashlib, warnings
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, scipy
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    display
except NameError:
    display = print

assert MODE in {"quick", "full"}

# ---- fixed design ----
TARGET = "213"
MODEL = "M3_XGB"
SEEDS = [42] if MODE == "quick" else [42, 123, 2026]
INNER_OOF_SEED = 42
K_GRID = [0, 200] if MODE == "quick" else [0, 25, 50, 100, 200]
CALIB_WINDOW = 200        # patient-relative statistics: first 200 beats (label-free), as notebooks 13 and 15
GAP_BEATS = 10
UPWEIGHT = 20
WINDOWS = {"first": "first 200 beats (deployable)", "first_F": "200 beats from the first F beat (label-guided upper bound)"}

# ---- notebook 06 settings (copied; must stay identical) ----
N_INNER_FOLDS = 5
INNER_SPLIT_SEED = 20261121
CLASS_WEIGHT_MODE = "balanced"
CLASS_NAMES = ["N", "S", "V", "F"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}
V_IDX, F_IDX = CLASS_INDEX["V"], CLASS_INDEX["F"]
TEMPERATURE_BOUNDS = (0.05, 20.0)
THRESHOLD_GRID = np.round(np.arange(0.02, 0.9801, 0.01), 2)
HYPERPARAMETERS = {
    "rf": {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 2},
    "xgb": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8,
            "colsample_bytree": 0.8, "reg_lambda": 2.0, "min_child_weight": 2},
    "lr": {"C": 1.0, "max_iter": 500},
}
MODEL_SPECS = {"M3_XGB": {"kind": "xgb", "features": "all"}}

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122", "124", "201", "203",
       "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210", "212", "213", "214",
       "219", "221", "222", "228", "231", "232", "233", "234"]

REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir() and (p / "results").is_dir()), Path.cwd())
try:
    sys.path.insert(0, str(REPO_ROOT))
    from src import config as _cfg
    assert [str(r) for r in _cfg.DS1] == DS1 and [str(r) for r in _cfg.DS2] == DS2
except ImportError:
    pass
print("Repo root:", REPO_ROOT.resolve(), "| mode:", MODE, "| seeds:", SEEDS, "| k:", K_GRID)
print("xgboost", __import__("xgboost").__version__, "| sklearn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
""")

# ---------------------------------------------------------------- loader (same as notebook 13)
LOADER = (HERE / "build_nb13.py").read_text()
exec(LOADER[LOADER.index('md("""\n## 2. Load the v6 feature table'):LOADER.index('md("""\n## 3. Time order')])

md(r"""
## 3. Record 213, training sets and patient-relative features

* **DS1**: the 22 DS1 records (notebook 15 setting).
* **LOSO-42**: every subject except 213 (notebook 13 setting). It adds the other 21 DS2 records, 32 more F beats among them.
* Patient-relative features per record from its first 200 beats (label-free), as in notebook 15. For 213 this is the same in both training sets.
""")
code(r"""
def rows_of(rec):
    r = np.flatnonzero(RECORD == rec)
    r = r[np.argsort(SAMPLE[r], kind="stable")]
    assert np.all(np.diff(SAMPLE[r]) > 0)
    return r

REC_ROWS = {r: rows_of(r) for r in np.unique(RECORD)}
assert TARGET in REC_ROWS and set(GROUPS[REC_ROWS[TARGET]]) == {TARGET}, "213 must be its own subject"
TROWS = REC_ROWS[TARGET]
n_F = int((Y[TROWS] == "F").sum())
print(f"Record {TARGET}: {len(TROWS):,} beats, classes {pd.Series(Y[TROWS]).value_counts().reindex(CLASS_NAMES).fillna(0).astype(int).to_dict()}")
if not IS_SYNTHETIC:
    assert abs(n_F - 362) <= 5, f"213 should hold about 362 F beats, found {n_F}"

TRAIN_SETS = {"DS1": np.flatnonzero(np.isin(RECORD, DS1)),
              "LOSO-42": np.flatnonzero(GROUPS != TARGET)}
for name, idx in TRAIN_SETS.items():
    assert not np.isin(idx, TROWS).any()
    print(f"{name:>8}: {len(np.unique(GROUPS[idx]))} subjects, {len(idx):,} beats, F beats {int((Y[idx] == 'F').sum())}")

REL_SCALE_COLS = MORPH_COLUMNS
REL_RATIO_COLS = ["rr_previous", "rr_next", "rr_median_previous_10"]
REL_COLUMNS = [f"rel_{c}" for c in REL_SCALE_COLS + REL_RATIO_COLS]
X_REL = np.full((len(Y), len(REL_COLUMNS)), np.nan, dtype=np.float32)
si = [FEATURE_COLUMNS.index(c) for c in REL_SCALE_COLS]
ri = [FEATURE_COLUMNS.index(c) for c in REL_RATIO_COLS]
for r, rows in REC_ROWS.items():
    win = X_ALL[rows[:CALIB_WINDOW]].astype(np.float64)
    med = np.nanmedian(win, axis=0)
    iqr = np.nanpercentile(win, 75, axis=0) - np.nanpercentile(win, 25, axis=0)
    iqr = np.where(np.isfinite(iqr) & (iqr > 1e-9), iqr, 1.0)
    Xr = X_ALL[rows].astype(np.float64)
    X_REL[rows] = np.hstack([(Xr[:, si] - med[si]) / iqr[si],
                             Xr[:, ri] / np.where(np.abs(med[ri]) > 1e-9, med[ri], np.nan)]).astype(np.float32)
X_NORM = np.hstack([X_ALL, X_REL])
COLS = {"raw": (X_ALL, np.arange(len(FEATURE_COLUMNS))),
        "norm": (X_NORM, np.arange(len(FEATURE_COLUMNS) + len(REL_COLUMNS)))}
""")

md(r"""
## 4. H1: where are 213's F beats in time?

The deployable window is the first 200 beats. The label-guided window starts at the first F beat. The test segment starts after **both** windows plus the gap, so every arm is scored on the same beats.
""")
code(r"""
pos_F = np.flatnonzero(Y[TROWS] == "F")
f0 = int(pos_F[0])
WIN = {"first": TROWS[:CALIB_WINDOW], "first_F": TROWS[f0:f0 + CALIB_WINDOW]}
test_start = max(CALIB_WINDOW, f0 + CALIB_WINDOW) + GAP_BEATS
TEST = TROWS[test_start:]
assert len(TEST) > 300 and all(not np.isin(TEST, w).any() for w in WIN.values())

win_rows = []
for name, w in WIN.items():
    vc = pd.Series(Y[w]).value_counts()
    win_rows.append({"window": name, "beats": f"{int(np.flatnonzero(np.isin(TROWS, w))[0])}-{int(np.flatnonzero(np.isin(TROWS, w))[-1])}",
                     **{c: int(vc.get(c, 0)) for c in CLASS_NAMES},
                     **{f"F_in_first_{k}": int((Y[w[:k]] == "F").sum()) for k in K_GRID if k > 0}})
WIN_TABLE = pd.DataFrame(win_rows)
print(f"First F beat of {TARGET} is beat #{f0} (about {SAMPLE[TROWS[f0]] / 360 / 60:.1f} min into the record).")
display(WIN_TABLE)
print(f"Test segment: beats {test_start}-{len(TROWS) - 1}, classes {pd.Series(Y[TEST]).value_counts().reindex(CLASS_NAMES).fillna(0).astype(int).to_dict()}")
print("H1 (no F in the deployable window):", "SUPPORTED" if WIN_TABLE.loc[0, "F"] == 0 else f"NOT supported ({WIN_TABLE.loc[0, 'F']} F beats in it)")

OUT_DIR = REPO_ROOT / "results" / (f"{date.today().isoformat()}_record213_f_16" + ("" if MODE == "full" else "_quick"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
WIN_TABLE.to_csv(OUT_DIR / "16_windows.csv", index=False)

t_min = SAMPLE[TROWS] / 360 / 60
fig, ax = plt.subplots(figsize=(12, 2.4))
for c, col in [("N", "#bbbbbb"), ("S", "#257de0"), ("V", "#f47230"), ("F", "#d63031")]:
    m = Y[TROWS] == c
    ax.scatter(t_min[m], np.full(m.sum(), CLASS_NAMES.index(c)), s=4, color=col, label=c)
for name, w, col in [("first 200", WIN["first"], "#00b894"), ("from first F", WIN["first_F"], "#6c5ce7")]:
    ax.axvspan(SAMPLE[w[0]] / 21600, SAMPLE[w[-1]] / 21600, color=col, alpha=0.18, label=f"window: {name}")
ax.axvline(SAMPLE[TEST[0]] / 21600, color="k", ls="--", lw=1, label="test starts")
ax.set_yticks(range(4), CLASS_NAMES); ax.set_xlabel("minutes into record 213")
ax.legend(ncol=7, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.35))
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT_DIR / "16_timeline_213.png", dpi=200, bbox_inches="tight"); plt.show()
""")

md(r"""
## 5. Model code (notebook 06/15, unchanged)
""")
SRC15 = (HERE / "build_nb15.py").read_text()
fn = SRC15[SRC15.index("def softmax_temperature"):SRC15.index("# inner folds over DS1 subjects")]
code(fn + r"""
def inner_assignment(train_idx):
    sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=INNER_SPLIT_SEED)
    a = np.full(len(train_idx), -1, dtype=np.int8)
    for j, (_, va) in enumerate(sgkf.split(np.zeros(len(train_idx)), Y[train_idx], GROUPS[train_idx])):
        a[va] = j
    assert (a >= 0).all()
    return a

def calibrate(train_idx, fset):
    Xm, cols = COLS[fset]
    inner = inner_assignment(train_idx)
    oof = np.zeros((len(train_idx), len(CLASS_NAMES)))
    for j in range(N_INNER_FOLDS):
        tr, va = train_idx[inner != j], train_idx[inner == j]
        assert set(GROUPS[tr]).isdisjoint(set(GROUPS[va]))
        oof[inner == j] = fit_predict("xgb", Xm[tr][:, cols], Y[tr], Xm[va][:, cols], INNER_OOF_SEED)
    logits = to_logits(oof)
    T, _ = fit_temperature(logits, Y_IDX[train_idx].astype(int))
    tau = select_v_threshold(Y[train_idx], softmax_temperature(logits, T)[:, V_IDX])
    return T, tau
""")

md(r"""
## 6. H2 and H3: run every arm (cached)

Arms: training set {DS1, LOSO-42} × window {first, first_F} × k, plus k = 0 with raw features (notebook 15/06 benchmark setting). One fit per seed; probabilities averaged over seeds.
""")
code(r"""
config = {"target": TARGET, "seeds": SEEDS, "k_grid": K_GRID, "upweight": UPWEIGHT, "gap": GAP_BEATS, "calib_window": CALIB_WINDOW,
          "hyperparameters": HYPERPARAMETERS, "inner_split_seed": INNER_SPLIT_SEED, "synthetic": IS_SYNTHETIC, "n_beats": int(len(Y)),
          "test_start": int(test_start)}
CONFIG_ID = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]
CACHE = REPO_ROOT / "artifacts" / "record213_f_16" / f"run_{CONFIG_ID}"
CACHE.mkdir(parents=True, exist_ok=True)
print("Cache:", CACHE.resolve())

CAL = {}
for ts in TRAIN_SETS:
    for fset in ["raw", "norm"]:
        p = CACHE / f"cal_{ts}_{fset}.json"
        if not p.exists():
            T, tau = calibrate(TRAIN_SETS[ts], fset)
            json.dump({"T": T, "tau": tau}, open(p, "w"))
        CAL[(ts, fset)] = json.load(open(p))
        print(f"{ts:>8} {fset:>4}: T = {CAL[(ts, fset)]['T']:.3f}, tau_V = {CAL[(ts, fset)]['tau']:.2f}")

ARMS = [(ts, "raw", "none", 0) for ts in TRAIN_SETS] + [(ts, "norm", "none", 0) for ts in TRAIN_SETS] + \
       [(ts, "norm", w, k) for ts in TRAIN_SETS for w in WINDOWS for k in K_GRID if k > 0]
EVAL_ROWS = TROWS                                         # predict all of 213; score on TEST
PROBS = {}
t0 = time.time()
for arm in ARMS:
    ts, fset, w, k = arm
    p = CACHE / f"{ts}_{fset}_{w}_k{k}.npy"
    if not p.exists():
        Xm, cols = COLS[fset]
        tr = TRAIN_SETS[ts]
        add = WIN[w][:k] if k > 0 else np.array([], dtype=int)
        trk = np.r_[tr, add].astype(int)
        mult = np.r_[np.ones(len(tr)), np.full(len(add), float(UPWEIGHT))]
        assert not np.isin(trk, TEST).any()
        T = CAL[(ts, fset)]["T"]
        ps = [softmax_temperature(to_logits(fit_predict("xgb", Xm[trk][:, cols], Y[trk], Xm[EVAL_ROWS][:, cols], s,
                                                         weight_mult=mult if k > 0 else None)), T) for s in SEEDS]
        np.save(p, np.mean(ps, axis=0).astype(np.float32))
    PROBS[arm] = np.load(p).astype(np.float64)
    print(f"{ts:>8} {fset:>4} {w:>8} k={k:<3} done | {(time.time() - t0) / 60:.1f} min", flush=True)
""")

md(r"""
## 7. Results on the shared 213 test segment (H2–H5)

* `F_F1` = the deployed rule (V threshold, then argmax). `F_AUROC`, `F_AP` = ranking of F vs all other beats of 213 (threshold-free).
* `F_F1_best_thr` = F1 if F were flagged at the single best threshold on P(F) **for this record** (oracle, notebook 14 idea). A large gap from `F_F1` means a decision problem (H4); a low value means the model cannot separate F (lost separability).
* `F→N / F→V / F→S` = where 213's F beats go (H5).
""")
code(r"""
in_test = np.isin(EVAL_ROWS, TEST)
yT = Y_IDX[TEST].astype(int)
isF = yT == F_IDX

def best_thr_f1(score, pos):
    o = np.argsort(-score, kind="stable"); tp = np.cumsum(pos[o]); fp = np.cumsum(~pos[o])
    return float(np.max(2 * tp / (tp + fp + pos.sum())))

rows = []
for arm in ARMS:
    ts, fset, w, k = arm
    p = PROBS[arm][in_test]
    pred = apply_v_threshold(p, CAL[(ts, fset)]["tau"])
    tp = int((isF & (pred == F_IDX)).sum()); fp = int((~isF & (pred == F_IDX)).sum()); fn = int(isF.sum()) - tp
    v_tp = int(((yT == V_IDX) & (pred == V_IDX)).sum()); v_fp = int(((yT != V_IDX) & (pred == V_IDX)).sum()); v_fn = int((yT == V_IDX).sum()) - v_tp
    rows.append({"train": ts, "features": fset, "window": w, "k": k,
                 "F_labels_used": int((Y[WIN[w][:k]] == "F").sum()) if k > 0 else 0,
                 "F_F1": 2 * tp / max(2 * tp + fp + fn, 1), "F_Se": tp / max(tp + fn, 1), "F_+P": tp / (tp + fp) if tp + fp else np.nan,
                 "F_AUROC": roc_auc_score(isF, p[:, F_IDX]) if 0 < isF.sum() < len(isF) else np.nan,
                 "F_AP": average_precision_score(isF, p[:, F_IDX]) if isF.any() else np.nan,
                 "F_F1_best_thr": best_thr_f1(p[:, F_IDX], isF) if isF.any() else np.nan,
                 "V_F1": 2 * v_tp / max(2 * v_tp + v_fp + v_fn, 1),
                 **{f"F→{c}": int((pred[isF] == i).sum()) for c, i in CLASS_INDEX.items()},
                 "false_F": fp})
RES = pd.DataFrame(rows)
RES.to_csv(OUT_DIR / "16_results_213.csv", index=False)
print(f"Test segment of {TARGET}: {len(TEST):,} beats, F {int(isF.sum())}, V {int((yT == V_IDX).sum())}")
display(RES.round(3))
""")

md(r"""
### Verdict per hypothesis (computed, not hand-written)

Fixed rules: a change counts if F-AP moves by ≥ 0.10 (or F-F1 by ≥ 0.10). These are the largest k for each arm.
""")
code(r"""
kmax = max(K_GRID)
g = lambda ts, w, k, m, fset="norm": float(RES[(RES["train"] == ts) & (RES["features"] == fset) & (RES["window"] == w) & (RES["k"] == k)][m].iloc[0])
V = []
for ts in TRAIN_SETS:
    ap = [g(ts, "none", 0, "F_AP"), g(ts, "first", kmax, "F_AP"), g(ts, "first_F", kmax, "F_AP")]
    f1 = [g(ts, "none", 0, "F_F1"), g(ts, "first", kmax, "F_F1"), g(ts, "first_F", kmax, "F_F1")]
    gain = (ap[2] - ap[1] >= 0.10) or (f1[2] - f1[1] >= 0.10)
    V.append({"train": ts, "hypothesis": "H1/H2: F labels in the window are what is missing",
              "evidence": f"F-AP / F-F1: k=0 {ap[0]:.3f} / {f1[0]:.3f} | first-200 k={kmax} {ap[1]:.3f} / {f1[1]:.3f} | from-first-F k={kmax} {ap[2]:.3f} / {f1[2]:.3f}",
              "verdict": "supported" if (gain and WIN_TABLE.loc[0, 'F'] <= 0.1 * WIN_TABLE.loc[1, 'F']) else "not supported"})
for w in ["none", "first", "first_F"]:
    k = 0 if w == "none" else kmax
    a, b = g("DS1", w, k, "F_AP"), g("LOSO-42", w, k, "F_AP")
    c, d = g("DS1", w, k, "F_F1"), g("LOSO-42", w, k, "F_F1")
    V.append({"train": "both", "hypothesis": f"H3: training set (window {w}, k={k})",
              "evidence": f"F-AP DS1 {a:.3f} vs LOSO-42 {b:.3f}; F-F1 {c:.3f} vs {d:.3f}",
              "verdict": "matters" if (abs(a - b) >= 0.10 or abs(c - d) >= 0.10) else "small effect"})
for ts in TRAIN_SETS:
    for w in ["first", "first_F"]:
        f1d, f1b = g(ts, w, kmax, "F_F1"), g(ts, w, kmax, "F_F1_best_thr")
        V.append({"train": ts, "hypothesis": f"H4: decision rule, window {w}",
                  "evidence": f"F-F1 deployed {f1d:.3f} vs best threshold {f1b:.3f}",
                  "verdict": "threshold problem" if f1b - f1d >= 0.10 else ("separability problem" if f1b < 0.5 else "rule is fine")})
    r = RES[(RES["train"] == ts) & (RES["window"] == "first") & (RES["k"] == kmax)].iloc[0]
    V.append({"train": ts, "hypothesis": f"H5: F confused with V more than N (first window, k={kmax})",
              "evidence": f"F→N {r['F→N']}, F→V {r['F→V']}, F→S {r['F→S']}, F→F {r['F→F']}",
              "verdict": "supported" if r["F→V"] > r["F→N"] else "not supported (mostly called N)"})
VERDICT = pd.DataFrame(V)
VERDICT.to_csv(OUT_DIR / "16_verdicts.csv", index=False)
with pd.option_context("display.max_colwidth", 120):
    display(VERDICT)
""")

md(r"""
### Figure: F probability over time in 213

Top: deployable arm (first 200 beats). Bottom: label-guided arm (from the first F beat). Red = true F beats, grey = others. Training set DS1, largest k.
""")
code(r"""
fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
tt = SAMPLE[EVAL_ROWS] / 21600
for ax, w in zip(axes, ["first", "first_F"]):
    p = PROBS[("DS1", "norm", w, max(K_GRID))][:, F_IDX]
    F_all = Y[EVAL_ROWS] == "F"
    ax.scatter(tt[~F_all], p[~F_all], s=3, color="#bbbbbb", label="other beats")
    ax.scatter(tt[F_all], p[F_all], s=5, color="#d63031", label="F beats")
    ax.axvline(SAMPLE[TEST[0]] / 21600, color="k", ls="--", lw=1)
    ax.set_ylabel("P(F)"); ax.set_title(f"DS1 + k = {max(K_GRID)} beats, window: {WINDOWS[w]}", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8); axes[-1].set_xlabel("minutes into record 213 (dashed = test starts)")
fig.tight_layout(); fig.savefig(OUT_DIR / "16_pF_over_time_213.png", dpi=200, bbox_inches="tight"); plt.show()
""")

md("## 8. Save the run record")
code(r"""
summary = {"notebook": "16_record213_f_diagnosis", "mode": MODE, "config_id": CONFIG_ID, "synthetic_data": IS_SYNTHETIC,
           "seeds": SEEDS, "k_grid": K_GRID, "first_F_beat_index": f0, "test_start": int(test_start), "test_beats": int(len(TEST)),
           "test_F": int(isF.sum()), "windows": WIN_TABLE.to_dict(orient="records"), "verdicts": VERDICT.to_dict(orient="records"),
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": __import__("xgboost").__version__},
           "limitations": ["One record (213): a case study, not a general result.",
                           "The first_F window uses labels to choose where to look: an upper bound, not deployable.",
                           "The test segment is shorter than in notebook 15 (it starts after both windows)."]}
json.dump(summary, open(OUT_DIR / "16_run_summary.json", "w"), indent=2, default=str)
print("Saved to:", OUT_DIR.resolve())
r = lambda ts, w, k: RES[(RES["train"] == ts) & (RES["features"] == "norm") & (RES["window"] == w) & (RES["k"] == k)].iloc[0]
a, b, c = r("DS1", "none", 0), r("DS1", "first", max(K_GRID)), r("DS1", "first_F", max(K_GRID))
print("\nEXPERIMENT_LOG line to paste:")
print(f"| {date.today().isoformat()} | 16 record 213 F diagnosis ({MODE}, seeds {SEEDS}) | first F beat #{f0}; F in first 200 beats: {WIN_TABLE.loc[0, 'F']}. "
      f"DS1 F-AP k=0 {a['F_AP']:.3f} -> first-200 k={max(K_GRID)} {b['F_AP']:.3f} -> from-first-F k={max(K_GRID)} {c['F_AP']:.3f} "
      f"(F-F1 {a['F_F1']:.3f} / {b['F_F1']:.3f} / {c['F_F1']:.3f}) | |")
""")

md(r"""
## How to read this

* **H1 + H2 supported** → adaptation fails on 213 because its first minutes contain no F beats. The paper should say: adaptation teaches only the classes seen in the window; F needs labeled F examples from the patient (or an active-learning step that asks for labels on suspicious beats).
* **H2 not supported** (even F labels do not help) → 213's F beats are not separable from its own N/V with these 38 features: a feature problem, not an adaptation problem.
* **H3** tells you whether notebook 13 vs 15 differ because of the training set.
* **H4** "threshold problem" → a per-patient F threshold would help (as for S in notebook 14).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = HERE.parents[0] / "notebooks" / "16_record213_f_diagnosis.ipynb"
nbf.write(nb, out)
print("Wrote", out)
