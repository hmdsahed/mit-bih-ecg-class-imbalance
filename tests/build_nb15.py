"""Builds notebooks/15_ds1_ds2_benchmark.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_version as FV

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(FV.fill(s).strip("\n")))

md(r"""
# 15 — DS1→DS2 benchmark: our pipeline on the standard inter-patient split

**Why.** Our main protocol is LOSO over 43 subjects (notebook 06). Most published work reports the **de Chazal et al. (2004) inter-patient split** instead: train on 22 records (DS1), test once on the other 22 (DS2), paced records excluded, AAMI classes. This notebook runs the **same pipeline** on that split, so our numbers can sit next to published ones.

**Design (fixed before any result).**
* Same features (`FEATURE_VERSION`: `v1` = the 38 features of notebook 06, default; `v2` = RR / patient mean RR, notebook 20), models, hyperparameters, class weights, temperature scaling and tuned V threshold as notebook 06. Temperature and τ come from 5-fold inner CV **over DS1 subjects only**. DS2 labels are never used for any choice.
* Primary result: `M3_XGB`, 3-seed average (notebook 06's "strategy"). Full mode adds the other three 06 models.
* Two feature sets: **raw** (the 06 setting, the comparable benchmark) and **raw + patient-relative** features (notebook 13, label-free: each record's first 200 beats set its own median/IQR).
* Sensitivity check: DS2 without record 202 (202 is the same person as 201, which is in DS1).
* **Patient adaptation on DS2** (notebook 13 setup, `norm_add_w20`): DS1 + the first k labeled beats of the DS2 record (weight ×20). Scored on each record's beats after the first 210, the same beats for every k.
* Context: our LOSO numbers on the same DS2 beats (if notebook 06 outputs are found), and a table of published DS2 results.

**Metrics.** Per class Se (recall), +P (precision), F1; macro-F1 over N, S, V, F; accuracy; AP. 95% CIs by resampling DS2 records (22 records, so CIs are wide).

**How to run.** `MODE = "quick"` first (`M3_XGB`, 1 seed, k = 0/100, about 3–5 min on an M3). Then `MODE = "full"` (4 models × 3 seeds, k = 0/25/50/100/200, about 20–30 min). Fits are cached, so you can stop and resume.
""")

md("## 1. Settings")
code(r"""
from pathlib import Path

# ===================== USER SETTINGS =====================
MODE = "quick"            # "quick" (M3_XGB, 1 seed, k = 0/100) or "full" (4 models x 3 seeds, all k)
FEATURE_FILE = None       # None = search. Or e.g. Path("v6/mitdb_features_v6.pkl") or Path("artifacts/v6")
@@FV_SETTING@@
RESULTS_06_DIR = None     # None = search. Optional: notebook 06 run folder (for the LOSO-on-DS2 comparison)
N_JOBS = -1               # CPU cores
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
from sklearn.metrics import average_precision_score

try:
    display
except NameError:
    display = print

assert MODE in {"quick", "full"}

# ---- fixed design (do not change after seeing results) ----
PRIMARY_MODEL = "M3_XGB"
MODELS = ["M3_XGB"] if MODE == "quick" else ["M1_RF", "M2_LogReg", "M3_XGB", "M4_XGB_morph"]
SEEDS = [42] if MODE == "quick" else [42, 123, 2026]       # notebook 06 seeds; primary = average over seeds
INNER_OOF_SEED = 42                                       # notebook 06: inner OOF built with seed 42 only
FEATURE_SETS = ["raw", "norm"]                            # raw = notebook 06 features; norm = + patient-relative (nb 13)
K_GRID = [0, 100] if MODE == "quick" else [0, 25, 50, 100, 200]
CALIB_WINDOW = 200        # first 200 beats of each record: patient-relative statistics (label-free) and the k labeled beats
GAP_BEATS = 10            # purge gap before the adaptation test segment (rr_next looks 1 beat ahead)
UPWEIGHT = 20             # notebook 13 setting, fixed a priori
ADAPT_SEED = 42
BOOTSTRAP_REPS = 2000 if MODE == "full" else 300
BOOTSTRAP_SEED = 20261208

# ---- notebook 06 settings (copied; must stay identical) ----
N_INNER_FOLDS = 5
INNER_SPLIT_SEED = 20261121
CLASS_WEIGHT_MODE = "balanced"
CLASS_NAMES = ["N", "S", "V", "F"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}
V_IDX = CLASS_INDEX["V"]
TEMPERATURE_BOUNDS = (0.05, 20.0)
THRESHOLD_GRID = np.round(np.arange(0.02, 0.9801, 0.01), 2)
HYPERPARAMETERS = {
    "rf": {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 2},
    "xgb": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8,
            "colsample_bytree": 0.8, "reg_lambda": 2.0, "min_child_weight": 2},
    "lr": {"C": 1.0, "max_iter": 500},
}
MODEL_SPECS = {
    "M1_RF": {"kind": "rf", "features": "all"}, "M2_LogReg": {"kind": "lr", "features": "all"},
    "M3_XGB": {"kind": "xgb", "features": "all"}, "M4_XGB_morph": {"kind": "xgb", "features": "morph"},
}
assert PRIMARY_MODEL in MODELS and set(MODELS) <= set(MODEL_SPECS) and K_GRID[0] == 0 and max(K_GRID) <= CALIB_WINDOW

# ---- de Chazal et al. (2004) inter-patient split, paced records 102, 104, 107, 217 excluded ----
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122", "124", "201", "203",
       "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210", "212", "213", "214",
       "219", "221", "222", "228", "231", "232", "233", "234"]
PACED = ["102", "104", "107", "217"]

# ---- paths: works from the repo root or from notebooks/ ----
REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir() and (p / "results").is_dir()), Path.cwd())
try:                                                      # the split must match src/config.py
    sys.path.insert(0, str(REPO_ROOT))
    from src import config as _cfg
    assert [str(r) for r in _cfg.DS1] == DS1 and [str(r) for r in _cfg.DS2] == DS2, "DS1/DS2 differ from src/config.py"
    print("DS1/DS2 match src/config.py")
except ImportError:
    print("src/config.py not importable: using the lists above")
print("Repo root:", REPO_ROOT.resolve(), "| mode:", MODE, "| models:", MODELS, "| seeds:", SEEDS, "| k:", K_GRID)
print("xgboost", __import__("xgboost").__version__, "| sklearn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
""")

# ---------------------------------------------------------------- loader (same as notebook 13)
LOADER = (Path(__file__).resolve().parent / "build_nb13.py").read_text()
start = LOADER.index('md("""\n## 2. Load the v6 feature table')
end = LOADER.index('md("""\n## 3. Time order')
exec(LOADER[start:end])   # appends the notebook 13 loader cells (markdown + code) unchanged
FV.add_cells(md, code)

md(r"""
## 3. DS1 / DS2 split and sanity checks

* Splits by **record**, as de Chazal et al. (2004). 201 is in DS1 and 202 in DS2: same person, so the split is record-disjoint, not subject-disjoint (section 6 checks DS2 without 202).
* Class counts are checked against the counts usually reported for this split (de Chazal 2004; DS2 also in Alforja & Aban 2026). Our beat set (notebook 05) drops a few edge beats, so small differences are expected: tolerance max(5 beats, 1%).
* Each record's beats are put in time order. **Patient-relative features** (notebook 13) are computed per record from its first 200 beats (features only, no labels).
""")
code(r"""
REF_COUNTS = {"DS1": {"N": 45866, "S": 944, "V": 3788, "F": 415},
              "DS2": {"N": 44259, "S": 1837, "V": 3221, "F": 388}}
assert len(DS1) == len(DS2) == 22 and not set(DS1) & set(DS2) and not set(PACED) & set(DS1 + DS2)
assert set(np.unique(RECORD)) == set(DS1) | set(DS2), f"Records in table != DS1 + DS2: {sorted(set(np.unique(RECORD)) ^ (set(DS1) | set(DS2)))}"
TRAIN_IDX = np.flatnonzero(np.isin(RECORD, DS1))
TEST_IDX = np.flatnonzero(np.isin(RECORD, DS2))
assert len(np.intersect1d(TRAIN_IDX, TEST_IDX)) == 0 and len(TRAIN_IDX) + len(TEST_IDX) == len(Y)

cnt_rows = []
for name, idx in [("DS1", TRAIN_IDX), ("DS2", TEST_IDX)]:
    vc = pd.Series(Y[idx]).value_counts()
    for c in CLASS_NAMES:
        ours, ref = int(vc.get(c, 0)), REF_COUNTS[name][c]
        cnt_rows.append({"set": name, "class": c, "ours": ours, "reference": ref, "diff": ours - ref,
                         "tolerance": max(5, round(0.01 * ref)), "ok": abs(ours - ref) <= max(5, round(0.01 * ref))})
CNT_CHECK = pd.DataFrame(cnt_rows)
display(CNT_CHECK.pivot(index="class", columns="set", values=["ours", "reference", "diff"]).reindex(CLASS_NAMES))
if IS_SYNTHETIC:
    print("Synthetic data: count check reported only.")
else:
    assert CNT_CHECK["ok"].all(), f"Class counts far from the published split:\n{CNT_CHECK[~CNT_CHECK['ok']]}"
    print("PASS: DS1/DS2 class counts match the published split within tolerance.")

# time order per record + patient-relative features (per record, first 200 beats, label-free)
REC_ROWS = {}
for r in DS1 + DS2:
    rows = np.flatnonzero(RECORD == r)
    rows = rows[np.argsort(SAMPLE[rows], kind="stable")]
    assert np.all(np.diff(SAMPLE[rows]) > 0), f"{r}: samples not strictly increasing"
    assert len(rows) >= CALIB_WINDOW + GAP_BEATS + 300, f"record {r} has only {len(rows)} beats"
    REC_ROWS[r] = rows

REL_SCALE_COLS = MORPH_COLUMNS                                         # (x - median) / IQR
REL_RATIO_COLS = @@FV_REL_RATIO@@   # x / median (v2: none, its RR features are already relative)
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
assert np.isfinite(X_REL[~np.isnan(X_REL)]).all() and (np.nanstd(X_REL, axis=0) > 0).all()
X_NORM = np.hstack([X_ALL, X_REL])

def feature_cols(model, fset):
    base = (np.arange(len(FEATURE_COLUMNS)) if MODEL_SPECS[model]["features"] == "all"
            else np.array([FEATURE_COLUMNS.index(c) for c in MORPH_COLUMNS]))
    if fset == "raw":
        return X_ALL, base
    rel = [len(FEATURE_COLUMNS) + REL_COLUMNS.index(f"rel_{FEATURE_COLUMNS[j]}") for j in base if f"rel_{FEATURE_COLUMNS[j]}" in REL_COLUMNS]
    return X_NORM, np.r_[base, rel].astype(int)

print(f"DS1: {len(DS1)} records, {len(TRAIN_IDX):,} beats | DS2: {len(DS2)} records, {len(TEST_IDX):,} beats")
per_rec = pd.DataFrame({r: pd.Series(Y[REC_ROWS[r]]).value_counts() for r in DS2}).T.reindex(columns=CLASS_NAMES).fillna(0).astype(int)
print("DS2 records holding the rare classes (share of each class in DS2):")
for c in ["S", "V", "F"]:
    top = per_rec[c].sort_values(ascending=False).head(3)
    print(f"  {c}: " + ", ".join(f"{r} {n} ({n / max(per_rec[c].sum(), 1):.0%})" for r, n in top.items()))
""")

md(r"""
## 4. Notebook 06 model code (unchanged)

`fit_predict`, temperature, V threshold and inner folds as in notebook 06/13. Inner folds: `StratifiedGroupKFold` over **DS1 subjects**. `weight_mult` is only used by the adaptation in section 8.
""")
code(r"""
def softmax_temperature(logits, T):
    z = logits / float(T)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def to_logits(probs):
    return np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0))

def fit_temperature(logits, y_idx):
    n = len(y_idx)
    def nll(log_t):
        z = logits / np.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return -(z[np.arange(n), y_idx] - lse).mean()
    lo, hi = np.log(TEMPERATURE_BOUNDS[0]), np.log(TEMPERATURE_BOUNDS[1])
    res = minimize_scalar(nll, bounds=(lo, hi), method="bounded")
    if not np.isfinite(res.fun):
        return 1.0, True
    return float(np.exp(res.x)), bool(res.x < lo + 0.01 * (hi - lo) or res.x > hi - 0.01 * (hi - lo))

def apply_v_threshold(probs, tau):
    others = [i for i in range(len(CLASS_NAMES)) if i != V_IDX]
    pred = np.asarray(others)[np.argmax(probs[:, others], axis=1)]
    pred[probs[:, V_IDX] >= tau] = V_IDX
    return pred.astype(np.int8)

def select_v_threshold(y_labels, p_v):
    y = (np.asarray(y_labels) == "V").astype(np.int64)
    P = int(y.sum())
    if P == 0 or P == len(y):
        return 0.50
    order = np.argsort(-p_v, kind="stable")
    ps = p_v[order]
    cum_tp = np.concatenate([[0], np.cumsum(y[order])])
    k = np.searchsorted(-ps, -THRESHOLD_GRID, side="right")
    tp = cum_tp[k]; fp = k - tp; fn = P - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    cands = THRESHOLD_GRID[np.isclose(f1, f1.max(), atol=1e-12)]
    return float(cands[np.argmin(np.abs(cands - 0.50))])

def align_probability_columns(probs, model_classes):
    out = np.zeros((len(probs), len(CLASS_NAMES)), dtype=np.float64)
    for j, c in enumerate(model_classes):
        out[:, CLASS_INDEX[str(c)]] = probs[:, j]
    out = np.clip(out, 1e-12, None)
    return out / out.sum(axis=1, keepdims=True)

def make_sample_weight(y, weight_mult=None):
    w = None if CLASS_WEIGHT_MODE == "none" else compute_sample_weight("balanced", y)
    if CLASS_WEIGHT_MODE == "sqrt":
        w = np.sqrt(w)
    if weight_mult is not None:
        w = (np.ones(len(y)) if w is None else w) * weight_mult
    return w

FIT_TIMES = []
def fit_predict(kind, X_train, y_train, X_eval, seed, weight_mult=None):
    t0 = time.time()
    imputer = SimpleImputer(strategy="median")
    Xt, Xe = imputer.fit_transform(X_train), imputer.transform(X_eval)
    sw = make_sample_weight(y_train, weight_mult)
    if kind == "rf":
        model = RandomForestClassifier(random_state=seed, n_jobs=N_JOBS, **HYPERPARAMETERS["rf"])
        model.fit(Xt, y_train, sample_weight=sw)
        out = align_probability_columns(model.predict_proba(Xe), model.classes_)
    elif kind == "lr":
        scaler = StandardScaler()
        Xt, Xe = scaler.fit_transform(Xt), scaler.transform(Xe)
        model = LogisticRegression(random_state=seed, **HYPERPARAMETERS["lr"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(Xt, y_train, sample_weight=sw)
        out = align_probability_columns(model.predict_proba(Xe), model.classes_)
    elif kind == "xgb":
        from xgboost import XGBClassifier
        enc = LabelEncoder()
        y_enc = enc.fit_transform(np.asarray(y_train))
        model = XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                              random_state=seed, n_jobs=N_JOBS, **HYPERPARAMETERS["xgb"])
        model.fit(Xt, y_enc, sample_weight=sw)
        out = align_probability_columns(model.predict_proba(Xe), enc.classes_)
    else:
        raise ValueError(kind)
    FIT_TIMES.append(time.time() - t0)
    return out

# inner folds over DS1 subjects (one fixed assignment, shared by all models)
_sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=INNER_SPLIT_SEED)
INNER = np.full(len(TRAIN_IDX), -1, dtype=np.int8)
for j, (_, va) in enumerate(_sgkf.split(np.zeros(len(TRAIN_IDX)), Y[TRAIN_IDX], GROUPS[TRAIN_IDX])):
    INNER[va] = j
assert (INNER >= 0).all()
for s in np.unique(GROUPS[TRAIN_IDX]):
    assert len(np.unique(INNER[GROUPS[TRAIN_IDX] == s])) == 1
print("Inner folds (DS1 subjects per fold):", [int(len(np.unique(GROUPS[TRAIN_IDX][INNER == j]))) for j in range(N_INNER_FOLDS)])
print("V beats per inner fold:", [int((Y[TRAIN_IDX][INNER == j] == "V").sum()) for j in range(N_INNER_FOLDS)])
""")

md(r"""
## 5. Train on DS1, test on DS2 (cached)

Per model and feature set: 5 inner fits on DS1 (seed 42) → temperature T and V threshold τ, then one final fit on all of DS1 per seed → DS2 probabilities. Primary prediction = average of the seed probabilities, then the τ rule (exactly notebook 06's "strategy").
""")
code(r"""
config = {"models": MODELS, "seeds": SEEDS, "inner_oof_seed": INNER_OOF_SEED, "hyperparameters": HYPERPARAMETERS,
          "feature_sets": FEATURE_SETS, "calib_window": CALIB_WINDOW, "class_weight_mode": CLASS_WEIGHT_MODE,
          "n_inner_folds": N_INNER_FOLDS, "inner_split_seed": INNER_SPLIT_SEED, "temperature_bounds": TEMPERATURE_BOUNDS,
          "ds1": DS1, "ds2": DS2, "features": FEATURE_COLUMNS, "rel_features": REL_COLUMNS, "synthetic": IS_SYNTHETIC,
          "n_beats": int(len(Y))}
CONFIG_ID = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]
CACHE_DIR = REPO_ROOT / "artifacts" / "ds1_ds2_15" / f"run_{CONFIG_ID}"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
json.dump(config, open(CACHE_DIR / "config.json", "w"), indent=2, default=str)
print("Cache:", CACHE_DIR.resolve())

DS2_SET = set(TEST_IDX.tolist())
def run_ds1_ds2(model, fset):
    path = CACHE_DIR / f"{model}_{fset}.npz"
    if path.exists():
        return path, True
    kind = MODEL_SPECS[model]["kind"]
    Xm, cols = feature_cols(model, fset)
    oof = np.zeros((len(TRAIN_IDX), len(CLASS_NAMES)))
    for j in range(N_INNER_FOLDS):
        tr, va = TRAIN_IDX[INNER != j], TRAIN_IDX[INNER == j]
        assert set(GROUPS[tr]).isdisjoint(set(GROUPS[va])) and not DS2_SET & set(tr.tolist()) and not DS2_SET & set(va.tolist())
        oof[INNER == j] = fit_predict(kind, Xm[tr][:, cols], Y[tr], Xm[va][:, cols], INNER_OOF_SEED)
    logits = to_logits(oof)
    T, at_bound = fit_temperature(logits, Y_IDX[TRAIN_IDX].astype(int))
    tau = select_v_threshold(Y[TRAIN_IDX], softmax_temperature(logits, T)[:, V_IDX])
    probs_seed = np.stack([softmax_temperature(to_logits(fit_predict(kind, Xm[TRAIN_IDX][:, cols], Y[TRAIN_IDX],
                                                                     Xm[TEST_IDX][:, cols], s)), T) for s in SEEDS])
    probs_ens = probs_seed.mean(axis=0)
    assert np.isfinite(probs_ens).all() and np.allclose(probs_ens.sum(axis=1), 1, atol=1e-6)
    np.savez_compressed(path, test_rows=TEST_IDX.astype(np.int32), probs_seed=probs_seed.astype(np.float32),
                        probs_ens=probs_ens.astype(np.float32), oof_probs_raw=oof.astype(np.float32),
                        T=T, tau=tau, temperature_at_bound=at_bound, seeds=np.array(SEEDS), config_id=CONFIG_ID)
    return path, False

RUNS = {}
t_start = time.time()
for model in MODELS:
    for fset in FEATURE_SETS:
        t0 = time.time()
        path, cached = run_ds1_ds2(model, fset)
        d = np.load(path, allow_pickle=False)
        assert str(d["config_id"]) == CONFIG_ID and np.array_equal(d["test_rows"], TEST_IDX) and list(d["seeds"]) == SEEDS
        RUNS[(model, fset)] = {k: d[k] for k in d.files}
        print(f"{model:>13} {fset:>4}: T = {float(d['T']):.3f}{' (at bound!)' if bool(d['temperature_at_bound']) else ''}, "
              f"tau_V = {float(d['tau']):.2f} | " + ("cached" if cached else f"{time.time() - t0:5.1f}s"), flush=True)
if FIT_TIMES:
    print(f"Mean fit time {np.mean(FIT_TIMES):.1f}s | elapsed {(time.time() - t_start) / 60:.1f} min")
""")

md(r"""
## 6. DS2 results

`Se` = sensitivity (recall), `+P` = positive predictivity (precision), as in the ECG literature. `macro_F1` = mean F1 over N, S, V, F. AP = average precision of each class's probability (threshold-free).
""")
code(r"""
OUT_DIR = REPO_ROOT / "results" / (f"{date.today().isoformat()}_ds1_ds2_15_{FEATURE_VERSION}" + ("" if MODE == "full" else "_quick"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)

def metrics(y, pred, p=None):
    r = {"beats": int(len(y)), "accuracy": float((y == pred).mean())}
    f1s, recs = [], []
    for c, i in CLASS_INDEX.items():
        tp = int(((y == i) & (pred == i)).sum()); fp = int(((y != i) & (pred == i)).sum()); fn = int(((y == i) & (pred != i)).sum())
        r[f"{c}_Se"] = tp / (tp + fn) if tp + fn else np.nan
        r[f"{c}_+P"] = tp / (tp + fp) if tp + fp else np.nan
        r[f"{c}_F1"] = float(f1(tp, fp, fn))
        if tp + fn:
            f1s.append(r[f"{c}_F1"]); recs.append(r[f"{c}_Se"])
            if p is not None and c != "N":
                r[f"{c}_AP"] = float(average_precision_score(y == i, p[:, i]))
    r["macro_F1"] = float(np.mean(f1s)); r["balanced_accuracy"] = float(np.mean(recs))
    return r

Y2 = Y_IDX[TEST_IDX].astype(int)
REC2 = RECORD[TEST_IDX]
rows = []
for (model, fset), R in RUNS.items():
    pe = R["probs_ens"].astype(np.float64)
    rows.append({"model": model, "features": fset, "variant": "seed average" if len(SEEDS) > 1 else f"seed {SEEDS[0]}",
                 **metrics(Y2, apply_v_threshold(pe, float(R["tau"])), pe)})
    if len(SEEDS) > 1:
        for k, s in enumerate(SEEDS):
            ps = R["probs_seed"][k].astype(np.float64)
            rows.append({"model": model, "features": fset, "variant": f"seed {s}", **metrics(Y2, apply_v_threshold(ps, float(R["tau"])), ps)})
    m202 = REC2 != "202"                                          # sensitivity: DS2 without 202 (same person as 201 in DS1)
    rows.append({"model": model, "features": fset, "variant": "seed average, DS2 without 202" if len(SEEDS) > 1 else "without 202",
                 **metrics(Y2[m202], apply_v_threshold(pe[m202], float(R["tau"])), pe[m202])})
RES = pd.DataFrame(rows)
RES.to_csv(OUT_DIR / "15_ds2_metrics.csv", index=False)

MAIN_VARIANT = RES["variant"].iloc[0]
main = RES[RES["variant"] == MAIN_VARIANT]
cols = ["model", "features", "macro_F1", "accuracy", "balanced_accuracy"] + [f"{c}_{m}" for c in CLASS_NAMES for m in ["Se", "+P", "F1"]] + ["S_AP", "V_AP", "F_AP"]
print(f"DS1 -> DS2 ({MAIN_VARIANT}):")
display(main[cols].round(3))
if len(SEEDS) > 1:
    sp = RES[RES["variant"].str.match(r"seed \d")].groupby(["model", "features"])[["macro_F1", "S_F1", "V_F1", "F_F1"]].agg(lambda v: v.max() - v.min())
    print("Seed-to-seed range (max - min):"); display(sp.round(4))
print("Without record 202:"); display(RES[RES["variant"].str.contains("without")][["model", "features", "macro_F1", "S_F1", "V_F1", "F_F1"]].round(3))

PR = RUNS[(PRIMARY_MODEL, "raw")]
PRED_PRIMARY = apply_v_threshold(PR["probs_ens"].astype(np.float64), float(PR["tau"]))
cm = pd.crosstab(pd.Series(np.asarray(CLASS_NAMES)[Y2], name="true"), pd.Series(np.asarray(CLASS_NAMES)[PRED_PRIMARY], name="predicted"))
CM = cm.reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
CM.to_csv(OUT_DIR / "15_confusion_primary.csv")
print(f"Confusion matrix, {PRIMARY_MODEL} raw ({MAIN_VARIANT}):"); display(CM)

# ---- plausibility checks (warnings, not stops) ----
mp = main[(main["model"] == PRIMARY_MODEL) & (main["features"] == "raw")].iloc[0]
if not IS_SYNTHETIC:
    if not 0.30 <= mp["macro_F1"] <= 0.80:
        print(f"WARNING: primary DS2 macro-F1 {mp['macro_F1']:.3f} is outside the range seen in published DS2 work (about 0.4-0.8). Check the inputs.")
    if mp["V_F1"] < 0.6:
        print(f"WARNING: V-F1 {mp['V_F1']:.3f} is low (LOSO in notebook 06 gave 0.85).")
""")

md(r"""
### Per-record view (primary model) and record-bootstrap CIs

DS2 rare beats sit in a few records (S: 232; F: 213). The table shows each record's F1 so you can see which records drive the pooled numbers. CIs resample the 22 DS2 records; paired Δ = patient-relative features − raw on the same resamples. A resample without record 213 has no F beats, so its macro-F1 averages only N, S, V: that makes the macro-F1 CI wide and skewed. Trust the per-class CIs more.
""")
code(r"""
RECS2 = np.array(DS2); RCODE = {r: i for i, r in enumerate(RECS2)}
G2 = np.array([RCODE[r] for r in REC2])
def rec_counts(y, pred, g, G=len(RECS2)):
    out = {}
    for c, i in CLASS_INDEX.items():
        yt, yp = y == i, pred == i
        out[c] = tuple(np.bincount(g[m], minlength=G).astype(float) for m in (yt & yp, ~yt & yp, yt & ~yp))
    return out

pr_rows = []
CNT_P = rec_counts(Y2, PRED_PRIMARY, G2)
for r, i in RCODE.items():
    row = {"record": r, "beats": int((G2 == i).sum())}
    for c in CLASS_NAMES:
        tp, fp, fn = (x[i] for x in CNT_P[c])
        row[f"{c}_n"] = int(tp + fn); row[f"{c}_F1"] = float(f1(tp, fp, fn)) if tp + fn else np.nan
        row[f"{c}_false_alarms"] = int(fp)
    pr_rows.append(row)
PER_REC = pd.DataFrame(pr_rows)
PER_REC.to_csv(OUT_DIR / "15_per_record_primary.csv", index=False)
display(PER_REC[["record", "beats"] + [f"{c}_{m}" for c in ["S", "V", "F"] for m in ["n", "F1", "false_alarms"]]].round(3))

rng = np.random.default_rng(BOOTSTRAP_SEED)
BW = np.stack([np.bincount(rng.integers(0, len(RECS2), len(RECS2)), minlength=len(RECS2)) for _ in range(BOOTSTRAP_REPS)]).astype(float)
def boot(counts):
    out = {}
    for c in CLASS_NAMES:
        tp, fp, fn = (BW @ x for x in counts[c])
        v = f1(tp, fp, fn); v[(tp + fn) == 0] = np.nan; out[f"{c}_F1"] = v
    out["macro_F1"] = np.nanmean(np.stack([out[f"{c}_F1"] for c in CLASS_NAMES]), axis=0)
    return out
BOOTS = {}
for (model, fset), R in RUNS.items():
    BOOTS[(model, fset)] = boot(rec_counts(Y2, apply_v_threshold(R["probs_ens"].astype(np.float64), float(R["tau"])), G2))
ci_rows = []
for (model, fset), b in BOOTS.items():
    for m in ["macro_F1", "N_F1", "S_F1", "V_F1", "F_F1"]:
        point = main[(main["model"] == model) & (main["features"] == fset)][m].iloc[0]
        lo, hi = np.nanpercentile(b[m], [2.5, 97.5])
        r = {"model": model, "features": fset, "metric": m, "point": point, "ci_low": lo, "ci_high": hi}
        if fset == "norm":
            d = b[m] - BOOTS[(model, "raw")][m]
            r.update({"delta_vs_raw": point - main[(main["model"] == model) & (main["features"] == "raw")][m].iloc[0],
                      "delta_ci_low": np.nanpercentile(d, 2.5), "delta_ci_high": np.nanpercentile(d, 97.5)})
        ci_rows.append(r)
CI = pd.DataFrame(ci_rows)
CI.to_csv(OUT_DIR / "15_bootstrap_ci.csv", index=False)
display(CI.round(3))
""")

md(r"""
## 7. Same DS2 beats under LOSO (notebook 06)

Notebook 06 trained each fold on 42 subjects (it also saw the other DS2 records). Here its predictions are scored on exactly the DS2 beats. The gap between the two rows shows how much the training set (22 records vs 42 subjects) changes the numbers. Skipped if notebook 06 outputs are not found.
""")
code(r"""
def find_06():
    if RESULTS_06_DIR is not None:
        return Path(RESULTS_06_DIR)
    cands = []
    for base in dict.fromkeys([Path.cwd(), REPO_ROOT, Path.cwd().parent]):
        cands += sorted(base.glob("**/baseline_loso_v6_fixed/run_*"))
    ok = [c for c in dict.fromkeys(cands) if (c / "predictions_primary.pkl").exists()]
    ok.sort(key=lambda c: c.name != "run_6d7cdf0a9f")
    return ok[0] if ok else None

R06 = find_06()
LOSO_CMP = None
if R06 is None or not (R06 / "predictions_primary.pkl").exists():
    print("Notebook 06 predictions_primary.pkl not found: LOSO comparison skipped. Set RESULTS_06_DIR in cell 1 to include it.")
else:
    p06 = pd.read_pickle(R06 / "predictions_primary.pkl")
    cmp_rows = []
    for model in MODELS:
        t = p06[p06["model"] == model]
        if t.empty:
            continue
        t = t.set_index("row").reindex(TEST_IDX)
        assert t["y_true"].notna().all(), "notebook 06 predictions do not cover all DS2 beats (different feature table?)"
        assert (t["y_true"].astype(str).to_numpy() == Y[TEST_IDX]).all(), "labels differ from notebook 06"
        pl = t[[f"prob_{c}" for c in CLASS_NAMES]].to_numpy(dtype=np.float64)
        yl = np.array([CLASS_INDEX[c] for c in t["y_pred"].astype(str)])
        cmp_rows.append({"model": model, "training": "LOSO, 42 subjects (nb 06)", **metrics(Y2, yl, pl)})
        cmp_rows.append({"model": model, "training": "DS1 only, 22 records (this nb)",
                         **main[(main["model"] == model) & (main["features"] == "raw")].iloc[0].drop(["model", "features", "variant"]).to_dict()})
    LOSO_CMP = pd.DataFrame(cmp_rows)
    LOSO_CMP.to_csv(OUT_DIR / "15_loso_vs_ds1_on_ds2_beats.csv", index=False)
    print("Notebook 06 run:", R06.resolve())
    display(LOSO_CMP[["model", "training", "macro_F1", "N_F1", "S_F1", "V_F1", "F_F1", "S_AP", "F_AP", "accuracy"]].round(3))
""")

md(r"""
## 8. Patient adaptation on DS2 (`norm_add_w20`, notebook 13)

For each DS2 record: train on DS1 + the record's first k labeled beats (weight ×20), patient-relative features, seed 42. Temperature and τ are the k = 0 values from section 5 (`norm`). Every k is scored on the **same** beats: everything after the first 200 + 10 beats of each record. k = 0 rows are the section 5 seed-42 models, sliced to these beats.
""")
code(r"""
ADAPT_MODEL = PRIMARY_MODEL
kind = MODEL_SPECS[ADAPT_MODEL]["kind"]
ks = list(SEEDS).index(ADAPT_SEED)
POS = {int(r): j for j, r in enumerate(TEST_IDX)}                     # global row -> position in DS2 arrays
ADAPT = {("raw", 0): {}, ("norm", 0): {}, **{("norm", k): {} for k in K_GRID if k > 0}}
EV_ROWS = {}
t_start = time.time()
for n_done, r in enumerate(DS2, 1):
    rows = REC_ROWS[r]
    calib, ev = rows[:CALIB_WINDOW], rows[CALIB_WINDOW + GAP_BEATS:]
    assert len(np.intersect1d(calib, ev)) == 0 and not set(calib) & set(TRAIN_IDX.tolist())
    EV_ROWS[r] = ev
    pos = np.array([POS[i] for i in ev])
    for fset in ["raw", "norm"]:
        ADAPT[(fset, 0)][r] = RUNS[(ADAPT_MODEL, fset)]["probs_seed"][ks][pos].astype(np.float64)
    path = CACHE_DIR / f"adapt_{ADAPT_MODEL}_record_{r}.npz"
    have = dict(np.load(path, allow_pickle=False)) if path.exists() else {}
    Xm, cols = feature_cols(ADAPT_MODEL, "norm")
    T, tau = float(RUNS[(ADAPT_MODEL, "norm")]["T"]), float(RUNS[(ADAPT_MODEL, "norm")]["tau"])
    new = False
    for k in [k for k in K_GRID if k > 0]:
        key = f"k{k}"
        if key not in have:
            trk = np.r_[TRAIN_IDX, calib[:k]]
            mult = np.r_[np.ones(len(TRAIN_IDX)), np.full(k, float(UPWEIGHT))]
            have[key] = softmax_temperature(to_logits(fit_predict(kind, Xm[trk][:, cols], Y[trk], Xm[ev][:, cols], ADAPT_SEED, weight_mult=mult)), T)
            new = True
        ADAPT[("norm", k)][r] = np.asarray(have[key], dtype=np.float64)
    if new:
        np.savez_compressed(path, **{k: np.asarray(v, dtype=np.float32) for k, v in have.items()})
    print(f"[{n_done}/{len(DS2)}] record {r} {'(cached)' if not new else ''} | elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)

TAU = {("raw", 0): float(RUNS[(ADAPT_MODEL, "raw")]["tau"]), **{key: float(RUNS[(ADAPT_MODEL, "norm")]["tau"]) for key in ADAPT if key[0] == "norm"}}
YA = np.concatenate([Y_IDX[EV_ROWS[r]] for r in DS2]).astype(int)
GA = np.concatenate([np.full(len(EV_ROWS[r]), RCODE[r]) for r in DS2])
arow, ABOOT = [], {}
for key, d in ADAPT.items():
    p = np.concatenate([d[r] for r in DS2])
    pred = apply_v_threshold(p, TAU[key])
    arow.append({"features": key[0], "k": key[1], **metrics(YA, pred, p)})
    ABOOT[key] = boot(rec_counts(YA, pred, GA))
ARES = pd.DataFrame(arow)
for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]:
    lo_hi = [np.nanpercentile(ABOOT[key][m] - ABOOT[("raw", 0)][m], [2.5, 97.5]) for key in ADAPT]
    ARES[f"d_{m}_vs_raw_k0"] = ARES[m] - ARES.loc[0, m]
    ARES[f"d_{m}_ci"] = [f"[{a:+.3f}, {b:+.3f}]" for a, b in lo_hi]
ARES.to_csv(OUT_DIR / "15_adaptation_ds2.csv", index=False)
print(f"Adaptation test segment: {len(YA):,} beats, classes {pd.Series(np.asarray(CLASS_NAMES)[YA]).value_counts().reindex(CLASS_NAMES).to_dict()}")
display(ARES[["features", "k", "macro_F1", "N_F1", "S_F1", "V_F1", "F_F1", "S_AP", "F_AP", "d_macro_F1_vs_raw_k0", "d_macro_F1_ci"]].round(3))

# figure: learning curve on DS2
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
xs = list(range(len(K_GRID)))
for ax, m in zip(axes, ["macro_F1", "S_F1", "V_F1", "F_F1"]):
    keys = [("norm", k) for k in K_GRID]
    pts = [ARES[(ARES["features"] == "norm") & (ARES["k"] == k)][m].iloc[0] for k in K_GRID]
    lo = [np.nanpercentile(ABOOT[key][m], 2.5) for key in keys]; hi = [np.nanpercentile(ABOOT[key][m], 97.5) for key in keys]
    ax.fill_between(xs, lo, hi, color="#00b894", alpha=0.15, lw=0)
    ax.plot(xs, pts, color="#00b894", marker="o", lw=2, label="Patient-relative features + k beats (x20)")
    ax.axhline(ARES.loc[0, m], color="#666666", ls="--", lw=1.2, label="DS1 -> DS2, raw features (k = 0)")
    ax.set_title(m.replace("_", " "), loc="left"); ax.set_xticks(xs, [str(k) for k in K_GRID]); ax.set_ylim(0, 1)
    ax.set_xlabel("Labeled beats of the DS2 record (k)"); ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.suptitle(f"Patient adaptation on DS2, {ADAPT_MODEL}, 22 records, same test beats for every k" + ("  [SYNTHETIC]" if IS_SYNTHETIC else ""),
             x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(OUT_DIR / "15_adaptation_ds2.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT_DIR / "15_adaptation_ds2.pdf", bbox_inches="tight")
plt.show()
""")

md(r"""
## 9. Published DS2 results, for context

Only rows whose numbers were checked against the paper itself or an open-access table that reproduces it (column `numbers_from`). F1 values marked `*` were computed here from the reported Se and +P (F1 = 2·Se·+P / (Se + +P)). Empty = not reported in the checked source.

**Read with care.** Papers differ in the beat set (Q beats, edge beats), number of classes (4 vs 5), lead and preprocessing. Macro-F1 is only comparable when the same classes are averaged. Several papers do not report F at all.

| Ref | Citation |
|---|---|
| [1] | de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Trans Biomed Eng.* 2004;51(7):1196–1206. |
| [2] | Mondéjar-Guerra V, Novo J, Rouco J, Penedo MG, Ortega M. Heartbeat classification fusing temporal and morphological information of ECGs via ensemble of classifiers. *Biomed Signal Process Control.* 2019;47:41–48. doi:10.1016/j.bspc.2018.08.007 |
| [3] | Saenz-Cogollo JF, Agelli M. Investigating feature selection and random forests for inter-patient heartbeat classification. *Algorithms.* 2020;13(4):75. doi:10.3390/a13040075 |
| [4] | Zhang J, Liu A, Liang D, Chen X, Gao M. Interpatient ECG heartbeat classification with an adversarial convolutional neural network. *J Healthc Eng.* 2021;2021:9946596. doi:10.1155/2021/9946596 |
| [5] | Alforja EV, Aban JC. Timing and context features in machine learning classification of inter-patient ECG heartbeats on the MIT-BIH benchmark. *medRxiv* (preprint, not peer-reviewed). 2026. doi:10.64898/2026.10.04.26364683 |
""")
code(r"""
nan = np.nan
F1c = lambda se, pp: 2 * se * pp / (se + pp)
PUB = pd.DataFrame([
    {"ref": "[1] de Chazal 2004", "method": "Linear discriminants, morphology + RR",
     "S_Se": 75.9, "S_+P": 38.5, "S_F1": F1c(75.9, 38.5), "V_Se": 77.7, "V_+P": 81.9, "V_F1": F1c(77.7, 81.9),
     "F_F1": nan, "macro_F1": nan, "accuracy": nan, "F1_computed": True, "numbers_from": "abstract of [1]"},
    {"ref": "[2] Mondéjar-Guerra 2019", "method": "Ensemble of SVMs (wavelet, LBP, HOS, RR)",
     "S_Se": nan, "S_+P": nan, "S_F1": 60.74, "V_Se": nan, "V_+P": nan, "V_F1": 94.29,
     "F_F1": nan, "macro_F1": nan, "accuracy": 94.5, "F1_computed": False, "numbers_from": "[3] Table 5 (also [4] Table 4)"},
    {"ref": "[3] Saenz-Cogollo 2020", "method": "Random forest, 6 selected features",
     "S_Se": 78.55, "S_+P": 68.29, "S_F1": 73.06, "V_Se": 87.36, "V_+P": 94.62, "V_F1": 90.85,
     "F_F1": nan, "macro_F1": nan, "accuracy": 96.14, "F1_computed": False, "numbers_from": "[3] Tables 4-5"},
    {"ref": "[4] Zhang 2021", "method": "Adversarial CNN + RR",
     "S_Se": 78.8, "S_+P": 90.8, "S_F1": 84.4, "V_Se": 92.5, "V_+P": 94.3, "V_F1": 93.4,
     "F_F1": nan, "macro_F1": nan, "accuracy": 94.7, "F1_computed": False, "numbers_from": "[4] Tables 3, 4, 6"},
    {"ref": "[5] Alforja & Aban 2026 (preprint)", "method": "XGBoost, timing + context features",
     "S_Se": 15.35, "S_+P": 28.31, "S_F1": 19.91, "V_Se": nan, "V_+P": nan, "V_F1": 95.43,
     "F_F1": 19.72, "macro_F1": 57.99, "accuracy": 94.10, "F1_computed": False, "numbers_from": "[5] text, final XGBoost (S4)"},
])
ours = []
for (model, fset) in [(PRIMARY_MODEL, "raw"), (PRIMARY_MODEL, "norm")]:
    r = main[(main["model"] == model) & (main["features"] == fset)].iloc[0]
    ours.append({"ref": "This work" + (" (+ patient-relative features, label-free)" if fset == "norm" else ""),
                 "method": f"{model}, {len(FEATURE_COLUMNS)} features ({FEATURE_VERSION}), tuned V threshold", **{k: 100 * r[k] for k in ["S_Se", "S_+P", "S_F1", "V_Se", "V_+P", "V_F1", "F_F1", "macro_F1", "accuracy"]},
                 "F1_computed": False, "numbers_from": "this notebook, all DS2 beats"})
COMPARE = pd.concat([PUB, pd.DataFrame(ours)], ignore_index=True)
COMPARE.to_csv(OUT_DIR / "15_published_comparison.csv", index=False)
show = COMPARE.copy()
for c in ["S_F1", "V_F1"]:
    show[c] = [f"{v:.1f}*" if comp and pd.notna(v) else (f"{v:.1f}" if pd.notna(v) else "") for v, comp in zip(show[c], show["F1_computed"])]
display(show.drop(columns="F1_computed").round(1).fillna(""))
print("All values in %. Adaptation results (section 8) use a shorter test segment and some DS2 labels, so they are not in this table.")
""")

md("## 10. Save the run record")
code(r"""
best_k = ARES[ARES["k"] == max(K_GRID)].iloc[0]
summary = {
    "notebook": "15_ds1_ds2_benchmark", "mode": MODE, "config_id": CONFIG_ID, "synthetic_data": IS_SYNTHETIC,
    "models": MODELS, "seeds": SEEDS, "primary_model": PRIMARY_MODEL, "ds1": DS1, "ds2": DS2,
    "ds1_beats": int(len(TRAIN_IDX)), "ds2_beats": int(len(TEST_IDX)),
    "count_check": CNT_CHECK.to_dict(orient="records"),
    "primary_raw": {m: float(mp[m]) for m in ["macro_F1", "accuracy", "S_F1", "V_F1", "F_F1", "S_Se", "S_+P", "V_Se", "V_+P", "F_Se", "F_+P"]},
    "primary_norm": {m: float(main[(main["model"] == PRIMARY_MODEL) & (main["features"] == "norm")][m].iloc[0]) for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]},
    "adaptation": {"k_grid": K_GRID, "test_beats": int(len(YA)),
                   "raw_k0": {m: float(ARES.loc[0, m]) for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]},
                   f"norm_k{max(K_GRID)}": {m: float(best_k[m]) for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]}},
    "loso_06_found": LOSO_CMP is not None,
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": __import__("xgboost").__version__},
    "limitations": [
        "DS1/DS2 is record-disjoint, not subject-disjoint (201 in DS1, 202 in DS2); a 'without 202' row is reported.",
        "One fixed split: S results rest mostly on record 232 and F on record 213.",
        "Patient-relative features use each DS2 record's first 200 beats (unlabeled) before testing: transductive, label-free.",
        "Adaptation reuses the k = 0 temperature and V threshold, one seed (42).",
        "rr_next uses the next beat: offline benchmark, as in all earlier notebooks.",
    ],
}
json.dump(summary, open(OUT_DIR / "15_run_summary.json", "w"), indent=2, default=str)
print(json.dumps({k: summary[k] for k in ["mode", "primary_raw", "primary_norm", "adaptation"]}, indent=2, default=str))
print("\nSaved to:", OUT_DIR.resolve())
print("\nEXPERIMENT_LOG line to paste:")
print(f"| {date.today().isoformat()} | 15 DS1->DS2 benchmark ({MODE}, {', '.join(MODELS)}, seeds {SEEDS}) | "
      f"{PRIMARY_MODEL} DS2 macro-F1 {mp['macro_F1']:.3f} (S {mp['S_F1']:.3f}, V {mp['V_F1']:.3f}, F {mp['F_F1']:.3f}); "
      f"+ patient-relative {summary['primary_norm']['macro_F1']:.3f}; adaptation k={max(K_GRID)} {best_k['macro_F1']:.3f} vs {ARES.loc[0, 'macro_F1']:.3f} on the same segment | |")
""")

md(r"""
## How to read this

* **Section 6, raw features** is the number to quote next to published DS2 work. Compare S and V F1 (and Se / +P) with section 9; F is rarely reported.
* **Section 7** shows whether DS1→DS2 is harder or easier than LOSO on the same beats. If they differ a lot, the paper should say the split choice moves the headline number.
* **Patient-relative features** (label-free) and **adaptation** (section 8) test the paper's claim on the standard split: if the low F1 comes from patient shift, both should help most for S and F.
* Section 6's per-record table: S and F numbers mostly reflect records 232 and 213. Say so when you report them.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "15_ds1_ds2_benchmark.ipynb"
nbf.write(nb, out)
print("Wrote", out)
