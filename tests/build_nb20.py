"""Builds notebooks/20_stronger_baseline.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 20 — Can patient-normalized RR features strengthen the no-label baseline?

**Why.** On DS1→DS2 our no-label baseline has S-F1 0.20, the published median is about 0.55 (notebook 19). A reviewer would say the low F1 comes from a weak baseline. Most published work divides RR intervals by the patient's own average RR (label-free). This notebook tests that.

**What we found while designing it (exploratory DS1→DS2 runs, all reported here):**
1. Dividing RR by the patient's **median** RR does not help (S-F1 ≈ 0.22).
2. Record **232** holds 75% of DS2 S beats, and there S is the *majority* rhythm (1,382 S vs 398 N). The median RR is an S interval, so S looks normal.
3. Dividing by the **mean** RR works (de Chazal 2004 used the mean): long pauses in 232 pull the mean up, so S beats still look early.
4. The 3 **absolute** RR features (seconds) must go: with them the model learns each training patient's heart rate.

**Feature sets (fixed before the LOSO run).** `v1` = notebook 06 (38 features).
| set | features | question |
|---|---|---|
| `v1` | 33 morphology + 5 RR | old baseline |
| `v1_noabs` | `v1` without the 3 absolute RR | is dropping enough? |
| `v2_median` | `v1_noabs` + 4 RR ÷ patient **median** RR (trailing 5 min) | the usual "per-patient normalization" |
| `v2` | `v1_noabs` + 4 RR ÷ patient **mean** RR (trailing 5 min) | de Chazal-style normalization |
| `v2_global` | as `v2`, mean over the whole recording | uses future beats (label-free); sensitivity only |

The 4 new RR features: `rr_prev_avg` = RR before ÷ average RR, `rr_next_avg` = RR after ÷ average RR, `rr_local_avg` = mean RR of the last 10 s ÷ average RR, `rr_prev_local` = RR before ÷ mean RR of the last 10 s. Code: `src/rr_norm.py`. `v2` is causal: it only uses the past (plus the next RR, like `v1`).

**Protocol.** Exactly notebook 06 / 15: same XGBoost (`M3_XGB`), class weights, temperature scaling and V threshold from 5-fold inner CV over training subjects.
1. **Choose on DS1 only** (section 6a): LOSO over the 22 DS1 subjects, deployable sets (`v1`, `v1_noabs`, `v2_median`, `v2`). Rule fixed in advance: highest macro-F1, ties within 0.005 go to the simpler set. No DS2 record is used.
2. **Test the chosen set once on DS2** (train DS1, 3 seeds). The other sets' DS2 rows are shown for transparency, not for choosing.
3. **LOSO over all 43 subjects** (seed 42) for `v1`, `v2_median`, `v2`.

**Causal vs whole recording.** `v2` uses only past beats (trailing 5-min mean, plus the next RR like `v1`), so it works on a live recording. `v2_global` uses the mean of the whole recording (future beats, label-free): reported side by side, never chosen.

Note: an earlier exploratory run (this thread) looked at DS2 while designing the sets. Section 6a is the clean choice; report it as the main result.

**How to run.** `MODE = "quick"` (DS1→DS2, `v1` vs `v2`, 1 seed, about 2 min). Then `MODE = "full"` (DS1-only selection, 22 folds × 4 sets; DS1→DS2, 5 sets × 3 seeds; LOSO, 43 folds × 3 sets; about 1.5–2 h on an M3; cached, so you can stop and resume).
""")

md("## 1. Settings")
code(r"""
from pathlib import Path

# ===================== USER SETTINGS =====================
MODE = "quick"            # "quick" (DS1->DS2, v1 vs v2, seed 42) or "full" (5 sets, DS1->DS2 + LOSO)
FEATURE_FILE = None       # None = search. Or e.g. Path("v6/mitdb_features_v6.pkl") or Path("artifacts/v6")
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

# ---- fixed design ----
PRIMARY_MODEL = "M3_XGB"
MODELS = [PRIMARY_MODEL]
FEATURE_SETS = ["v1", "v2"] if MODE == "quick" else ["v1", "v1_noabs", "v2_median", "v2", "v2_global"]
PRIMARY_SET, BASE_SET = "v2", "v1"
PROTOCOLS = ["DS2"] if MODE == "quick" else ["DS1_LOSO", "DS2", "LOSO"]
# Selection on DS1 only (no DS2, no DS2 patients): LOSO over the 22 DS1 subjects, deployable sets only.
# Rule fixed before running: highest pooled macro-F1; within 0.005 of the best, the earlier set in this list wins (simpler).
SELECTION_CANDIDATES = ["v1", "v1_noabs", "v2_median", "v2"]   # v2_global is excluded: it uses future beats
SELECTION_TIE = 0.005
LOSO_SETS = ["v1", "v2_median", "v2"]                   # 43-subject LOSO: confirmation on all patients
SETS_OF = {"DS1_LOSO": [s for s in SELECTION_CANDIDATES if s in FEATURE_SETS], "DS2": FEATURE_SETS,
           "LOSO": [s for s in LOSO_SETS if s in FEATURE_SETS]}
SEEDS_DS2 = [42] if MODE == "quick" else [42, 123, 2026]   # notebook 06/15 seeds, primary = seed average
SEEDS_LOSO = [42]                                        # one seed: LOSO has 43 folds
INNER_OOF_SEED = 42
BOOTSTRAP_REPS = 2000 if MODE == "full" else 300
BOOTSTRAP_SEED = 20261209
S_FOCUS_RECORD = "232"    # 75% of DS2 S beats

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

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122", "124", "201", "203",
       "205", "207", "208", "209", "215", "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210", "212", "213", "214",
       "219", "221", "222", "228", "231", "232", "233", "234"]

# ---- paths: works from the repo root or from notebooks/ ----
REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir() and (p / "results").is_dir()), Path.cwd())
sys.path.insert(0, str(REPO_ROOT))
from src import rr_norm                                  # the v2 RR features (one implementation for every notebook)
from src import config as _cfg
assert [str(r) for r in _cfg.DS1] == DS1 and [str(r) for r in _cfg.DS2] == DS2, "DS1/DS2 differ from src/config.py"
print("Repo root:", REPO_ROOT.resolve(), "| mode:", MODE, "| sets:", FEATURE_SETS, "| protocols:", PROTOCOLS)
print("xgboost", __import__("xgboost").__version__, "| sklearn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
""")

# ---------------------------------------------------------------- loader (same as notebook 13)
LOADER = (HERE / "build_nb13.py").read_text()
start = LOADER.index('md("""\n## 2. Load the v6 feature table')
end = LOADER.index('md("""\n## 3. Time order')
exec(LOADER[start:end])   # appends the notebook 13 loader cells (markdown + code) unchanged

md(r"""
## 3. Build the feature sets

All new features come from `rr_previous`, `rr_next` and the beat time of the v6 table, per record, in time order. No labels.
""")
code(r"""
V1_COLUMNS = list(FEATURE_COLUMNS)
NOABS = X_features.drop(columns=rr_norm.ABS_RR).reset_index(drop=True)
def v2_table(variant, stat):
    return rr_norm.to_v2(X_features, metadata, fs=360, variant=variant, stat=stat)

TABLES = {"v1": X_features.astype(np.float32), "v1_noabs": NOABS.astype(np.float32),
          "v2_median": v2_table("causal", "median"), "v2": v2_table("causal", "mean"), "v2_global": v2_table("global", "mean")}
TABLES = {k: TABLES[k] for k in FEATURE_SETS}
for k, t in TABLES.items():
    assert len(t) == len(Y)
    assert not t.columns[t.isna().all()].tolist() and (t.nunique() > 1).all(), f"{k}: broken column"
    print(f"{k:>10}: {t.shape[1]} features | missing {t.isna().to_numpy().mean():.4%} | new: {[c for c in t.columns if c not in V1_COLUMNS]}")
assert TABLES["v2"].columns.tolist() == rr_norm.v2_columns(V1_COLUMNS)
XS = {k: t.to_numpy(np.float32) for k, t in TABLES.items()}

# ---- why median fails and mean works: the S records of DS2 ----
V2c = v2_table("causal", "mean"); V2m = v2_table("causal", "median")
REC_TAB = []
for r in DS1 + DS2:
    m = RECORD == r
    nS = int((Y[m] == "S").sum())
    if nS < 30:
        continue
    s = m & (Y == "S")
    REC_TAB.append({"record": r, "set": "DS1" if r in DS1 else "DS2", "S_beats": nS, "S_share_of_record": nS / m.sum(),
                    "S_RR_before / median RR": float(np.nanmedian(V2m.loc[s, "rr_prev_avg"])),
                    "S_RR_before / mean RR": float(np.nanmedian(V2c.loc[s, "rr_prev_avg"])),
                    "N_RR_before / mean RR": float(np.nanmedian(V2c.loc[m & (Y == "N"), "rr_prev_avg"]))})
REC_TAB = pd.DataFrame(REC_TAB).sort_values(["set", "S_beats"], ascending=[True, False])
print("S beats look early (< 1) when RR is divided by the mean, not by the median, in record 232:")
display(REC_TAB.round(2))
""")

code(r"""
# Figure: record 232, first 10 minutes. S is the main rhythm; long pauses (N beats) pull the mean RR up.
r = S_FOCUS_RECORD
rows = np.flatnonzero(RECORD == r); rows = rows[np.argsort(SAMPLE[rows])]
t = SAMPLE[rows] / 360.0
keep = t < 600
rr = X_features.loc[rows, "rr_previous"].to_numpy()
ser = pd.Series(rr, index=pd.to_timedelta(t, unit="s"))
mean5 = ser.rolling("300s", min_periods=1).mean().to_numpy(); med5 = ser.rolling("300s", min_periods=1).median().to_numpy()
fig, ax = plt.subplots(figsize=(9, 3.2))
for c, col in [("N", "#257de0"), ("S", "#f47230")]:
    k = keep & (Y[rows] == c)
    ax.scatter(t[k] / 60, rr[k], s=6, color=col, label=f"{c} beats", alpha=0.7)
ax.plot(t[keep] / 60, mean5[keep], color="black", lw=1.5, label="patient mean RR (5 min)")
ax.plot(t[keep] / 60, med5[keep], color="black", lw=1.5, ls="--", label="patient median RR (5 min)")
ax.set_xlabel("minutes"); ax.set_ylabel("RR before beat (s)"); ax.set_ylim(0, 3)
ax.set_title(f"Record {r}: the median RR is an S interval, the mean is not")
ax.legend(fontsize=8, ncol=2); plt.tight_layout()
FIG_232 = fig
plt.show()
""")

md(r"""
## 4. Notebook 06 model code (unchanged)

Copied from notebook 15: `fit_predict`, temperature scaling, V threshold.
""")
SRC15 = (HERE / "build_nb15.py").read_text()
fn = SRC15[SRC15.index("def softmax_temperature"):SRC15.index("# inner folds over DS1 subjects")]
code(fn + r"""
def inner_assignment(train_idx, seed):
    sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=seed)
    assign = np.full(len(train_idx), -1, dtype=np.int8)
    for j, (_, va) in enumerate(sgkf.split(np.zeros(len(train_idx)), Y[train_idx], GROUPS[train_idx])):
        assign[va] = j
    assert (assign >= 0).all()
    g = GROUPS[train_idx]
    for s in np.unique(g):
        assert len(np.unique(assign[g == s])) == 1
    return assign

def run_split(Xm, train_idx, test_idx, inner, seeds, kind="xgb"):
    # 5 inner fits (seed 42) -> temperature T and V threshold tau; then one final fit per seed -> test probabilities
    oof = np.zeros((len(train_idx), len(CLASS_NAMES)))
    for j in range(N_INNER_FOLDS):
        tr, va = train_idx[inner != j], train_idx[inner == j]
        assert set(GROUPS[tr]).isdisjoint(set(GROUPS[va])) and not set(RECORD[train_idx]) & set(RECORD[test_idx])   # DS2 is record-disjoint (201/202), LOSO subject-disjoint
        oof[inner == j] = fit_predict(kind, Xm[tr], Y[tr], Xm[va], INNER_OOF_SEED)
    logits = to_logits(oof)
    T, at_bound = fit_temperature(logits, Y_IDX[train_idx].astype(int))
    tau = select_v_threshold(Y[train_idx], softmax_temperature(logits, T)[:, V_IDX])
    probs = np.stack([softmax_temperature(to_logits(fit_predict(kind, Xm[train_idx], Y[train_idx], Xm[test_idx], s)), T) for s in seeds])
    return probs, T, tau, at_bound
""")

md(r"""
## 5. Run (cached, resumable)

* **DS2**: train on DS1, test on DS2. Inner folds over DS1 subjects (notebook 15 assignment).
* **LOSO**: 43 folds. Inner folds as notebook 06 (`INNER_SPLIT_SEED + fold`). For `v1` the temperature and τ per fold are checked against notebook 06's `fold_parameters.csv`.

Results are cached in `artifacts/stronger_baseline_20/run_<config>/`, one file per (protocol, set, fold).
""")
code(r"""
config = {"sets": {k: list(t.columns) for k, t in TABLES.items()}, "seeds_ds2": SEEDS_DS2, "seeds_loso": SEEDS_LOSO,
          "hyperparameters": HYPERPARAMETERS, "class_weight_mode": CLASS_WEIGHT_MODE, "n_inner_folds": N_INNER_FOLDS,
          "inner_split_seed": INNER_SPLIT_SEED, "avg_window_s": rr_norm.AVG_WINDOW_S, "local_window_s": rr_norm.LOCAL_WINDOW_S,
          "ds1": DS1, "ds2": DS2, "synthetic": IS_SYNTHETIC, "n_beats": int(len(Y))}
CONFIG_ID = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]
CACHE_DIR = REPO_ROOT / "artifacts" / "stronger_baseline_20" / f"run_{CONFIG_ID}"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
json.dump(config, open(CACHE_DIR / "config.json", "w"), indent=2, default=str)
print("Cache:", CACHE_DIR.resolve())

TRAIN_DS1 = np.flatnonzero(np.isin(RECORD, DS1)); TEST_DS2 = np.flatnonzero(np.isin(RECORD, DS2))
assert len(TRAIN_DS1) + len(TEST_DS2) == len(Y)
_sg = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=INNER_SPLIT_SEED)
INNER_DS1 = np.full(len(TRAIN_DS1), -1, dtype=np.int8)
for j, (_, va) in enumerate(_sg.split(np.zeros(len(TRAIN_DS1)), Y[TRAIN_DS1], GROUPS[TRAIN_DS1])):
    INNER_DS1[va] = j

def folds(prot):
    if prot == "DS2":
        return [("ds2", TRAIN_DS1, TEST_DS2, INNER_DS1, SEEDS_DS2)]
    pool = TRAIN_DS1 if prot == "DS1_LOSO" else np.arange(len(Y))      # DS1_LOSO never touches a DS2 record
    out = []
    for s in sorted(np.unique(GROUPS[pool])):
        te = pool[GROUPS[pool] == s]; tr = pool[GROUPS[pool] != s]
        out.append((s, tr, te, inner_assignment(tr, INNER_SPLIT_SEED + FOLD_OF[s]), SEEDS_LOSO))
    return out

PROBS, PARAMS, FOLD_ROWS = {}, [], {}
t_start = time.time()
for prot in PROTOCOLS:
    F = folds(prot)
    for fset in SETS_OF[prot]:
        P = np.full((len(Y), len(CLASS_NAMES)), np.nan); P_SEED = {}
        n_new = 0
        for i, (name, tr, te, inner, seeds) in enumerate(F):
            path = CACHE_DIR / f"{prot}_{fset}_{name}.npz"
            if not path.exists():
                probs, T, tau, at_bound = run_split(XS[fset], tr, te, inner, seeds)
                np.savez_compressed(path, test_rows=te.astype(np.int32), probs=probs.astype(np.float32), T=T, tau=tau,
                                    at_bound=at_bound, seeds=np.array(seeds), config_id=CONFIG_ID)
                n_new += 1
            d = np.load(path)
            assert str(d["config_id"]) == CONFIG_ID and np.array_equal(d["test_rows"], te)
            P[te] = d["probs"].mean(axis=0); FOLD_ROWS[(prot, name)] = te
            for k, s in enumerate(d["seeds"]):
                P_SEED.setdefault(int(s), np.full((len(Y), len(CLASS_NAMES)), np.nan))[te] = d["probs"][k]
            PARAMS.append({"protocol": prot, "set": fset, "fold": name, "T": float(d["T"]), "tau": float(d["tau"]), "T_at_bound": bool(d["at_bound"])})
            if prot != "DS2" and n_new and (i + 1) % 5 == 0:
                print(f"  {prot} {fset}: {i + 1}/{len(F)} folds | {(time.time() - t_start) / 60:.1f} min", flush=True)
        PROBS[(prot, fset)] = (P, P_SEED)
        print(f"{prot:>4} {fset:>10}: done ({n_new} new fold fits) | {(time.time() - t_start) / 60:.1f} min", flush=True)
PARAMS = pd.DataFrame(PARAMS)
if FIT_TIMES:
    print(f"Mean fit time {np.mean(FIT_TIMES):.1f}s")
""")

code(r"""
# Check: v1 under LOSO must reproduce notebook 06 (same T and tau per fold, M3_XGB)
FP06_PATH = REPO_ROOT / "results" / "2026-11-27_baseline_loso_v6" / "fold_parameters.csv"
CHECK06 = None
if "LOSO" in PROTOCOLS and "v1" in FEATURE_SETS and FP06_PATH.exists() and not IS_SYNTHETIC:
    fp = pd.read_csv(FP06_PATH); fp = fp[fp["model"] == PRIMARY_MODEL].assign(fold=lambda d: d["test_subject"].astype(str))
    ours = PARAMS[(PARAMS["protocol"] == "LOSO") & (PARAMS["set"] == "v1")]
    CHECK06 = ours.merge(fp[["fold", "temperature", "v_threshold"]], on="fold")
    CHECK06["T_rel_diff"] = (CHECK06["T"] / CHECK06["temperature"] - 1).abs()
    CHECK06["tau_diff"] = (CHECK06["tau"] - CHECK06["v_threshold"]).abs()
    assert len(CHECK06) == 43, f"only {len(CHECK06)} folds matched notebook 06"
    print(f"v1 vs notebook 06: max |T diff| {CHECK06['T_rel_diff'].max():.4f} (relative), max |tau diff| {CHECK06['tau_diff'].max():.3f}")
    assert CHECK06["T_rel_diff"].max() <= 0.10 and CHECK06["tau_diff"].max() <= 0.10, "v1 does not reproduce notebook 06"
    print("PASS: v1 reproduces notebook 06 (small differences = library versions).")
else:
    print("Notebook 06 check skipped (LOSO not run, or fold_parameters.csv not found).")
""")

md(r"""
## 6. Results

`Se` = sensitivity (recall), `+P` = positive predictivity (precision). macro-F1 over N, S, V, F. Decision = notebook 06 rule (argmax over N, S, F; V if p(V) ≥ τ). "without 232" removes record 232 from scoring only (not from training).
""")
code(r"""
SUFFIX = "" if MODE == "full" else "_quick"
OUT_DIR = REPO_ROOT / "results" / f"{date.today().isoformat()}_stronger_baseline_20{SUFFIX}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)

def metrics(y, pred, p=None):
    r = {"beats": int(len(y)), "accuracy": float((y == pred).mean())}
    f1s = []
    for c, i in CLASS_INDEX.items():
        tp = int(((y == i) & (pred == i)).sum()); fp = int(((y != i) & (pred == i)).sum()); fn = int(((y == i) & (pred != i)).sum())
        r[f"{c}_Se"] = tp / (tp + fn) if tp + fn else np.nan
        r[f"{c}_+P"] = tp / (tp + fp) if tp + fp else np.nan
        r[f"{c}_F1"] = float(f1(tp, fp, fn))
        if tp + fn:
            f1s.append(r[f"{c}_F1"])
            if p is not None and c != "N":
                r[f"{c}_AP"] = float(average_precision_score(y == i, p[:, i]))
    r["macro_F1"] = float(np.mean(f1s))
    return r

def decide(prot, fset, rows):
    P = PROBS[(prot, fset)][0]
    pred = np.full(len(Y), -1, dtype=np.int8)
    for _, g in PARAMS[(PARAMS["protocol"] == prot) & (PARAMS["set"] == fset)].iterrows():
        te = FOLD_ROWS[(prot, g["fold"])]
        pred[te] = apply_v_threshold(P[te], g["tau"])
    return pred[rows], P[rows]

def eval_rows(prot):
    return {"DS2": TEST_DS2, "DS1_LOSO": TRAIN_DS1}.get(prot, np.arange(len(Y)))

rows_out = []
for prot in PROTOCOLS:
    ev = eval_rows(prot)
    for fset in SETS_OF[prot]:
        pred, P = decide(prot, fset, ev)
        rows_out.append({"protocol": prot, "set": fset, "scope": "all", **metrics(Y_IDX[ev], pred, P)})
        k = RECORD[ev] != S_FOCUS_RECORD
        rows_out.append({"protocol": prot, "set": fset, "scope": f"without {S_FOCUS_RECORD}", **metrics(Y_IDX[ev][k], pred[k], P[k])})
        if prot == "DS2" and len(SEEDS_DS2) > 1:
            for s, Ps in PROBS[(prot, fset)][1].items():
                pp = apply_v_threshold(Ps[ev], float(PARAMS[(PARAMS["protocol"] == prot) & (PARAMS["set"] == fset)]["tau"].iloc[0]))
                rows_out.append({"protocol": prot, "set": fset, "scope": f"seed {s}", **metrics(Y_IDX[ev], pp, Ps[ev])})
RES = pd.DataFrame(rows_out)
RES.to_csv(OUT_DIR / "20_metrics.csv", index=False)

COLS = ["protocol", "set", "macro_F1", "accuracy"] + [f"{c}_{m}" for c in CLASS_NAMES for m in ["Se", "+P", "F1"]] + ["S_AP", "V_AP", "F_AP"]
MAIN = RES[RES["scope"] == "all"][COLS]
display(MAIN.round(3))
print(f"Without record {S_FOCUS_RECORD} (scoring only):")
display(RES[RES["scope"] == f"without {S_FOCUS_RECORD}"][["protocol", "set", "macro_F1", "S_Se", "S_+P", "S_F1", "V_F1", "F_F1"]].round(3))
if len(SEEDS_DS2) > 1:
    sp = RES[RES["scope"].str.startswith("seed")].groupby("set")[["macro_F1", "S_F1"]].agg(lambda v: v.max() - v.min())
    print("DS2 seed-to-seed range (max - min):"); display(sp.round(4))
""")

md(r"""
### 6a. Choose the feature set on DS1 only

LOSO over the 22 DS1 subjects (DS2 records are never used). Rule fixed before the run: highest pooled macro-F1 among the deployable sets; within 0.005 of the best, the simpler set (earlier in the list) wins. The chosen set's DS2 result above is the **held-out test**. The other sets on DS2 are reported for transparency only.
""")
code(r"""
SELECTED_SET = PRIMARY_SET
if "DS1_LOSO" in PROTOCOLS:
    sel_rows = []
    for fset in SETS_OF["DS1_LOSO"]:
        P = PROBS[("DS1_LOSO", fset)][0]; pred = np.full(len(Y), -1, dtype=np.int8)
        for _, g in PARAMS[(PARAMS["protocol"] == "DS1_LOSO") & (PARAMS["set"] == fset)].iterrows():
            te = FOLD_ROWS[("DS1_LOSO", g["fold"])]; pred[te] = apply_v_threshold(P[te], g["tau"])
        m = metrics(Y_IDX[TRAIN_DS1], pred[TRAIN_DS1], P[TRAIN_DS1])
        sel_rows.append({"set": fset, **{k: m[k] for k in ["macro_F1", "S_F1", "V_F1", "F_F1", "S_AP"]}})
    SELECTION = pd.DataFrame(sel_rows)
    best = SELECTION["macro_F1"].max()
    SELECTED_SET = SELECTION[SELECTION["macro_F1"] >= best - SELECTION_TIE]["set"].iloc[0]
    display(SELECTION.round(3))
    print(f"Chosen on DS1 only: {SELECTED_SET} (rule: max macro-F1, ties within {SELECTION_TIE} -> simpler set)")
    if SELECTED_SET != PRIMARY_SET:
        print(f"NOTE: DS1 picks {SELECTED_SET}, not {PRIMARY_SET}. Report {SELECTED_SET} as the held-out DS2 result.")
    PRIMARY_SET = SELECTED_SET
else:
    SELECTION = None
    print("Quick mode: no DS1-only selection, showing", PRIMARY_SET)
""")

md(r"""
### Paired bootstrap: each set − `v1`

Resamples patients (DS2: the 22 records; LOSO: the 43 subjects), same resamples for every set. A CI that excludes 0 means the change holds across patients, not just in one record.
""")
code(r"""
def unit_codes(prot, ev):
    u = RECORD[ev] if prot == "DS2" else GROUPS[ev]
    names = np.unique(u)
    return np.searchsorted(names, u), len(names)

def counts(y, pred, g, G):
    out = {}
    for c, i in CLASS_INDEX.items():
        yt, yp = y == i, pred == i
        out[c] = tuple(np.bincount(g[m], minlength=G).astype(float) for m in (yt & yp, ~yt & yp, yt & ~yp))
    return out

def boot_f1(cnt, W):
    out = {}
    for c in CLASS_NAMES:
        tp, fp, fn = (W @ x for x in cnt[c])
        v = f1(tp, fp, fn); v[(tp + fn) == 0] = np.nan; out[f"{c}_F1"] = v
    out["macro_F1"] = np.nanmean(np.stack([out[f"{c}_F1"] for c in CLASS_NAMES]), axis=0)
    return out

ci_rows = []
rng = np.random.default_rng(BOOTSTRAP_SEED)
for prot in PROTOCOLS:
    ev = eval_rows(prot); g, G = unit_codes(prot, ev)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(BOOTSTRAP_REPS)]).astype(float)
    B = {fset: boot_f1(counts(Y_IDX[ev], decide(prot, fset, ev)[0], g, G), W) for fset in SETS_OF[prot]}
    for fset in SETS_OF[prot]:
        for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]:
            point = float(MAIN[(MAIN["protocol"] == prot) & (MAIN["set"] == fset)][m].iloc[0])
            base = float(MAIN[(MAIN["protocol"] == prot) & (MAIN["set"] == BASE_SET)][m].iloc[0])
            lo, hi = np.nanpercentile(B[fset][m], [2.5, 97.5])
            d = B[fset][m] - B[BASE_SET][m]
            ci_rows.append({"protocol": prot, "set": fset, "metric": m, "point": point, "ci_low": lo, "ci_high": hi,
                            "delta_vs_v1": point - base, "delta_ci_low": np.nanpercentile(d, 2.5), "delta_ci_high": np.nanpercentile(d, 97.5),
                            "units": G})
CI = pd.DataFrame(ci_rows)
CI.to_csv(OUT_DIR / "20_bootstrap_ci.csv", index=False)
display(CI[CI["metric"].isin(["macro_F1", "S_F1"])].round(3))
""")

md(r"""
### Per-record S detection on DS2

Which records gain? S Se per record (records with ≥ 30 S beats), plus false alarms: beats wrongly called S, and beats wrongly called F (watch this: a model that stops using absolute RR can confuse N with F in some records).
""")
code(r"""
pr = []
for r in DS2:
    m = RECORD[TEST_DS2] == r
    row = {"record": r, "S_beats": int((Y[TEST_DS2][m] == "S").sum())}
    for fset in FEATURE_SETS:
        pred = decide("DS2", fset, TEST_DS2)[0][m]; y = Y_IDX[TEST_DS2][m]
        row[f"S_Se_{fset}"] = float((pred[y == 1] == 1).mean()) if (y == 1).any() else np.nan
        row[f"S_false_alarms_{fset}"] = int(((pred == 1) & (y != 1)).sum())
        row[f"F_false_alarms_{fset}"] = int(((pred == 3) & (y != 3)).sum())
    pr.append(row)
PER_REC = pd.DataFrame(pr).sort_values("S_beats", ascending=False)
PER_REC.to_csv(OUT_DIR / "20_per_record_S_ds2.csv", index=False)
display(PER_REC[PER_REC["S_beats"] >= 30].round(2))
print("Records with the most S false alarms under", PRIMARY_SET, ":")
display(PER_REC.sort_values(f"S_false_alarms_{PRIMARY_SET}", ascending=False).head(5)[["record", "S_beats", f"S_false_alarms_{BASE_SET}", f"S_false_alarms_{PRIMARY_SET}"]])
print("Records with the most F false alarms under", PRIMARY_SET, ":")
display(PER_REC.sort_values(f"F_false_alarms_{PRIMARY_SET}", ascending=False).head(5)[["record", f"F_false_alarms_{BASE_SET}", f"F_false_alarms_{PRIMARY_SET}"]])
""")

md("## 7. Save and summarize")
code(r"""
REC_TAB.to_csv(OUT_DIR / "20_rr_mean_vs_median_by_record.csv", index=False)
PARAMS.to_csv(OUT_DIR / "20_fold_parameters.csv", index=False)
FIG_232.savefig(OUT_DIR / "20_record232_rr.png", dpi=200, bbox_inches="tight"); FIG_232.savefig(OUT_DIR / "20_record232_rr.pdf", bbox_inches="tight")
if CHECK06 is not None:
    CHECK06.to_csv(OUT_DIR / "20_check_vs_nb06.csv", index=False)

def get(prot, fset, m, scope="all"):
    v = RES[(RES["protocol"] == prot) & (RES["set"] == fset) & (RES["scope"] == scope)][m]
    return float(v.iloc[0]) if len(v) else None
def dci(prot, fset, m):
    r = CI[(CI["protocol"] == prot) & (CI["set"] == fset) & (CI["metric"] == m)].iloc[0]
    return f"{r['delta_vs_v1']:+.3f} [{r['delta_ci_low']:+.3f}, {r['delta_ci_high']:+.3f}]"

summary = {"notebook": "20_stronger_baseline", "mode": MODE, "config_id": CONFIG_ID, "synthetic": IS_SYNTHETIC,
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "feature_sets": {k: list(t.columns) for k, t in TABLES.items()}, "primary_set": PRIMARY_SET,
           "results": {f"{p}/{s}": {m: get(p, s, m) for m in ["macro_F1", "S_F1", "S_Se", "S_+P", "V_F1", "F_F1", "S_AP"]}
                       for p in PROTOCOLS for s in SETS_OF[p]},
           "selected_on_ds1": SELECTED_SET, "selection_table": None if SELECTION is None else SELECTION.to_dict("records"),
           "check_vs_nb06": None if CHECK06 is None else {"max_T_rel_diff": float(CHECK06["T_rel_diff"].max()), "max_tau_diff": float(CHECK06["tau_diff"].max())},
           "versions": {"xgboost": __import__("xgboost").__version__, "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
json.dump(summary, open(OUT_DIR / "20_run_summary.json", "w"), indent=2, default=str)

lines = [f"# Notebook 20: stronger no-label baseline ({MODE})", "",
         f"Config `{CONFIG_ID}`. Model {PRIMARY_MODEL}, notebook 06 pipeline. Set chosen on DS1 only: `{PRIMARY_SET}`.", "",
         "| protocol | set | macro-F1 | S Se | S +P | S-F1 | V-F1 | F-F1 | S-F1 without 232 |", "|---|---|---|---|---|---|---|---|---|"]
for p in PROTOCOLS:
    for s in SETS_OF[p]:
        lines.append(f"| {p} | {s} | {get(p, s, 'macro_F1'):.3f} | {get(p, s, 'S_Se'):.3f} | {get(p, s, 'S_+P'):.3f} | {get(p, s, 'S_F1'):.3f} | "
                     f"{get(p, s, 'V_F1'):.3f} | {get(p, s, 'F_F1'):.3f} | {get(p, s, 'S_F1', f'without {S_FOCUS_RECORD}'):.3f} |")
if SELECTION is not None:
    lines += ["", f"**Chosen on DS1 only (LOSO over 22 DS1 subjects): `{SELECTED_SET}`.** DS1 macro-F1: " +
              ", ".join(f"{r['set']} {r['macro_F1']:.3f}" for _, r in SELECTION.iterrows()) + ". Its DS2 row above is the held-out test."]
    SELECTION.to_csv(OUT_DIR / "20_selection_ds1_loso.csv", index=False)
lines += ["", f"Paired Δ vs v1 (bootstrap over patients, 95% CI):"]
for p in [q for q in PROTOCOLS if PRIMARY_SET in SETS_OF[q]]:
    lines.append(f"* {p} `{PRIMARY_SET}`: macro-F1 {dci(p, PRIMARY_SET, 'macro_F1')}, S-F1 {dci(p, PRIMARY_SET, 'S_F1')}")
if CHECK06 is not None:
    lines.append(f"\nv1 reproduces notebook 06: max |T diff| {CHECK06['T_rel_diff'].max():.4f}, max |τ diff| {CHECK06['tau_diff'].max():.3f}.")
(OUT_DIR / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nSaved to", OUT_DIR.resolve())
""")

md(r"""
## 8. How to read this

* **Section 6a is the main result.** The set chosen on DS1 only is tested once on DS2. If it does not beat `v1` there, no label-free RR normalization improves the baseline under a clean protocol, and `v1` stays the baseline (`FEATURE_VERSION = "v1"` in notebooks 15, 17, 18).
* `v2` vs `v2_median` on DS2 shows *why* the published S-F1 is higher: dividing by the **mean** RR rescues record 232 (section 3 table and figure), where S is the majority rhythm. DS1 has no such record, so a DS1-only choice cannot see this. Report it as an explained, disclosed analysis.
* `v2` (past beats only) and `v2_global` (whole recording) side by side show how much using future beats adds.
* Compare `S-F1 without 232` and the F false alarms: outside 232 the RR variants do not help S and add N→F errors.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = HERE.parent / "notebooks" / "20_stronger_baseline.ipynb"
nbf.write(nb, out)
print("Wrote", out)
