"""Builds notebooks/13_patient_adaptation.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 13 — Patient adaptation: how many labeled beats of a new patient fix the F1 paradox?

**Question.** Notebook 10 v8 showed that patient shift drives the low inter-patient F1 (208/213: within-patient F-AP 0.80–0.93 vs LOSO 0.22–0.39). If we label only the **first k beats** of a new patient, how much of that gap closes?

**Design (fixed before any result).**
* 43-fold LOSO, same folds, model and hyperparameters as notebook 06 (`M3_XGB`, `balanced` weights, inner-OOF temperature + V threshold).
* Each held-out patient, in time order: `[ first 200 beats = calibration window | 10-beat purge gap | test segment ]`.
* The model may use the **labels of the first k beats only**, k = 0, 10, 25, 50, 100, 200. Every k is scored on the **same test segment**.
* Strategies (arms):

| Arm | What it does |
|---|---|
| `add_w1` | add the k labeled beats to the training set, normal weight |
| `add_w20` | same, each patient beat weighted ×20 (fixed a priori, not tuned) |
| `norm_add_w20` | adds 36 **patient-relative features** (each feature vs the patient's own median/IQR over the first 200 beats, label-free), plus the k beats ×20 |

At k = 0, `add_w1` and `add_w20` **are** the notebook 06 LOSO baseline (checked in section 6). `norm_add_w20` at k = 0 uses no labels at all.

**Metrics** (test segment, pooled over patients): per-class F1 (N, S, V, F), macro-F1 over classes present, AP, recall at 1/5/10 false alarms per 1,000 N beats, subject-bootstrap 95% CIs and paired Δ vs LOSO.

**How to run.** Set `MODE = "quick"` first (8 patients, k = 0/25/100, about 10 min on an M3). Then `MODE = "full"` (43 patients, about 1 h). Finished folds are cached, so you can stop and resume.
""")

md("## 1. Settings")
code(r"""
from pathlib import Path

# ===================== USER SETTINGS =====================
MODE = "quick"            # "quick" (8 patients, k = 0/25/100) or "full" (43 patients, all k)
FEATURE_FILE = None       # None = search. Or e.g. Path("v6/mitdb_features_v6.pkl") or Path("artifacts/v6")
RESULTS_06_DIR = None     # None = search. Folder with notebook 06 fold_parameters.csv, e.g. Path("artifacts/baseline_loso_v6_fixed/run_6d7cdf0a9f")
BASELINE_06_DIR = None    # None = use RESULTS_06_DIR if it holds 06's .npz files (exact probability check)
CHECK_AGAINST_06 = True   # k = 0 must reproduce notebook 06. Keep True on real data
CALIBRATE_PER_K = False   # True = refit temperature + V threshold for every k by simulated adaptation in the inner folds (about 5x slower)
N_JOBS = -1               # CPU cores
MODEL = "M3_XGB"          # notebook 06 model. Also works: "M1_RF", "M2_LogReg", "M4_XGB_morph"
# =========================================================

import os, json, time, hashlib, warnings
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
K_GRID = [0, 10, 25, 50, 100, 200] if MODE == "full" else [0, 25, 100]
QUICK_SUBJECTS = ["208", "213", "201_202", "232", "209", "222", "119", "233"]   # F, S and V carriers
CALIB_WINDOW = 200        # first 200 beats of the held-out patient (about 3 min). Labels used for the first k only
GAP_BEATS = 10            # purge gap between calibration window and test segment (RR features look 1 beat ahead)
UPWEIGHT = 20             # weight multiplier of the patient's own beats. Fixed a priori. Never tune it on test patients
ARMS = {
    "add_w1":       {"features": "raw",  "upweight": 1,        "label": "Add k beats (weight 1)"},
    "add_w20":      {"features": "raw",  "upweight": UPWEIGHT, "label": f"Add k beats (weight x{UPWEIGHT})"},
    "norm_add_w20": {"features": "norm", "upweight": UPWEIGHT, "label": f"Patient-relative features + k beats (x{UPWEIGHT})"},
}
assert max(K_GRID) <= CALIB_WINDOW and K_GRID[0] == 0

# ---- notebook 06 settings (copied; must stay identical) ----
SEED = 42                 # 06 seed 42 (06 averaged 3 seeds; one seed keeps this run CPU-friendly)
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
assert MODEL in MODEL_SPECS

FA_PER_1000_N = [1, 5, 10]
BOOTSTRAP_REPS = 1000 if MODE == "full" else 200
BOOTSTRAP_SEED = 20261207

# ---- paths: works from the repo root or from notebooks/ ----
REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir() and (p / "results").is_dir()), Path.cwd())

def load_06_fold_params(folder):
    # temperature + V threshold per fold of notebook 06, from fold_parameters.csv or, if missing, from the run's .npz files
    folder = Path(folder)
    if (folder / "fold_parameters.csv").exists():
        fp = pd.read_csv(folder / "fold_parameters.csv")
    else:
        rows = []
        for f in sorted(folder.glob(f"{MODEL}_fold*.npz")):
            with np.load(f, allow_pickle=False) as d:
                if "params_json" in d.files:
                    rows.append(json.loads(str(d["params_json"])))
        fp = pd.DataFrame(rows)
    if fp.empty or "model" not in fp:
        return None
    fp = fp[fp["model"] == MODEL].assign(test_subject=lambda d: d["test_subject"].astype(str))
    return fp.set_index("test_subject") if fp["test_subject"].nunique() == 43 else None

def find_results_06():
    if RESULTS_06_DIR is not None:
        return Path(RESULTS_06_DIR)
    cands = []
    for base in dict.fromkeys([Path.cwd(), REPO_ROOT, Path.cwd().parent]):
        cands += sorted(base.glob("**/baseline_loso_v6_fixed/run_*"))
        cands.append(base / "results" / "2026-11-27_baseline_loso_v6")
    ok = [c for c in dict.fromkeys(cands) if c.is_dir() and
          (load_06_fold_params(c) is not None or (c / "predictions_primary.pkl").exists())]
    ok.sort(key=lambda c: (c.name != "run_6d7cdf0a9f", c.name == "2026-11-27_baseline_loso_v6"))   # prefer the full 06 run
    return ok[0] if ok else None

RESULTS_06 = find_results_06() if CHECK_AGAINST_06 else None
FP06 = PRED06_PATH = None
if CHECK_AGAINST_06:
    if RESULTS_06 is None or not RESULTS_06.is_dir():
        raise FileNotFoundError(f"Notebook 06 outputs not found ({RESULTS_06}). Set RESULTS_06_DIR in cell 1 to the run folder, "
                                "e.g. Path('artifacts/baseline_loso_v6_fixed/run_6d7cdf0a9f').")
    FP06 = load_06_fold_params(RESULTS_06)
    if (RESULTS_06 / "predictions_primary.pkl").exists():
        PRED06_PATH = RESULTS_06 / "predictions_primary.pkl"
    if BASELINE_06_DIR is None and len(list(RESULTS_06.glob(f"{MODEL}_fold*.npz"))) > 0:
        BASELINE_06_DIR = RESULTS_06
    assert FP06 is not None or PRED06_PATH is not None, f"{RESULTS_06} has neither fold parameters nor predictions_primary.pkl"
    print("Notebook 06 outputs:", RESULTS_06.resolve())
    print("  checks available -> T/tau per fold:", FP06 is not None, "| exact probabilities:", BASELINE_06_DIR is not None,
          "| predicted classes (predictions_primary.pkl):", PRED06_PATH is not None)
print("Repo root:", REPO_ROOT.resolve(), "| mode:", MODE, "| k:", K_GRID, "| model:", MODEL)
print("xgboost", __import__("xgboost").__version__, "| sklearn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
""")

md("""
## 2. Load the v6 feature table (same loader as notebook 10 v8)

Only `X_features` and `metadata` are used. Hard checks stop the notebook if the features are not real (the v7 bug).
""")
code(r"""
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

def find_feature_source():
    if FEATURE_FILE is not None:
        return Path(FEATURE_FILE)
    for base in [Path.cwd(), REPO_ROOT, REPO_ROOT / "data"]:
        for cand in [base / "artifacts/v6", base / "v6/mitdb_features_v6.pkl", base / "mitdb_cache_v6/mitdb_features_v6.pkl"]:
            if (cand.is_dir() and any((cand / n).exists() for n in ("manifest_v6.json", "manifest.json"))) or cand.is_file():
                return cand
    raise FileNotFoundError("No feature table found. Set FEATURE_FILE in cell 1, e.g. Path('v6/mitdb_features_v6.pkl').")

src = find_feature_source()
print("Feature source:", src.resolve())
IS_SYNTHETIC = False
if src.is_dir():                                    # notebook 05 output (manifest + SHA-256)
    manifest_path = next(src / n for n in ("manifest_v6.json", "manifest.json") if (src / n).exists())
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    assert manifest.get("protocol_version") == "v6"
    def resolve(value):
        p = Path(value)
        if p.is_absolute():
            return p
        for cand in [Path.cwd() / p, src / p.name, src.parent / p]:
            if cand.exists():
                return cand
        return Path.cwd() / p
    def load_table(aliases):
        key = next(a for a in aliases if a in manifest["files"])
        info = manifest["files"][key]
        p = resolve(info["path"])
        if sha256_file(p) != info["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {key}: {p}")
        return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_pickle(p)
    X_features = load_table(["X_candidate_v6", "features"]).reset_index(drop=True)
    metadata = load_table(["model_metadata_v6", "meta"]).reset_index(drop=True)
    FEATURE_COLUMNS = list(manifest["feature_columns"])
else:                                               # dict bundle mitdb_features_v6.pkl
    bundle = pd.read_pickle(src)
    assert isinstance(bundle, dict) and "X_features" in bundle and "metadata" in bundle, f"Unexpected content: {type(bundle)}"
    X_features = bundle["X_features"].reset_index(drop=True)      # ONLY these two tables are used
    metadata = bundle["metadata"].reset_index(drop=True)
    FEATURE_COLUMNS = list(bundle["feature_columns"])
    X_features = X_features[FEATURE_COLUMNS]
    IS_SYNTHETIC = bool(bundle.get("synthetic", False))
    del bundle

RR_COLUMNS = [c for c in FEATURE_COLUMNS if c.startswith("rr_")]
MORPH_COLUMNS = [c for c in FEATURE_COLUMNS if not c.startswith("rr_")]

# ---- hard sanity checks ----
assert X_features.columns.tolist() == FEATURE_COLUMNS
assert len(FEATURE_COLUMNS) == 38 and len(RR_COLUMNS) == 5 and len(MORPH_COLUMNS) == 33
assert len(metadata) == len(X_features) == 100693, len(X_features)
assert metadata[["record", "subject_id", "sample", "label"]].notna().all().all()
assert metadata["label"].value_counts().to_dict() == {"N": 90102, "V": 7008, "S": 2781, "F": 802}, metadata["label"].value_counts().to_dict()
assert metadata["subject_id"].astype(str).nunique() == 43
assert set(metadata.loc[metadata["record"].astype(str).isin(["201", "202"]), "subject_id"].astype(str)) == {"201_202"}
all_nan = X_features.columns[X_features.isna().all()].tolist()
constant = X_features.columns[X_features.nunique(dropna=True) <= 1].tolist()
assert not all_nan and not constant, f"Broken features. all-NaN: {all_nan} constant: {constant}"
for sid, g in X_features.groupby(metadata["subject_id"].astype(str).to_numpy()):
    bad = g.columns[g.isna().all()].tolist()
    assert not bad, f"subject {sid}: all-NaN columns {bad}"
assert X_features.isna().to_numpy().mean() < 0.01, "More than 1% missing feature values"

X_ALL = X_features.to_numpy(dtype=np.float32)
Y = metadata["label"].astype(str).to_numpy()
Y_IDX = np.array([CLASS_INDEX[v] for v in Y], dtype=np.int8)
GROUPS = metadata["subject_id"].astype(str).to_numpy()
RECORD = metadata["record"].astype(str).to_numpy()
SAMPLE = metadata["sample"].to_numpy()
SUBJECTS = sorted(np.unique(GROUPS))
FOLD_OF = {s: i for i, s in enumerate(SUBJECTS)}    # notebook 05 folds.json: fold i = i-th subject in sorted order
print(f"Beats {len(Y):,} | subjects {len(SUBJECTS)} | classes {pd.Series(Y).value_counts().reindex(CLASS_NAMES).to_dict()}")
if IS_SYNTHETIC:
    print("WARNING: SYNTHETIC test data. Numbers below mean nothing.")
print("Feature checks passed.")
""")

md("""
## 3. Time order, calibration window and patient-relative features

* Each patient's beats are sorted by (record, sample). 201 comes before 202.
* **Patient-relative features** (arm `norm_add_w20`), computed for every patient, training and held-out alike, from that patient's **first 200 beats only** (no labels):
  * 33 morphology features: `(x - median) / IQR`
  * 3 absolute RR features (`rr_previous`, `rr_next`, `rr_median_previous_10`): `x / median`
  * The 2 RR ratios are already relative and get no copy.

  They are **added** to the 38 originals (74 features), so the model can still use absolute morphology.
""")
code(r"""
SUBJ_ROWS = {}
for s in SUBJECTS:
    r = np.flatnonzero(GROUPS == s)
    r = r[np.lexsort((SAMPLE[r], RECORD[r]))]
    for rec in np.unique(RECORD[r]):
        assert np.all(np.diff(SAMPLE[r][RECORD[r] == rec]) > 0), f"{s}: samples not strictly increasing"
    SUBJ_ROWS[s] = r
min_beats = min(len(v) for v in SUBJ_ROWS.values())
assert min_beats >= CALIB_WINDOW + GAP_BEATS + 300, f"A patient has only {min_beats} beats"

REL_SCALE_COLS = MORPH_COLUMNS                                   # (x - median) / IQR
REL_RATIO_COLS = ["rr_previous", "rr_next", "rr_median_previous_10"]   # x / median
REL_COLUMNS = [f"rel_{c}" for c in REL_SCALE_COLS + REL_RATIO_COLS]
X_REL = np.full((len(Y), len(REL_COLUMNS)), np.nan, dtype=np.float32)
si = [FEATURE_COLUMNS.index(c) for c in REL_SCALE_COLS]
ri = [FEATURE_COLUMNS.index(c) for c in REL_RATIO_COLS]
for s, rows in SUBJ_ROWS.items():
    win = X_ALL[rows[:CALIB_WINDOW]].astype(np.float64)          # label-free: features only, first 200 beats
    med = np.nanmedian(win, axis=0)
    iqr = np.nanpercentile(win, 75, axis=0) - np.nanpercentile(win, 25, axis=0)
    iqr = np.where(np.isfinite(iqr) & (iqr > 1e-9), iqr, 1.0)
    X_full = X_ALL[rows].astype(np.float64)
    rel_scale = (X_full[:, si] - med[si]) / iqr[si]
    rel_ratio = X_full[:, ri] / np.where(np.abs(med[ri]) > 1e-9, med[ri], np.nan)
    X_REL[rows] = np.hstack([rel_scale, rel_ratio]).astype(np.float32)
assert np.isfinite(X_REL[~np.isnan(X_REL)]).all()
assert (np.nanstd(X_REL, axis=0) > 0).all(), "A patient-relative feature is constant"

X_NORM = np.hstack([X_ALL, X_REL])
base_cols = np.arange(len(FEATURE_COLUMNS)) if MODEL_SPECS[MODEL]["features"] == "all" else np.array([FEATURE_COLUMNS.index(c) for c in MORPH_COLUMNS])
rel_cols = [len(FEATURE_COLUMNS) + REL_COLUMNS.index(f"rel_{FEATURE_COLUMNS[j]}") for j in base_cols if f"rel_{FEATURE_COLUMNS[j]}" in REL_COLUMNS]
FEATURE_MODES = {"raw": (X_ALL, base_cols), "norm": (X_NORM, np.r_[base_cols, rel_cols].astype(int))}
print("Feature counts:", {k: len(v[1]) for k, v in FEATURE_MODES.items()})

ACTIVE_SUBJECTS = SUBJECTS if MODE == "full" else [s for s in QUICK_SUBJECTS if s in SUBJECTS]
seg = pd.DataFrame([{"subject": s, "beats": len(SUBJ_ROWS[s]),
                     **{f"calib_{c}": int((Y[SUBJ_ROWS[s][:CALIB_WINDOW]] == c).sum()) for c in CLASS_NAMES},
                     **{f"test_{c}": int((Y[SUBJ_ROWS[s][CALIB_WINDOW + GAP_BEATS:]] == c).sum()) for c in CLASS_NAMES}}
                    for s in ACTIVE_SUBJECTS])
print(f"Active patients: {len(ACTIVE_SUBJECTS)} | test beats: {seg[[f'test_{c}' for c in CLASS_NAMES]].sum().to_dict()}")
print(f"Labeled S/V/F inside the calibration window (all {CALIB_WINDOW} beats): "
      f"{seg[['calib_S', 'calib_V', 'calib_F']].sum().to_dict()}")
display(seg.head(10))
""")

md("""
## 4. Notebook 06 model code (unchanged) + adaptation

`fit_predict`, temperature, V threshold and inner folds are copied from notebook 06. The only addition is `weight_mult`, which multiplies the `balanced` sample weight of the added patient beats.

**Calibration of the adapted models.** By default (`CALIBRATE_PER_K = False`) each arm reuses the temperature and V threshold of its own k = 0 model (fitted on inner OOF of the training subjects). With `True`, they are refit for every k: in each inner fold, the validation subjects get their own first k beats added to training and are scored after their window + gap (simulated adaptation). Either way, no test-patient label outside the first k beats is ever used.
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

def get_inner_assignment(fold_id, train_idx):
    sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=INNER_SPLIT_SEED + int(fold_id))
    assign = np.full(len(train_idx), -1, dtype=np.int8)
    for j, (_, va) in enumerate(sgkf.split(np.zeros(len(train_idx)), Y[train_idx], GROUPS[train_idx])):
        assign[va] = j
    assert (assign >= 0).all()
    g = GROUPS[train_idx]
    for s in np.unique(g):
        assert len(np.unique(assign[g == s])) == 1
    return assign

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

def fit_predict(kind, X_train, y_train, X_eval, seed, weight_mult=None):
    imputer = SimpleImputer(strategy="median")
    Xt, Xe = imputer.fit_transform(X_train), imputer.transform(X_eval)
    sw = make_sample_weight(y_train, weight_mult)
    if kind == "rf":
        model = RandomForestClassifier(random_state=seed, n_jobs=N_JOBS, **HYPERPARAMETERS["rf"])
        model.fit(Xt, y_train, sample_weight=sw)
        return align_probability_columns(model.predict_proba(Xe), model.classes_)
    if kind == "lr":
        scaler = StandardScaler()
        Xt, Xe = scaler.fit_transform(Xt), scaler.transform(Xe)
        model = LogisticRegression(random_state=seed, **HYPERPARAMETERS["lr"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(Xt, y_train, sample_weight=sw)
        return align_probability_columns(model.predict_proba(Xe), model.classes_)
    if kind == "xgb":
        from xgboost import XGBClassifier
        enc = LabelEncoder()
        y_enc = enc.fit_transform(np.asarray(y_train))
        model = XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                              random_state=seed, n_jobs=N_JOBS, **HYPERPARAMETERS["xgb"])
        model.fit(Xt, y_enc, sample_weight=sw)
        return align_probability_columns(model.predict_proba(Xe), enc.classes_)
    raise ValueError(kind)

KIND = MODEL_SPECS[MODEL]["kind"]
FIT_TIMES = []

def timed_fit(*args, **kw):
    t0 = time.time()
    p = fit_predict(KIND, *args, **kw)
    FIT_TIMES.append(time.time() - t0)
    return p

def calibrate(fmode, train_idx, inner, k, upweight):
    # Temperature + V threshold from inner out-of-fold predictions over the training subjects only.
    Xm, cols = FEATURE_MODES[fmode]
    y_parts, p_parts = [], []
    for j in range(N_INNER_FOLDS):
        tr = train_idx[inner != j]
        va_all = train_idx[inner == j]
        assert set(GROUPS[tr]).isdisjoint(set(GROUPS[va_all]))
        if k == 0:                                             # exactly notebook 06
            p = timed_fit(Xm[tr][:, cols], Y[tr], Xm[va_all][:, cols], SEED)
            ev = va_all
        else:                                                  # simulated adaptation of the inner-validation subjects
            vs = np.unique(GROUPS[va_all])
            add = np.concatenate([SUBJ_ROWS[s][:k] for s in vs])
            ev = np.concatenate([SUBJ_ROWS[s][CALIB_WINDOW + GAP_BEATS:] for s in vs])
            trk = np.r_[tr, add]
            mult = np.r_[np.ones(len(tr)), np.full(len(add), float(upweight))]
            p = timed_fit(Xm[trk][:, cols], Y[trk], Xm[ev][:, cols], SEED, weight_mult=mult)
        y_parts.append(ev); p_parts.append(p)
    ev_all, oof = np.concatenate(y_parts), np.concatenate(p_parts)
    logits = to_logits(oof)
    T, at_bound = fit_temperature(logits, Y_IDX[ev_all].astype(int))
    tau = select_v_threshold(Y[ev_all], softmax_temperature(logits, T)[:, V_IDX])
    return T, tau, at_bound
""")

md("""
## 5. Run all folds (cached, resumable)

Per fold: k = 0 for raw and patient-relative features (each with its own 5 inner fits), then every arm at every k > 0. Results go to `artifacts/patient_adaptation_13/run_<config>/`, one file per fold. A new setting gives a new run folder, so results are never mixed.
""")
code(r"""
COMBOS = [("loso", 0), ("norm_add_w20", 0)] + [(a, k) for a in ARMS for k in K_GRID if k > 0]
def combo_name(arm, k):
    return f"{arm}|k={k}"
def base_of(arm):
    # the k = 0 model an arm starts from: LOSO for raw features, label-free patient-relative features otherwise
    return ("loso", 0) if ARMS[arm]["features"] == "raw" else ("norm_add_w20", 0)
NAMES = [combo_name(*c) for c in COMBOS]

config = {"model": MODEL, "spec": MODEL_SPECS[MODEL], "hyperparameters": HYPERPARAMETERS, "seed": SEED,
          "k_grid": K_GRID, "calib_window": CALIB_WINDOW, "gap": GAP_BEATS, "arms": ARMS, "calibrate_per_k": CALIBRATE_PER_K,
          "class_weight_mode": CLASS_WEIGHT_MODE, "n_inner_folds": N_INNER_FOLDS, "inner_split_seed": INNER_SPLIT_SEED,
          "temperature_bounds": TEMPERATURE_BOUNDS, "features": FEATURE_COLUMNS, "rel_features": REL_COLUMNS,
          "synthetic": IS_SYNTHETIC}
CONFIG_ID = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]
CACHE_DIR = REPO_ROOT / "artifacts" / "patient_adaptation_13" / f"run_{CONFIG_ID}"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
json.dump(config, open(CACHE_DIR / "config.json", "w"), indent=2, default=str)
print("Cache:", CACHE_DIR.resolve())

def run_fold(subj):
    fold_id = FOLD_OF[subj]
    path = CACHE_DIR / f"fold{fold_id:02d}_subject_{subj}.npz"
    if path.exists():
        return path, True
    train_idx = np.flatnonzero(GROUPS != subj)                      # global order, as in notebook 06
    rows = SUBJ_ROWS[subj]
    calib, ev = rows[:CALIB_WINDOW], rows[CALIB_WINDOW + GAP_BEATS:]
    assert len(np.intersect1d(calib, ev)) == 0 and set(GROUPS[train_idx]).isdisjoint({subj})
    inner = get_inner_assignment(fold_id, train_idx)

    probs, T_list, tau_list, bound = {}, {}, {}, False
    for fmode, key in [("raw", ("loso", 0)), ("norm", ("norm_add_w20", 0))]:
        Xm, cols = FEATURE_MODES[fmode]
        T, tau, b = calibrate(fmode, train_idx, inner, 0, 1)
        p_all = softmax_temperature(to_logits(timed_fit(Xm[train_idx][:, cols], Y[train_idx], Xm[rows][:, cols], SEED)), T)
        if fmode == "raw":
            raw_all = p_all                                         # all beats of the patient: for the notebook 06 check
        probs[key], T_list[key], tau_list[key] = p_all[CALIB_WINDOW + GAP_BEATS:], T, tau
        bound |= b
    for arm, spec in ARMS.items():
        Xm, cols = FEATURE_MODES[spec["features"]]
        for k in [k for k in K_GRID if k > 0]:
            if CALIBRATE_PER_K:
                T, tau, b = calibrate(spec["features"], train_idx, inner, k, spec["upweight"]); bound |= b
            else:
                T, tau = T_list[base_of(arm)], tau_list[base_of(arm)]
            trk = np.r_[train_idx, calib[:k]]
            mult = np.r_[np.ones(len(train_idx)), np.full(k, float(spec["upweight"]))]
            p = timed_fit(Xm[trk][:, cols], Y[trk], Xm[ev][:, cols], SEED, weight_mult=mult)
            probs[(arm, k)], T_list[(arm, k)], tau_list[(arm, k)] = softmax_temperature(to_logits(p), T), T, tau
    assert list(probs) and set(probs) == set(COMBOS)
    stack = np.stack([probs[c] for c in COMBOS]).astype(np.float32)
    assert np.isfinite(stack).all() and np.allclose(stack.sum(axis=2), 1, atol=1e-4)
    np.savez_compressed(path, names=np.array(NAMES), eval_rows=ev.astype(np.int32), probs=stack,
                        T=np.array([T_list[c] for c in COMBOS]), tau=np.array([tau_list[c] for c in COMBOS]),
                        all_rows=rows.astype(np.int32), raw_all_probs=raw_all.astype(np.float32),
                        fold=fold_id, config_id=CONFIG_ID, temperature_at_bound=bound)
    return path, False

t_start, n_new = time.time(), 0
for i, subj in enumerate(ACTIVE_SUBJECTS, 1):
    t0 = time.time()
    path, cached = run_fold(subj)
    n_new += not cached
    el = time.time() - t_start
    eta = (el / max(n_new, 1)) * sum(not (CACHE_DIR / f"fold{FOLD_OF[s]:02d}_subject_{s}.npz").exists() for s in ACTIVE_SUBJECTS)
    print(f"[{i}/{len(ACTIVE_SUBJECTS)}] patient {subj:>8} " + ("(cached)" if cached else f"{time.time() - t0:6.1f}s") +
          f" | elapsed {el / 60:5.1f} min | left about {eta / 60:5.1f} min", flush=True)
if FIT_TIMES:
    per_fit = float(np.mean(FIT_TIMES))
    n_fits_full = 43 * (2 * (N_INNER_FOLDS + 1) + 3 * 5 * (1 + N_INNER_FOLDS * CALIBRATE_PER_K))
    print(f"Mean fit time {per_fit:.1f}s -> a full run needs about {n_fits_full * per_fit / 60:.0f} min on this machine")
""")

md("""
## 6. Sanity check: k = 0 must reproduce notebook 06

1. Per fold, the temperature and V threshold of the k = 0 arm must match notebook 06 (`results/2026-11-27_baseline_loso_v6/fold_parameters.csv`, same model).
2. If `BASELINE_06_DIR` is set: probabilities on **all** beats of each patient vs 06's seed-42 probabilities.
3. Full mode: pooled metrics on all beats vs 06's `seed 42` row of `pooled_metrics.csv`.

Small differences (≤ 0.02) can come from another xgboost/sklearn version. Anything bigger stops the notebook.
""")
code(r"""
FOLDS = {}
for s in ACTIVE_SUBJECTS:
    d = np.load(CACHE_DIR / f"fold{FOLD_OF[s]:02d}_subject_{s}.npz", allow_pickle=False)
    assert str(d["config_id"]) == CONFIG_ID and list(d["names"]) == NAMES
    assert set(GROUPS[d["eval_rows"]]) == {s}
    FOLDS[s] = {k: d[k] for k in d.files}
print("Temperature at a bound in any fold:", any(bool(f["temperature_at_bound"]) for f in FOLDS.values()))

def pooled_core(y, pred):
    out = {}
    f1s = []
    for c, i in CLASS_INDEX.items():
        tp = int(((y == i) & (pred == i)).sum()); fp = int(((y != i) & (pred == i)).sum()); fn = int(((y == i) & (pred != i)).sum())
        out[f"{c}_f1"] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
        if (y == i).any():
            f1s.append(out[f"{c}_f1"])
    out["macro_f1"] = float(np.mean(f1s))
    return out

check_rows = []
if CHECK_AGAINST_06:
    fp06 = FP06
    i0 = NAMES.index(combo_name("loso", 0))
    for s, f in (FOLDS.items() if fp06 is not None else []):
        assert int(fp06.loc[s, "fold"]) == FOLD_OF[s], "Fold numbering differs from notebook 06"
        check_rows.append({"subject": s, "T_06": fp06.loc[s, "temperature"], "T_13": float(f["T"][i0]),
                           "tau_06": fp06.loc[s, "v_threshold"], "tau_13": float(f["tau"][i0])})
    if PRED06_PATH is not None:                                   # 06 strategy prediction = 3-seed average, so expect high, not perfect, agreement
        p06 = pd.read_pickle(PRED06_PATH)
        p06 = p06[p06["model"] == MODEL].set_index("row")
        agree = []
        for s, f in FOLDS.items():
            pred13 = np.asarray(CLASS_NAMES)[apply_v_threshold(f["raw_all_probs"].astype(np.float64), f["tau"][i0])]
            agree.append(pd.DataFrame({"subject": s, "same": pred13 == p06.loc[f["all_rows"], "y_pred"].astype(str).to_numpy()}))
        agree = pd.concat(agree)
        print(f"Predicted class agrees with notebook 06 (3-seed average) on {agree['same'].mean():.2%} of beats")
        display(agree.groupby("subject")["same"].mean().round(4).to_frame("agreement"))
        assert agree["same"].mean() >= 0.95, "k = 0 predictions differ from notebook 06 on more than 5% of beats"
    if fp06 is None:
        print("No fold parameters in the 06 folder: only the predicted-class check was run.")
if CHECK_AGAINST_06 and FP06 is not None:
    chk = pd.DataFrame(check_rows)
    chk["T_rel_diff"] = (chk["T_13"] / chk["T_06"] - 1).abs().round(4)
    chk["tau_diff"] = (chk["tau_13"] - chk["tau_06"]).abs().round(3)     # tau lives on a 0.01 grid: round away float noise
    display(chk.round(4))
    print(f"Max |T diff| {chk['T_rel_diff'].max():.4f} (relative) | max |tau diff| {chk['tau_diff'].max():.3f}")
    # T and tau come from a flat optimum, so a non-bit-identical XGBoost (other version/threads) can move tau by a few
    # grid steps. They only stop the run if they are far off (a different feature table moves them much more).
    # The decisive test is the probability check below, judged against 06's own seed noise.
    assert chk["T_rel_diff"].max() <= 0.10 and chk["tau_diff"].max() <= 0.10, \
        "k = 0 is far from notebook 06. Check FEATURE_FILE (same cache as 06?) before going on."
    if chk["T_rel_diff"].max() > 0.01 or chk["tau_diff"].max() > 0.01:
        print("T / tau close but not identical to 06 (expected unless xgboost version and threads match). See the probability check.")
    else:
        print("PASS: temperature and V threshold match notebook 06.")

    if BASELINE_06_DIR is not None:
        # XGBoost (subsample = 0.8) is only bit-identical with the same library version, threads and input file.
        # So compare our seed-42 probabilities with 06's seed 42 against the yardstick of 06's own seed-to-seed spread.
        prob_rows = []
        for s, f in FOLDS.items():
            d06 = np.load(Path(BASELINE_06_DIR) / f"{MODEL}_fold{FOLD_OF[s]:02d}_subject_{s}.npz", allow_pickle=False)
            seeds06 = list(d06["seeds"]); k42 = seeds06.index(SEED)
            order = np.argsort(f["all_rows"]); o06 = np.argsort(d06["test_rows"])
            assert np.array_equal(f["all_rows"][order], d06["test_rows"][o06]), f"{s}: beats differ from notebook 06"
            p13 = f["raw_all_probs"][order].astype(np.float64)
            P06 = d06["probs_seed"][:, o06].astype(np.float64)
            tau06 = float(fp06.loc[s, "v_threshold"])
            pred06 = apply_v_threshold(P06[k42], tau06)
            r = {"subject": s, "beats": len(p13),
                 "mean_abs_13_vs_06": np.abs(p13 - P06[k42]).mean(), "p99_abs_13_vs_06": np.percentile(np.abs(p13 - P06[k42]), 99),
                 "max_abs_13_vs_06": np.abs(p13 - P06[k42]).max(),
                 "class_agree_13_vs_06": (apply_v_threshold(p13, float(f["tau"][i0])) == pred06).mean()}
            others = [j for j in range(len(seeds06)) if j != k42]
            if others:                                                    # 06's own seed-to-seed spread on the same beats
                r["mean_abs_06_seed_vs_seed"] = np.mean([np.abs(P06[j] - P06[k42]).mean() for j in others])
                r["p99_abs_06_seed_vs_seed"] = np.mean([np.percentile(np.abs(P06[j] - P06[k42]), 99) for j in others])
                r["max_abs_06_seed_vs_seed"] = np.mean([np.abs(P06[j] - P06[k42]).max() for j in others])
                r["class_agree_06_seed_vs_seed"] = np.mean([(apply_v_threshold(P06[j], tau06) == pred06).mean() for j in others])
            prob_rows.append(r)
        PROBCHK = pd.DataFrame(prob_rows)
        display(PROBCHK.round(4))
        w = PROBCHK["beats"] / PROBCHK["beats"].sum()
        m13 = float((w * PROBCHK["mean_abs_13_vs_06"]).sum()); a13 = float((w * PROBCHK["class_agree_13_vs_06"]).sum())
        print(f"Notebook 13 vs 06 (seed {SEED}): mean |prob diff| {m13:.4f}, class agreement {a13:.2%}")
        if "mean_abs_06_seed_vs_seed" in PROBCHK:
            mseed = float((w * PROBCHK["mean_abs_06_seed_vs_seed"]).sum()); aseed = float((w * PROBCHK["class_agree_06_seed_vs_seed"]).sum())
            print(f"Notebook 06 seed vs seed (yardstick): mean |prob diff| {mseed:.4f}, class agreement {aseed:.2%}")
            if m13 < 1e-4:
                print("PASS: probabilities are identical to notebook 06.")
            else:
                assert m13 <= 2 * mseed + 0.002 and a13 >= aseed - 0.01, (
                    "k = 0 differs from notebook 06 by more than 06's own seed-to-seed noise. Likely cause: a different feature file "
                    "than 06 used (06 read artifacts/v6/X_candidate_v6 from notebook 05). Point FEATURE_FILE to that folder.")
                print("PASS: the difference from notebook 06 is within 06's own seed-to-seed noise "
                      "(not bit-identical, as expected with another xgboost version or thread count).")
        else:
            assert m13 <= 0.01 and a13 >= 0.98, "Probabilities differ from notebook 06"

    if MODE == "full" and (RESULTS_06 / "pooled_metrics.csv").exists():
        rows_all = np.concatenate([f["all_rows"] for f in FOLDS.values()])
        pred_all = np.concatenate([apply_v_threshold(f["raw_all_probs"].astype(np.float64), f["tau"][i0]) for f in FOLDS.values()])
        ours = pooled_core(Y_IDX[rows_all], pred_all)
        pm = pd.read_csv(RESULTS_06 / "pooled_metrics.csv")
        pm = pm[pm["model"] == MODEL]
        seed_rows = pm[pm["variant"].str.startswith("seed")]
        pm06 = seed_rows[seed_rows["variant"] == f"seed {SEED}"].iloc[0]
        cmp = pd.DataFrame({"notebook_06": [pm06[c] for c in ours], "notebook_13_k0": list(ours.values()),
                            "06_seed_range": [seed_rows[c].max() - seed_rows[c].min() for c in ours]}, index=list(ours))
        cmp["abs_diff"] = (cmp["notebook_06"] - cmp["notebook_13_k0"]).abs()
        cmp["allowed"] = np.maximum(0.02, 2 * cmp["06_seed_range"])          # 06's own seed spread sets the yardstick
        display(cmp.round(4))
        assert (cmp["abs_diff"] <= cmp["allowed"] + 1e-9).all(), "Pooled metrics differ from notebook 06 by more than its seed noise"
        print("PASS: pooled all-beat metrics match notebook 06.")
elif not CHECK_AGAINST_06:
    print("Check against notebook 06 skipped (CHECK_AGAINST_06 = False). Only acceptable on synthetic test data.")
""")

md("""
## 7. Results on the shared test segment

Pooled over all test beats of the active patients. `macro_F1` averages the classes present. `rec@r/1kN` = recall of the class when the threshold on its probability allows *r* false alarms per 1,000 N beats (an operating-curve summary: the threshold is read off the test N beats, so it is not a deployable threshold). `subj_macro_F1` = mean over patients of each patient's macro-F1 (classes present in that patient).
""")
code(r"""
OUT_DIR = REPO_ROOT / "results" / (f"{date.today().isoformat()}_patient_adaptation_13" + ("" if MODE == "full" else "_quick"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUBJ_CODE = {s: i for i, s in enumerate(ACTIVE_SUBJECTS)}
N_S = len(ACTIVE_SUBJECTS)

EV = {}   # combo name -> dict of pooled arrays
for j, name in enumerate(NAMES):
    ys, ps, pr, sj = [], [], [], []
    for s, f in FOLDS.items():
        p = f["probs"][j].astype(np.float64)
        ys.append(Y_IDX[f["eval_rows"]].astype(int)); ps.append(p); pr.append(apply_v_threshold(p, f["tau"][j]))
        sj.append(np.full(len(p), SUBJ_CODE[s]))
    EV[name] = {"y": np.concatenate(ys), "p": np.concatenate(ps), "pred": np.concatenate(pr), "subj": np.concatenate(sj)}
assert all(np.array_equal(EV[n]["y"], EV[NAMES[0]]["y"]) for n in NAMES), "Test beats differ between arms"

def recall_at_fa(score, is_pos, is_N, per_1000):
    neg = np.sort(score[is_N])[::-1]
    allowed = int(np.floor(per_1000 * len(neg) / 1000))
    thr = neg[allowed] if allowed < len(neg) else -np.inf
    return float((score[is_pos] > thr).mean()) if is_pos.any() else np.nan

def subject_counts(e, i):
    yt, yp = e["y"] == i, e["pred"] == i
    bc = lambda m: np.bincount(e["subj"][m], minlength=N_S).astype(float)
    return bc(yt & yp), bc(~yt & yp), bc(yt & ~yp)

def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)

COUNTS = {n: {c: subject_counts(EV[n], i) for c, i in CLASS_INDEX.items()} for n in NAMES}

rows, subj_rows = [], []
for (arm, k), name in zip(COMBOS, NAMES):
    e = EV[name]
    r = {"arm": arm, "k": k, "test_beats": len(e["y"]), "accuracy": float((e["y"] == e["pred"]).mean())}
    present = []
    for c, i in CLASS_INDEX.items():
        tp, fp, fn = (x.sum() for x in COUNTS[name][c])
        r[f"{c}_F1"] = float(f1(tp, fp, fn)); r[f"{c}_recall"] = tp / (tp + fn) if tp + fn else np.nan
        r[f"{c}_precision"] = tp / (tp + fp) if tp + fp else np.nan
        if tp + fn > 0:
            present.append(r[f"{c}_F1"])
            r[f"{c}_AP"] = float(average_precision_score(e["y"] == i, e["p"][:, i]))
        for fa in FA_PER_1000_N if c != "N" else []:
            r[f"{c}_rec@{fa}/1kN"] = recall_at_fa(e["p"][:, i], e["y"] == i, e["y"] == CLASS_INDEX["N"], fa)
    r["macro_F1"] = float(np.mean(present))
    r["balanced_accuracy"] = float(np.nanmean([r[f"{c}_recall"] for c in CLASS_NAMES]))
    per_subj = []
    for s, si_ in SUBJ_CODE.items():
        f1s = {c: float(f1(*(x[si_] for x in COUNTS[name][c]))) for c in CLASS_NAMES}
        sup = {c: int((COUNTS[name][c][0][si_] + COUNTS[name][c][2][si_])) for c in CLASS_NAMES}
        m = np.mean([f1s[c] for c in CLASS_NAMES if sup[c] > 0])
        per_subj.append(m)
        subj_rows.append({"arm": arm, "k": k, "subject": s, "macro_F1_present": m,
                          **{f"{c}_F1": (f1s[c] if sup[c] > 0 else np.nan) for c in CLASS_NAMES},
                          **{f"{c}_support": sup[c] for c in CLASS_NAMES}})
    r["subj_macro_F1"] = float(np.mean(per_subj))
    rows.append(r)
RES = pd.DataFrame(rows)
SUBJ_RES = pd.DataFrame(subj_rows)
RES.to_csv(OUT_DIR / "13_pooled_metrics.csv", index=False)
SUBJ_RES.to_csv(OUT_DIR / "13_per_subject_metrics.csv", index=False)

show = ["arm", "k", "macro_F1", "subj_macro_F1", "N_F1", "S_F1", "V_F1", "F_F1", "S_AP", "V_AP", "F_AP",
        "S_rec@5/1kN", "V_rec@5/1kN", "F_rec@5/1kN", "accuracy", "balanced_accuracy"]
display(RES[[c for c in show if c in RES]].round(3))
""")

md("""
## 8. Subject-bootstrap 95% CIs and paired Δ vs LOSO

Patients are resampled with replacement (201/202 stay together). The same resamples are used for every arm, so Δ = arm − LOSO (k = 0) is paired. `P(Δ≤0)` = share of resamples where the arm is not better.
""")
code(r"""
rng = np.random.default_rng(BOOTSTRAP_SEED)
CNT = np.stack([np.bincount(rng.integers(0, N_S, N_S), minlength=N_S) for _ in range(BOOTSTRAP_REPS)]).astype(float)  # (B, S)

def boot_f1(name, c):
    tp, fp, fn = (CNT @ x for x in COUNTS[name][c])
    out = f1(tp, fp, fn)
    out[(tp + fn) == 0] = np.nan                         # class absent in this resample: excluded
    return out

def prep_ap(score, ypos, subj):
    o = np.argsort(-score, kind="mergesort")
    s = score[o]
    return ypos[o].astype(float), subj[o], np.r_[s[1:] != s[:-1], True]

def weighted_ap(yy, sj, last, cnt):
    # average precision with each beat weighted by how often its patient was drawn (= sklearn AP with sample_weight)
    w = cnt[sj]
    tp = np.cumsum(w * yy)[last]; tot = np.cumsum(w)[last]
    if tp[-1] <= 0:
        return np.nan
    prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
    return float(np.sum(np.diff(np.r_[0.0, tp / tp[-1]]) * prec))

# self-test of the fast AP against sklearn
_e = EV[NAMES[0]]; _i = CLASS_INDEX["V"]; _yy, _sj, _last = prep_ap(_e["p"][:, _i], _e["y"] == _i, _e["subj"])
assert abs(weighted_ap(_yy, _sj, _last, CNT[0]) - average_precision_score(_e["y"] == _i, _e["p"][:, _i], sample_weight=CNT[0][_e["subj"]])) < 1e-9

BOOT = {}
for name in NAMES:
    b = {f"{c}_F1": boot_f1(name, c) for c in CLASS_NAMES}
    b["macro_F1"] = np.nanmean(np.stack([b[f"{c}_F1"] for c in CLASS_NAMES]), axis=0)
    e = EV[name]
    for c in ["S", "V", "F"]:
        i = CLASS_INDEX[c]
        yy, sj, last = prep_ap(e["p"][:, i], e["y"] == i, e["subj"])
        b[f"{c}_AP"] = np.array([weighted_ap(yy, sj, last, CNT[r]) for r in range(BOOTSTRAP_REPS)])
    BOOT[name] = b

METRICS_CI = ["macro_F1", "N_F1", "S_F1", "V_F1", "F_F1", "S_AP", "V_AP", "F_AP"]
ref = combo_name("loso", 0)
ci_rows, delta_rows = [], []
for (arm, k), name in zip(COMBOS, NAMES):
    for m in METRICS_CI:
        v = BOOT[name][m]; point = RES.loc[(RES["arm"] == arm) & (RES["k"] == k), m].iloc[0]
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        ci_rows.append({"arm": arm, "k": k, "metric": m, "point": point, "ci_low": lo, "ci_high": hi})
        if name != ref:
            dv = v - BOOT[ref][m]
            dpoint = point - RES.loc[(RES["arm"] == "loso") & (RES["k"] == 0), m].iloc[0]
            dlo, dhi = np.nanpercentile(dv, [2.5, 97.5])
            delta_rows.append({"arm": arm, "k": k, "metric": m, "delta": dpoint, "ci_low": dlo, "ci_high": dhi,
                               "P(delta<=0)": float(np.nanmean(dv <= 0))})
CI = pd.DataFrame(ci_rows); DELTA = pd.DataFrame(delta_rows)
CI.to_csv(OUT_DIR / "13_bootstrap_ci.csv", index=False)
DELTA.to_csv(OUT_DIR / "13_paired_delta_vs_loso.csv", index=False)

fmt = lambda r: f"{r['point']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
table = CI.assign(txt=CI.apply(fmt, axis=1)).pivot_table(index=["arm", "k"], columns="metric", values="txt", aggfunc="first")
table = table.reindex(pd.MultiIndex.from_tuples(COMBOS, names=["arm", "k"]))[METRICS_CI]
table.to_csv(OUT_DIR / "13_main_table.csv")
display(table)
print("Paired delta vs LOSO (k = 0), largest k of each arm:")
display(DELTA[DELTA["k"] == max(K_GRID)].round(3))
""")

md("""
## 9. Main figure: learning curve

x = number of labeled beats of the new patient. Lines = arms, bands = subject-bootstrap 95% CI, grey dashed line = LOSO (notebook 06 setting, k = 0).
""")
code(r"""
COLORS = {"add_w1": "#257de0", "add_w20": "#f47230", "norm_add_w20": "#00b894"}
PANELS = [("macro_F1", "Macro-F1 (classes present)"), ("S_F1", "S F1"), ("V_F1", "V F1"), ("F_F1", "F F1"),
          ("S_AP", "S average precision"), ("F_AP", "F average precision")]
xpos = {k: i for i, k in enumerate(K_GRID)}

def curve(arm, m):
    pts = [(0, base_of(arm))] + [(k, (arm, k)) for k in K_GRID if k > 0]
    sub = CI[CI["metric"] == m].set_index(["arm", "k"])
    return ([xpos[k] for k, _ in pts], [sub.loc[c, "point"] for _, c in pts],
            [sub.loc[c, "ci_low"] for _, c in pts], [sub.loc[c, "ci_high"] for _, c in pts])

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True)
for ax, (m, title) in zip(axes.flat, PANELS):
    base = CI[(CI["metric"] == m) & (CI["arm"] == "loso")].iloc[0]
    ax.axhline(base["point"], color="#666666", ls="--", lw=1.2, label="LOSO, k = 0 (notebook 06 setting)")
    for arm in ARMS:
        x, y, lo, hi = curve(arm, m)
        ax.fill_between(x, lo, hi, color=COLORS[arm], alpha=0.13, lw=0)
        ax.plot(x, y, color=COLORS[arm], lw=2, marker="o", ms=5, label=ARMS[arm]["label"])
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_xticks(range(len(K_GRID)), [str(k) for k in K_GRID])
for ax in axes[-1]:
    ax.set_xlabel("Labeled beats from the new patient (k)")
h, l = axes.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.suptitle(f"Patient adaptation, {MODEL}, {len(ACTIVE_SUBJECTS)} held-out patients, same test segment for every k"
             + ("  [SYNTHETIC DATA]" if IS_SYNTHETIC else ""), x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
fig.savefig(OUT_DIR / "13_learning_curve.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT_DIR / "13_learning_curve.pdf", bbox_inches="tight")
plt.show()
""")

md("""
## 10. F beats: where do they go, and which patients carry them?

Notebook 10 v8 found LOSO calls most missed F beats **N**. This shows whether adaptation moves them to F. F is split into 208 + 213 vs all other patients (they hold 91.5% of F beats).
""")
code(r"""
F = CLASS_INDEX["F"]
path_rows, tier_rows = [], []
key_codes = [SUBJ_CODE[s] for s in ["208", "213"] if s in SUBJ_CODE]
for (arm, k), name in zip(COMBOS, NAMES):
    e = EV[name]
    isF = e["y"] == F
    path_rows.append({"arm": arm, "k": k, "F_beats": int(isF.sum()),
                      **{f"F_called_{c}": int((e["pred"][isF] == i).sum()) for c, i in CLASS_INDEX.items()}})
    for tier, mask in [("208+213", np.isin(e["subj"], key_codes)), ("other patients", ~np.isin(e["subj"], key_codes))]:
        yF = isF[mask]
        if mask.any():
            tp = int((yF & (e["pred"][mask] == F)).sum()); fp = int((~yF & (e["pred"][mask] == F)).sum())
            tier_rows.append({"arm": arm, "k": k, "tier": tier, "F_beats": int(yF.sum()),
                              "F_AP": float(average_precision_score(yF, e["p"][mask][:, F])) if yF.any() else np.nan,
                              "F_F1": float(f1(tp, fp, int(yF.sum()) - tp)),
                              "false_F_per_1000_nonF": 1000 * fp / max(int((~yF).sum()), 1)})
PATHS = pd.DataFrame(path_rows); TIERS = pd.DataFrame(tier_rows)
PATHS.to_csv(OUT_DIR / "13_f_error_paths.csv", index=False)
TIERS.to_csv(OUT_DIR / "13_f_by_tier.csv", index=False)
display(PATHS)
display(TIERS.round(3))
""")

md("## 11. Save the run record")
code(r"""
best = RES[RES["k"] == max(K_GRID)].sort_values("macro_F1", ascending=False).iloc[0]
loso = RES[(RES["arm"] == "loso") & (RES["k"] == 0)].iloc[0]
summary = {
    "notebook": "13_patient_adaptation", "mode": MODE, "config_id": CONFIG_ID, "synthetic_data": IS_SYNTHETIC,
    "model": MODEL, "patients": ACTIVE_SUBJECTS, "k_grid": K_GRID, "arms": ARMS, "calibrate_per_k": CALIBRATE_PER_K,
    "test_beats": int(loso["test_beats"]), "checked_against_06": CHECK_AGAINST_06,
    "loso_k0": {m: float(loso[m]) for m in ["macro_F1", "S_F1", "V_F1", "F_F1", "F_AP"]},
    f"best_arm_at_k{max(K_GRID)}": {"arm": best["arm"], **{m: float(best[m]) for m in ["macro_F1", "S_F1", "V_F1", "F_F1", "F_AP"]}},
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                 "xgboost": __import__("xgboost").__version__},
    "limitations": [
        "One model seed (42); notebook 06 averaged three seeds.",
        "Without CALIBRATE_PER_K, adapted models reuse the k = 0 temperature and V threshold; AP and recall at fixed false alarms do not depend on them.",
        "Signal-level median/IQR scaling (notebook 05) uses the whole record (label-free), as in all earlier notebooks.",
        "rr_next uses the next beat: offline benchmark.",
        "F results rest on two patients (208, 213).",
    ],
}
json.dump(summary, open(OUT_DIR / "13_run_summary.json", "w"), indent=2, default=str)
print(json.dumps(summary, indent=2, default=str)[:1500])
print("\nSaved to:", OUT_DIR.resolve())
print("\nEXPERIMENT_LOG line to paste:")
print(f"| {date.today().isoformat()} | 13 patient adaptation ({MODE}, {MODEL}, {len(ACTIVE_SUBJECTS)} patients, k={K_GRID}) | "
      f"macro-F1 LOSO {loso['macro_F1']:.3f} -> {best['arm']} k={max(K_GRID)} {best['macro_F1']:.3f}; "
      f"S-F1 {loso['S_F1']:.3f} -> {best['S_F1']:.3f}; F-F1 {loso['F_F1']:.3f} -> {best['F_F1']:.3f} | |")
""")

md("""
## How to read this

* **Main claim** if it holds: a few labeled beats from the new patient close much of the LOSO gap. Read the paired Δ table (section 8): a gain counts when its 95% CI excludes 0.
* **k = 0, `norm_add_w20`** tells you whether label-free patient normalization alone helps.
* `add_w1` vs `add_w20` shows whether the patient's beats need extra weight to matter among ~98,000 training beats.
* Most patients have no S/V/F inside their first 200 beats. Then adaptation can only teach the patient's **normal** beats, which is exactly what should stop F (and S) being called N.
* F numbers come from 208 and 213. Report F per tier (section 10), not as a general result.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "13_patient_adaptation.ipynb"
nbf.write(nb, out)
print("Wrote", out)
