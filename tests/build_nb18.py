"""Builds notebooks/18_incart_validation.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_version as FV

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(FV.fill(s).strip("\n")))
HERE = Path(__file__).resolve().parent

md(r"""
# 18 — External validation on INCART: does spread-out labeling still beat the first k beats?

**Why.** Every result so far (notebooks 06–17) comes from MIT-BIH alone. A second database answers the reviewer question "is this a MIT-BIH quirk?". INCART (St Petersburg, PhysioNet `incartdb`) is a good fit: same AAMI beat labels, different hospital, hardware and patients.

**INCART facts.** 75 half-hour records from **32 patients** (several records per patient, cut from one Holter recording), 12 leads at **257 Hz**. The patient of each record is in its header and in PhysioNet's `files-patients-diagnoses.txt` (both are checked below). Every split here is **by patient**, never by record.

**Preprocessing (same as notebook 05, plus resampling).** Lead **II** (closest to MIT-BIH's MLII), resampled 257 → 360 Hz (`resample_poly`), then the identical band-pass, robust normalisation, `[R−90, R+90)` window, 33 waveform + 5 RR features. RR intervals use the original 257 Hz annotation times. Two checks: (1) the same code reproduces notebook 05's features for MIT-BIH record 100 exactly; (2) a 360 → 257 → 360 round trip on record 100 shows how much resampling alone moves each feature.

**Experiments (design fixed before any result).**

| | Training data | Test | Question |
|---|---|---|---|
| **A. Zero-shot** | all 43 MIT-BIH subjects | all INCART beats | How badly does a MIT-BIH model transfer? |
| **B1. Labeling, MIT→INCART** | MIT-BIH + k labeled beats of the INCART patient (×20) | second half of that patient | Notebook 17's claim on a new database |
| **B2. Labeling, LOSO-INCART** (full mode) | 31 other INCART patients + k labeled beats (×20) | same | Same claim, training and test from one database |

* Model: `M3_XGB` (notebook 06 hyperparameters), patient-relative features from the first 200 beats (label-free), temperature and V threshold from inner CV over the training patients (notebooks 13–17).
* B: each patient `[ pool = first half | 10-beat gap | test = second half ]`. Strategies pick k pool beats **without labels**: `first` (first k), `random` (mean over several random draws), `diversity` (k-means medoids, notebook 17).
* Metrics: per-class F1 and macro-F1 pooled over patients, Se/+P, AP; **label yield**; paired Δ with patient-bootstrap 95% CIs (32 patients).

**How to run.** `MODE = "quick"`: A + B1 at k = 0/25, one random draw (about 20–30 min on an M3, plus a one-time 800 MB download). `MODE = "full"`: A + B1 + B2 at k = 0/25/50/100, 4 random draws (about 3–4 h; set `PROTOCOLS = ["MIT2INCART"]` for about 1 h). Every fit is cached, so you can stop and resume.
""")

md("## 1. Settings")
code(r"""
from pathlib import Path

# ===================== USER SETTINGS =====================
MODE = "quick"            # "quick" (A + MIT2INCART, k = 0/25) or "full" (A + MIT2INCART + LOSO_INCART, k = 0/25/50/100)
PROTOCOLS = None          # None = by mode. Or e.g. ["MIT2INCART"] / ["LOSO_INCART"] / both
FEATURE_FILE = None       # MIT-BIH v6 features (notebook 05). None = search. Or e.g. Path("artifacts/v6")
@@FV_SETTING@@
INCART_DIR = None         # folder with I01.hea ... I75.atr. None = search, then download (~800 MB) to data/raw/incartdb
MITDB_DIR = None          # raw MIT-BIH (only record 100 is used, for the pipeline check). None = search, then download record 100
N_JOBS = -1
RANDOM_REPEATS = None     # extra random draws per patient (None = 0 in quick, 3 in full -> mean of 4 draws)
ALIGN_R = True            # shift each INCART record so its median R offset is 0, like MIT-BIH (see 3a). False = sensitivity check
# =========================================================

import os, sys, json, time, hashlib, warnings, zlib, re
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, scipy, pywt, wfdb
from scipy.optimize import minimize_scalar
from scipy.signal import butter, sosfiltfilt, resample_poly
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore", message=r".*is deprecated; use .*")      # wfdb >= 5 renamed rdrecord/rdann
try:
    display
except NameError:
    display = print

assert MODE in {"quick", "full"}
PROTOCOLS = PROTOCOLS or (["MIT2INCART"] if MODE == "quick" else ["MIT2INCART", "LOSO_INCART"])
assert set(PROTOCOLS) <= {"MIT2INCART", "LOSO_INCART"}
RANDOM_REPEATS = (0 if MODE == "quick" else 3) if RANDOM_REPEATS is None else RANDOM_REPEATS

# ---- fixed design ----
K_GRID = [0, 25] if MODE == "quick" else [0, 25, 50, 100]
STRATEGIES = ["first", "random", "diversity"]
SEED = 42
POOL_FRACTION = 0.5
CALIB_WINDOW = 200
GAP_BEATS = 10
UPWEIGHT = 20
BOOTSTRAP_REPS = 2000 if MODE == "full" else 300
BOOTSTRAP_SEED = 20261209
assert max(K_GRID) <= 200 and K_GRID[0] == 0

# ---- notebook 05 preprocessing (copied; must stay identical) ----
FS = 360
INCART_FS = 257
WIN_B, WIN_A = 90, 90
QRS_B, QRS_A = 14, 15
SOS = butter(4, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")
AAMI_MIT = {"N": ["N", "L", "R", "e", "j"], "S": ["A", "a", "J", "S"], "V": ["V", "E"], "F": ["F"]}
SYM_MIT = {s: c for c, ss in AAMI_MIT.items() for s in ss}
# INCART also has 'n' (supraventricular escape, 32 beats) and 'B' (bundle branch block, 1 beat).
# AAMI EC57 puts escape and bundle-branch beats in N.
SYM_INCART = {**SYM_MIT, "n": "N", "B": "N"}
RR_EXTRA_ANCHORS = ["Q"]

# ---- notebook 06 settings (copied; must stay identical) ----
N_INNER_FOLDS = 5
INNER_SPLIT_SEED = 20261121
CLASS_WEIGHT_MODE = "balanced"
CLASS_NAMES = ["N", "S", "V", "F"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}
N_IDX, V_IDX, F_IDX = CLASS_INDEX["N"], CLASS_INDEX["V"], CLASS_INDEX["F"]
TEMPERATURE_BOUNDS = (0.05, 20.0)
THRESHOLD_GRID = np.round(np.arange(0.02, 0.9801, 0.01), 2)
HYPERPARAMETERS = {
    "rf": {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 2},
    "xgb": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8,
            "colsample_bytree": 0.8, "reg_lambda": 2.0, "min_child_weight": 2},
    "lr": {"C": 1.0, "max_iter": 500},
}

# PhysioNet incartdb files-patients-diagnoses.txt: patient -> records (checked against every header below)
INCART_PATIENTS = {
    1: "I01 I02", 2: "I03 I04 I05", 3: "I06 I07", 4: "I08", 5: "I09 I10 I11", 6: "I12 I13 I14", 7: "I15",
    8: "I16 I17", 9: "I18 I19", 10: "I20 I21 I22", 11: "I23 I24", 12: "I25 I26", 13: "I27 I28",
    14: "I29 I30 I31 I32", 15: "I33 I34", 16: "I35 I36 I37", 17: "I38 I39", 18: "I40 I41", 19: "I42 I43",
    20: "I44 I45 I46", 21: "I47 I48", 22: "I49 I50", 23: "I51 I52 I53", 24: "I54 I55 I56", 25: "I57 I58",
    26: "I59 I60 I61", 27: "I62 I63 I64", 28: "I65 I66 I67", 29: "I68 I69", 30: "I70 I71", 31: "I72 I73", 32: "I74 I75",
}
PATIENT_OF = {r: f"P{p:02d}" for p, rs in INCART_PATIENTS.items() for r in rs.split()}
assert len(PATIENT_OF) == 75 and sorted(PATIENT_OF) == [f"I{i:02d}" for i in range(1, 76)]

REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir() and (p / "results").is_dir()), Path.cwd())
print("Repo root:", REPO_ROOT.resolve(), "| mode:", MODE, "| protocols:", PROTOCOLS, "| k:", K_GRID, "| random draws:", 1 + RANDOM_REPEATS)
print("xgboost", __import__("xgboost").__version__, "| sklearn", sklearn.__version__, "| numpy", np.__version__,
      "| pandas", pd.__version__, "| wfdb", wfdb.__version__)
""")

LOADER = (HERE / "build_nb13.py").read_text()
exec(LOADER[LOADER.index('md("""\n## 2. Load the v6 feature table'):LOADER.index('md("""\n## 3. Time order')])
cells[-2] = nbf.v4.new_markdown_cell("## 2. Load the MIT-BIH v6 feature table (same loader as notebooks 13–17)\n\n"
                                     "Hard checks stop the notebook if the features are not the real notebook 05 output.")

md(r"""
## 3. INCART: download, patient map, preprocessing

The functions below are notebook 05's, with the sampling rate as an argument. `process_record` resamples to 360 Hz only when the input is not already 360 Hz.
""")
code(r"""
def find_dir(given, names, marker):
    if given is not None:
        return Path(given)
    for base in [REPO_ROOT / "data" / "raw", REPO_ROOT / "data", REPO_ROOT, Path.cwd()]:
        for n in names:
            if (base / n / marker).exists():
                return base / n
    return None

INCART_DIR = find_dir(INCART_DIR, ["incartdb", "incart"], "I75.atr")
if INCART_DIR is None:
    INCART_DIR = REPO_ROOT / "data" / "raw" / "incartdb"
    print("Downloading INCART (~800 MB, once) to", INCART_DIR)
    wfdb.dl_database("incartdb", dl_dir=str(INCART_DIR))
assert all((INCART_DIR / f"I{i:02d}.{e}").exists() for i in range(1, 76) for e in ("hea", "dat", "atr")), "INCART files missing"
print("INCART:", INCART_DIR.resolve())

def filter_and_normalize(raw):
    filtered = sosfiltfilt(SOS, raw)
    q1, med, q3 = np.percentile(filtered, [25, 50, 75])
    assert np.isfinite(q3 - q1) and q3 - q1 > 0
    return (filtered - med) / (q3 - q1)

def compute_rr(all_samples, all_symbols, kept_samples, fs, anchor_symbols):
    anchors = np.unique(all_samples[np.isin(all_symbols, list(anchor_symbols))])
    rr = np.diff(anchors) / fs
    pos = np.searchsorted(anchors, kept_samples)
    assert (anchors[np.minimum(pos, len(anchors) - 1)] == kept_samples).all()
    first, last = pos == 0, pos == len(anchors) - 1
    med_all = np.full(len(anchors), np.nan)
    for p in range(1, len(anchors)):
        med_all[p] = np.median(rr[max(0, p - 10):p])
    med = med_all[pos]
    rr_prev = np.where(first, np.nan, rr[np.maximum(pos - 1, 0)])
    rr_next = np.where(last, np.nan, rr[np.minimum(pos, len(rr) - 1)])
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame({"rr_previous": rr_prev, "rr_next": rr_next, "rr_median_previous_10": med,
                             "rr_previous_ratio": np.where(med > 0, rr_prev / med, np.nan),
                             "rr_next_ratio": np.where(med > 0, rr_next / med, np.nan)})

def compute_waveform_features(X):
    X = X.astype(np.float64); f = {}
    f["amplitude_max"] = X.max(1); f["amplitude_min"] = X.min(1); f["amplitude_range"] = np.ptp(X, axis=1)
    f["amplitude_mean"] = X.mean(1); f["amplitude_std"] = X.std(1); f["amplitude_rms"] = np.sqrt((X ** 2).mean(1))
    qrs = X[:, WIN_B - QRS_B:WIN_B + QRS_A]
    f["qrs_max"] = qrs.max(1); f["qrs_min"] = qrs.min(1); f["qrs_range"] = np.ptp(qrs, axis=1); f["qrs_energy"] = (qrs ** 2).sum(1)
    d = np.diff(X, axis=1)
    f["derivative_mean_abs"] = np.abs(d).mean(1); f["derivative_std"] = d.std(1); f["derivative_max_abs"] = np.abs(d).max(1)
    for name, c in zip(["cA4", "cD4", "cD3", "cD2", "cD1"], pywt.wavedec(X, "db4", level=4, axis=1)):
        e = c ** 2; tot = e.sum(1, keepdims=True); p = e / np.where(tot > 0, tot, 1.0)
        f[f"wavelet_{name}_std"] = c.std(1); f[f"wavelet_{name}_mean"] = c.mean(1)
        f[f"wavelet_{name}_entropy"] = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(1)
        f[f"wavelet_{name}_max_abs"] = np.abs(c).max(1)
    return pd.DataFrame(f).rename(columns=WAVELET_RENAME)

# Wavelet columns are computed as wavelet_<band>_<stat> with band cA4, cD4, cD3, cD2, cD1. Some notebook 05 runs name the
# bands L0-L4 instead (notebook 04 used L4 = cA4 ... L0 = cD1). Section 3a finds the mapping from record 100 by matching values.
WAVELET_RENAME = {}

def process_record(raw, fs_in, samples, symbols, sym_map, shift=0):
    # raw: one lead at fs_in; samples/symbols: annotations at fs_in. Returns (features, meta-like dict, windows)
    order = np.argsort(samples, kind="stable"); samples, symbols = np.asarray(samples)[order].astype(int), np.asarray(symbols)[order]
    sig = raw if fs_in == FS else resample_poly(raw, FS, fs_in)
    norm = filter_and_normalize(sig.astype(np.float64))
    is_beat = np.isin(symbols, list(sym_map))
    b_samp, b_sym = samples[is_beat], symbols[is_beat]
    c = b_samp if fs_in == FS else np.rint(b_samp * FS / fs_in).astype(int)     # R position on the 360 Hz grid
    c = c + int(shift)                                                            # record-level R alignment (windows only; RR unchanged)
    inside = (c >= WIN_B) & (c + WIN_A <= len(norm))
    assert len(np.unique(c[inside])) == inside.sum()
    W = norm[c[inside][:, None] + np.arange(-WIN_B, WIN_A)[None, :]].astype(np.float32)
    rr = compute_rr(samples, symbols, b_samp[inside], fs_in, set(sym_map) | set(RR_EXTRA_ANCHORS))
    feats = pd.concat([compute_waveform_features(W), rr], axis=1)
    return feats, {"sample": c[inside], "symbol": b_sym[inside], "label": np.array([sym_map[s] for s in b_sym[inside]]),
                   "n_boundary": int((~inside).sum())}, W

def read_lead(path, lead):
    rec = wfdb.rdrecord(str(path)); names = [n.strip() for n in rec.sig_name]
    ann = wfdb.rdann(str(path), "atr")
    return rec.p_signal[:, names.index(lead)].astype(np.float64), rec.fs, np.asarray(ann.sample), np.asarray(ann.symbol), rec.comments
""")

md(r"""
### 3a. Pipeline check on MIT-BIH record 100

(1) `process_record` must give exactly notebook 05's features for record 100. (2) Simulate INCART: record 100 downsampled to 257 Hz and back. The rank correlation per feature shows how much the resampling alone changes the features (1.0 = no change).

(3) Shift sensitivity: the same record with every R moved by 1, 2 or 4 samples. The db4 wavelet detail features are **not shift-invariant**, so a constant offset in where the R peak is annotated changes them a lot. INCART's beat positions were not manually corrected (PhysioNet note), so with `ALIGN_R = True` each INCART record is shifted by its median R offset (label-free, one number per record).
""")
code(r"""
MITDB_DIR = find_dir(MITDB_DIR, ["mitdb", "raw/mitdb"], "100.atr")
if MITDB_DIR is None:
    MITDB_DIR = REPO_ROOT / "data" / "raw" / "mitdb"
    wfdb.dl_database("mitdb", dl_dir=str(MITDB_DIR), records=["100"])
raw, fs, samp, sym, _ = read_lead(MITDB_DIR / "100", "MLII")
assert fs == FS
f100, m100, _ = process_record(raw, FS, samp, sym, SYM_MIT)
ref = X_features[RECORD == "100"].reset_index(drop=True)
assert len(f100) == len(ref) and (m100["sample"] == SAMPLE[RECORD == "100"]).all()
maxdiff = lambda a, b: float(np.nanmax(np.abs(np.asarray(a, float) - np.asarray(b, float)) / (1 + np.abs(np.asarray(b, float)))))
# match each table column that has a different name to the computed wavelet column with the same statistic and the same values
for col in [c for c in FEATURE_COLUMNS if c not in f100.columns]:
    stat = col.split("_", 2)[2]
    cands = [c for c in f100.columns if c.startswith("wavelet_") and c.split("_", 2)[2] == stat and c not in FEATURE_COLUMNS and c not in WAVELET_RENAME]
    assert cands, f"no computed feature for table column {col}"
    best = min(cands, key=lambda c: maxdiff(f100[c], ref[col]))
    WAVELET_RENAME[best] = col
if WAVELET_RENAME:
    f100 = f100.rename(columns=WAVELET_RENAME)
    print("Wavelet names in the feature table:", {k.split("_")[1]: v.split("_")[1] for k, v in WAVELET_RENAME.items() if k.endswith("_std")})
f100 = f100[FEATURE_COLUMNS]
assert set(compute_waveform_features(np.random.default_rng(0).normal(size=(2, 180))).columns) == set(MORPH_COLUMNS)
CHECK100 = pd.Series({c: maxdiff(f100[c], ref[c]) for c in FEATURE_COLUMNS}, name="max relative difference")
bad = CHECK100[CHECK100 > 1e-4]
if len(bad):
    display(bad.sort_values(ascending=False).to_frame())
    raise AssertionError(f"{len(bad)} features differ from notebook 05 (table above). Send this output to Claude.")
print(f"(1) Record 100: {len(f100)} beats, all 38 features match notebook 05.")

raw257 = resample_poly(raw, INCART_FS, FS)
samp257 = np.rint(samp * INCART_FS / FS).astype(int)
f_rt, m_rt, _ = process_record(raw257, INCART_FS, samp257, sym, SYM_MIT)
f_rt = f_rt[FEATURE_COLUMNS]
j = np.clip(np.searchsorted(m_rt["sample"], m100["sample"]), 1, len(m_rt["sample"]) - 1)
j = np.where(np.abs(m_rt["sample"][j - 1] - m100["sample"]) <= np.abs(m_rt["sample"][j] - m100["sample"]), j - 1, j)
ok = np.abs(m_rt["sample"][j] - m100["sample"]) <= 2                  # same beat, R moved by at most 2 samples
common = (None, np.flatnonzero(ok), j[ok])
rho = pd.Series({c: spearmanr(f100[c].iloc[common[1]], f_rt[c].iloc[common[2]], nan_policy="omit")[0] for c in FEATURE_COLUMNS})
ROUNDTRIP = rho.round(3)
print(f"(2) Round trip 360 -> 257 -> 360 Hz on {len(common[1])} of {len(f100)} beats: median rank correlation {rho.median():.3f}, lowest:")
display(rho.sort_values().head(6).round(3))
if rho.median() < 0.9:
    print("WARNING: resampling changes the features a lot. Read the INCART results with care.")
SHIFT_RHO = {}
for sh in [1, 2, 4]:
    f_sh = process_record(raw, FS, samp + sh, sym, SYM_MIT)[0][FEATURE_COLUMNS]
    SHIFT_RHO[sh] = pd.Series({c: spearmanr(f100[c], f_sh[c], nan_policy="omit")[0] for c in FEATURE_COLUMNS})
SHIFT_RHO = pd.DataFrame(SHIFT_RHO)
print("(3) Rank correlation with R moved by 1 / 2 / 4 samples (6 most affected features):")
display(SHIFT_RHO.loc[SHIFT_RHO.min(axis=1).sort_values().index[:6]].round(2))
""")

code(r"""
FEAT_CACHE = REPO_ROOT / "data" / "processed" / f"incart_v6_lead_II{'_aligned' if ALIGN_R else ''}.pkl"
r_offset = lambda W: np.argmax(np.abs(W[:, WIN_B - QRS_B:WIN_B + QRS_A]), axis=1) - QRS_B
inc = pd.read_pickle(FEAT_CACHE) if FEAT_CACHE.exists() else None
if inc is not None and inc["features"].columns.tolist() == FEATURE_COLUMNS:
    INC_F, INC_M, REC_TABLE = inc["features"], inc["meta"], inc["records"]
    print("INCART features loaded from cache:", FEAT_CACHE)
else:
    fparts, mparts, rrows, off = [], [], [], []
    for i in range(1, 76):
        r = f"I{i:02d}"
        raw, fs, samp, sym, comments = read_lead(INCART_DIR / r, "II")
        assert fs == INCART_FS
        hdr = [re.match(r"\s*patient\s+(\d+)", c) for c in comments]
        hdr = [int(h.group(1)) for h in hdr if h]
        assert hdr and f"P{hdr[0]:02d}" == PATIENT_OF[r], f"{r}: header patient {hdr} != PhysioNet list {PATIENT_OF[r]}"
        feats, m, W = process_record(raw, INCART_FS, samp, sym, SYM_INCART)
        off0 = float(np.median(r_offset(W)))
        if ALIGN_R and off0 != 0:
            feats, m, W = process_record(raw, INCART_FS, samp, sym, SYM_INCART, shift=int(np.rint(off0)))
        fparts.append(feats[FEATURE_COLUMNS])
        mparts.append(pd.DataFrame({"record": r, "subject_id": PATIENT_OF[r], "sample": m["sample"], "symbol": m["symbol"], "label": m["label"]}))
        info = re.search(r"<age>:\s*(\d+)\s*<sex>:\s*(\w)", " ".join(comments))
        rrows.append({"record": r, "patient": PATIENT_OF[r], "age": int(info.group(1)) if info else None, "sex": info.group(2) if info else None,
                      **pd.Series(m["label"]).value_counts().reindex(CLASS_NAMES).fillna(0).astype(int).to_dict(),
                      "unused_symbols": " ".join(f"{s}:{n}" for s, n in pd.Series(sym[~np.isin(sym, list(SYM_INCART))]).value_counts().items()),
                      "boundary_excluded": m["n_boundary"], "R_offset_raw": off0, "R_shift_applied": off0 if ALIGN_R else 0.0,
                      "R_offset_used": float(np.median(r_offset(W)))})
        print(r, end=" " if i % 15 else "\n", flush=True)
    INC_F = pd.concat(fparts, ignore_index=True); INC_M = pd.concat(mparts, ignore_index=True); REC_TABLE = pd.DataFrame(rrows)
    FEAT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"features": INC_F, "meta": INC_M, "records": REC_TABLE}, FEAT_CACHE)

# ---- checks ----
assert INC_F.columns.tolist() == FEATURE_COLUMNS and len(INC_F) == len(INC_M)
assert INC_M["record"].nunique() == 75 and INC_M["subject_id"].nunique() == 32
assert np.isfinite(INC_F[MORPH_COLUMNS].to_numpy()).all() and INC_F.isna().to_numpy().mean() < 0.01
assert not INC_M.duplicated(["record", "sample"]).any()
INC_COUNTS = INC_M["label"].value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)
print("INCART beats kept:", len(INC_M), "|", INC_COUNTS.to_dict(), "| boundary-excluded:", int(REC_TABLE["boundary_excluded"].sum()))
print("Published AAMI counts (approx., e.g. Mondéjar-Guerra 2019): N 153.5k, S 1.96k, V 20.0k, F 219, so ours should be close.")
c_ = INC_COUNTS; assert 150_000 < c_["N"] < 157_000 and 1_800 < c_["S"] < 2_100 and 19_500 < c_["V"] < 20_500 and 200 <= c_["F"] <= 230
print("Per-record median R offset (largest |amplitude| in the QRS window minus annotated R, 360 Hz samples). MIT-BIH: 0 or +1 in 39/44 records.")
print("  INCART as annotated:", REC_TABLE["R_offset_raw"].value_counts().sort_index().to_dict())
print("  INCART as used     :", REC_TABLE["R_offset_used"].value_counts().sort_index().to_dict(), "| ALIGN_R =", ALIGN_R)

PAT_TABLE = REC_TABLE.groupby("patient").agg(records=("record", lambda s: " ".join(s)), age=("age", "first"), sex=("sex", "first"),
                                             **{c: (c, "sum") for c in CLASS_NAMES}).reset_index()
print("Patients with >= 10 beats of a class:", {c: int((PAT_TABLE[c] >= 10).sum()) for c in ["S", "V", "F"]},
      "| F beats in the top 2 patients:", f"{PAT_TABLE['F'].nlargest(2).sum()}/{PAT_TABLE['F'].sum()}")
display(PAT_TABLE.sort_values("F", ascending=False).head(10))
""")

md(r"""
## 4. One table for both databases, patient-relative features, pools and test halves

MIT-BIH patients are its 43 subjects, INCART patients are `P01`–`P32` (records of one patient joined in record order). Patient-relative features come from each patient's first 200 beats (label-free, as in notebooks 13–17).
""")
code(r"""
# Feature version (notebook 20): v2 drops the 3 absolute RR features and adds 4 RR features / patient mean RR (per record, causal)
assert FEATURE_VERSION in {"v1", "v2"}
FEATURE_COLUMNS_V1 = list(FEATURE_COLUMNS)
if FEATURE_VERSION == "v2":
    sys.path.insert(0, str(REPO_ROOT))
    from src import rr_norm          # only v2 needs the repo's src/ folder
    MIT_T = rr_norm.to_v2(X_features[FEATURE_COLUMNS_V1], metadata, fs=360)
    INC_T = rr_norm.to_v2(INC_F[FEATURE_COLUMNS_V1], INC_M, fs=360)     # INCART samples are on the 360 Hz grid, RR in seconds
    FEATURE_COLUMNS = list(MIT_T.columns)
    assert FEATURE_COLUMNS == rr_norm.v2_columns(FEATURE_COLUMNS_V1) == list(INC_T.columns)
else:
    MIT_T, INC_T = X_features[FEATURE_COLUMNS_V1], INC_F[FEATURE_COLUMNS_V1]
RR_COLUMNS = [c for c in FEATURE_COLUMNS if c.startswith("rr_")]
MORPH_COLUMNS = [c for c in FEATURE_COLUMNS if not c.startswith("rr_")]
print(f"Feature version {FEATURE_VERSION}: {len(FEATURE_COLUMNS)} features | RR: {RR_COLUMNS}")
X_ALL = np.vstack([MIT_T.to_numpy(np.float32), INC_T.to_numpy(np.float32)])
Y = np.r_[Y, INC_M["label"].astype(str).to_numpy()]
Y_IDX = np.array([CLASS_INDEX[v] for v in Y], dtype=np.int8)
GROUPS = np.r_[GROUPS, INC_M["subject_id"].astype(str).to_numpy()]
RECORD = np.r_[RECORD, INC_M["record"].astype(str).to_numpy()]
SAMPLE = np.r_[SAMPLE, INC_M["sample"].to_numpy()]
DB = np.r_[np.full(len(X_features), "MIT"), np.full(len(INC_M), "INCART")]
MIT_SUBJECTS = sorted(np.unique(GROUPS[DB == "MIT"])); INC_PATIENTS = sorted(np.unique(GROUPS[DB == "INCART"]))
assert len(MIT_SUBJECTS) == 43 and len(INC_PATIENTS) == 32 and not set(MIT_SUBJECTS) & set(INC_PATIENTS)

def time_rows(mask):
    r = np.flatnonzero(mask)
    r = r[np.lexsort((SAMPLE[r], RECORD[r]))]
    for rec in np.unique(RECORD[r]):
        assert np.all(np.diff(SAMPLE[r][RECORD[r] == rec]) > 0)
    return r

UNITS = {g: time_rows(GROUPS == g) for g in MIT_SUBJECTS + INC_PATIENTS}

def rel_features(units):
    si = [FEATURE_COLUMNS.index(c) for c in MORPH_COLUMNS]
    ri = [FEATURE_COLUMNS.index(c) for c in @@FV_REL_RATIO@@]
    X_rel = np.full((len(Y), len(si) + len(ri)), np.nan, dtype=np.float32)
    for rows in units.values():
        win = X_ALL[rows[:CALIB_WINDOW]].astype(np.float64)
        med = np.nanmedian(win, axis=0)
        iqr = np.nanpercentile(win, 75, axis=0) - np.nanpercentile(win, 25, axis=0)
        iqr = np.where(np.isfinite(iqr) & (iqr > 1e-9), iqr, 1.0)
        Xr = X_ALL[rows].astype(np.float64)
        X_rel[rows] = np.hstack([(Xr[:, si] - med[si]) / iqr[si], Xr[:, ri] / np.where(np.abs(med[ri]) > 1e-9, med[ri], np.nan)])
    assert not np.isnan(X_rel).all(axis=0).any()
    return np.hstack([X_ALL, X_rel])

X_NORM = rel_features(UNITS)
SPLIT = {}
for p in INC_PATIENTS:
    rows = UNITS[p]; n_pool = int(len(rows) * POOL_FRACTION)
    SPLIT[p] = {"pool": rows[:n_pool], "test": rows[n_pool + GAP_BEATS:], "all": rows}
    assert n_pool >= max(K_GRID) and len(SPLIT[p]["test"]) >= 300
MIT_ROWS = np.flatnonzero(DB == "MIT")
PROT = {}
for prot in PROTOCOLS:
    train_of = ({p: MIT_ROWS for p in INC_PATIENTS} if prot == "MIT2INCART"
                else {p: np.flatnonzero((DB == "INCART") & (GROUPS != p)) for p in INC_PATIENTS})
    assert all(not np.isin(train_of[p], UNITS[p]).any() for p in INC_PATIENTS)
    PROT[prot] = {"train_of": train_of}
pool_c = pd.Series(np.concatenate([Y[s["pool"]] for s in SPLIT.values()])).value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)
test_c = pd.Series(np.concatenate([Y[s["test"]] for s in SPLIT.values()])).value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)
print(f"INCART: {len(INC_PATIENTS)} patients | pool beats {pool_c.to_dict()} | test beats {test_c.to_dict()}")
miss = {c: sum(1 for s in SPLIT.values() if (Y[s["test"]] == c).sum() >= 10 and (Y[s["pool"][:200]] == c).sum() == 0) for c in ["S", "V", "F"]}
print("Patients with >= 10 test beats of a class but none in their first 200 beats (first-k cannot see them):", miss)
""")

md("## 5. Model code (notebooks 06/15/17, unchanged)")
SRC15 = (HERE / "build_nb15.py").read_text()
fn = SRC15[SRC15.index("def softmax_temperature"):SRC15.index("# inner folds over DS1 subjects")]
code(fn + r"""
def calibrate(X, train_idx):
    sgkf = StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=INNER_SPLIT_SEED)
    oof = np.zeros((len(train_idx), len(CLASS_NAMES)))
    for tr_rel, va_rel in sgkf.split(np.zeros(len(train_idx)), Y[train_idx], GROUPS[train_idx]):
        tr, va = train_idx[tr_rel], train_idx[va_rel]
        assert set(GROUPS[tr]).isdisjoint(set(GROUPS[va]))
        oof[va_rel] = fit_predict("xgb", X[tr], Y[tr], X[va], SEED)
    logits = to_logits(oof)
    T, _ = fit_temperature(logits, Y_IDX[train_idx].astype(int))
    tau = select_v_threshold(Y[train_idx], softmax_temperature(logits, T)[:, V_IDX])
    return T, tau

def patient_seed(p, k):
    return (zlib.crc32(f"{p}|{k}".encode()) + SEED) % (2**31)

def kmeans_medoids(Z, k, seed):
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Z)
    out = []
    for j in range(k):
        m = np.flatnonzero(km.labels_ == j)
        if len(m):
            out.append(m[np.argmin(((Z[m] - km.cluster_centers_[j]) ** 2).sum(axis=1))])
    return np.array(out, dtype=int)

def select(strategy, k, p, n, Xpool, draw=0):
    # k positions into the pool. No labels used.
    if strategy == "first":
        idx = np.arange(k)
    elif strategy == "random":
        idx = np.random.default_rng(patient_seed(p, k) + 1000 * draw).choice(n, k, replace=False)
    elif strategy == "diversity":
        Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(Xpool))
        idx = kmeans_medoids(Z, k, patient_seed(p, k))
        if len(idx) < k:                                   # empty clusters: fill with random pool beats
            rest = np.setdiff1d(np.arange(n), idx)
            idx = np.r_[idx, np.random.default_rng(patient_seed(p, k)).choice(rest, k - len(idx), replace=False)]
    else:
        raise ValueError(strategy)
    idx = np.asarray(idx, dtype=int)
    assert len(idx) == k and len(np.unique(idx)) == k and idx.min() >= 0 and idx.max() < n
    return idx
""")

md(r"""
## 6. Experiment A: zero-shot, MIT-BIH → INCART

One model on all 43 MIT-BIH subjects, tested on every INCART beat. Two feature sets: the base features (`plain`: `v2` = 39 features of notebook 20 by default, `v1` = the 38 of notebook 06) and base + patient-relative features (`norm`, label-free). For reference, MIT-BIH LOSO with the same model gave macro-F1 0.505 (notebook 06/13).
""")
code(r"""
config = {"protocols": PROTOCOLS, "k_grid": K_GRID, "strategies": STRATEGIES, "random_repeats": RANDOM_REPEATS, "seed": SEED,
          "pool_fraction": POOL_FRACTION, "calib_window": CALIB_WINDOW, "gap": GAP_BEATS, "upweight": UPWEIGHT,
          "hyperparameters": HYPERPARAMETERS, "inner_split_seed": INNER_SPLIT_SEED, "synthetic": IS_SYNTHETIC,
          "n_beats": int(len(Y)), "incart_lead": "II", "align_r": ALIGN_R, "sym_incart": SYM_INCART}
if FEATURE_VERSION != "v1":                         # v1 keeps its old run id, so old caches are reused
    config["features"] = FEATURE_COLUMNS
CONFIG_ID = hashlib.sha256(json.dumps({k: v for k, v in config.items() if k not in ("protocols", "k_grid", "random_repeats")},
                                      sort_keys=True, default=str).encode()).hexdigest()[:10]
CACHE = REPO_ROOT / "artifacts" / "incart_18" / f"run_{CONFIG_ID}"
CACHE.mkdir(parents=True, exist_ok=True)
OUT_DIR = REPO_ROOT / "results" / (f"{date.today().isoformat()}_incart_18_{FEATURE_VERSION}" + ("" if MODE == "full" else "_quick"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Cache:", CACHE.resolve(), "\nResults:", OUT_DIR.resolve())
INC_ROWS = np.flatnonzero(DB == "INCART")

def k0_model(prot, p, feats="norm"):
    # MIT2INCART: one MIT-BIH model for all INCART beats. LOSO_INCART: one model per held-out patient.
    X = X_NORM if feats == "norm" else X_ALL
    key = f"MIT_{feats}" if prot == "MIT2INCART" else f"{prot}_{p}"
    path = CACHE / f"k0_{key}.npz"
    if not path.exists():
        tr = MIT_ROWS if prot == "MIT2INCART" else PROT[prot]["train_of"][p]
        T, tau = calibrate(X, tr)
        ev = INC_ROWS if prot == "MIT2INCART" else UNITS[p]
        probs = softmax_temperature(to_logits(fit_predict("xgb", X[tr], Y[tr], X[ev], SEED)), T)
        np.savez_compressed(path, rows=ev.astype(np.int32), probs=probs.astype(np.float32), T=T, tau=tau)
    d = np.load(path)
    pos = pd.Series(np.arange(len(d["rows"])), index=d["rows"])
    return pos, d["probs"].astype(np.float64), float(d["T"]), float(d["tau"])

def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)

def patient_counts(y_by_p, pred_by_p):
    # per-patient TP / FP / FN for each class -> {class: [tp, fp, fn] arrays over patients}
    G = len(y_by_p); out = {c: [np.zeros(G), np.zeros(G), np.zeros(G)] for c in CLASS_NAMES}
    for gi, (y, pr) in enumerate(zip(y_by_p, pred_by_p)):
        for c, i in CLASS_INDEX.items():
            out[c][0][gi] = ((y == i) & (pr == i)).sum(); out[c][1][gi] = ((y != i) & (pr == i)).sum(); out[c][2][gi] = ((y == i) & (pr != i)).sum()
    return out

def boot_metrics(cnt, W):
    b = {}
    for c in CLASS_NAMES:
        v = f1(*(W @ x for x in cnt[c])); v[(W @ (cnt[c][0] + cnt[c][2])) == 0] = np.nan; b[f"{c}_F1"] = v
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        b["macro_F1"] = np.nanmean(np.stack([b[f"{c}_F1"] for c in CLASS_NAMES]), axis=0)
    return b

def per_patient_macro(cnt):
    G = len(cnt["N"][0]); m = np.full(G, np.nan)
    for gi in range(G):
        m[gi] = np.mean([float(f1(cnt[c][0][gi], cnt[c][1][gi], cnt[c][2][gi])) for c in CLASS_NAMES if cnt[c][0][gi] + cnt[c][2][gi] > 0])
    return m

G = len(INC_PATIENTS)
_rng = np.random.default_rng(BOOTSTRAP_SEED)
WB = np.stack([np.bincount(_rng.integers(0, G, G), minlength=G) for _ in range(BOOTSTRAP_REPS)]).astype(float)
W1 = np.ones((1, G))
ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))

zs_rows, ZS_PRED = [], {}
for feats in ["plain", "norm"]:
    pos, probs, T, tau = k0_model("MIT2INCART", None, feats)
    for part in ["all", "test"]:
        rows_by_p = [SPLIT[p][part] for p in INC_PATIENTS]
        pr_by_p = [probs[pos[r].to_numpy()] for r in rows_by_p]
        y_by_p = [Y_IDX[r].astype(int) for r in rows_by_p]
        pred_by_p = [apply_v_threshold(x, tau) for x in pr_by_p]
        cnt = patient_counts(y_by_p, pred_by_p); pt, bt = boot_metrics(cnt, W1), boot_metrics(cnt, WB)
        y, pr, pred = np.concatenate(y_by_p), np.concatenate(pr_by_p), np.concatenate(pred_by_p)
        r = {"features": feats, "beats": part, "n": len(y), "accuracy": float((pred == y).mean()),
             "macro_F1": float(pt["macro_F1"][0]), "macro_F1_ci": "[{:.3f}, {:.3f}]".format(*ci(bt["macro_F1"]))}
        for c, i in CLASS_INDEX.items():
            tp, fp, fn = (cnt[c][j].sum() for j in range(3))
            r[f"{c}_Se"] = tp / max(tp + fn, 1); r[f"{c}_+P"] = tp / max(tp + fp, 1); r[f"{c}_F1"] = float(pt[f"{c}_F1"][0])
            if c != "N":
                r[f"{c}_AP"] = float(average_precision_score(y == i, pr[:, i]))
        zs_rows.append(r)
        if part == "all":
            ZS_PRED[feats] = (y, pred, cnt)
ZS = pd.DataFrame(zs_rows)
ZS.to_csv(OUT_DIR / "18A_zero_shot.csv", index=False)
display(ZS.round(3))
y, pred, _ = ZS_PRED["plain"]
cm = pd.DataFrame(np.array([[((y == i) & (pred == j)).sum() for j in range(4)] for i in range(4)]),
                  index=[f"true_{c}" for c in CLASS_NAMES], columns=[f"pred_{c}" for c in CLASS_NAMES])
print("Confusion matrix, zero-shot plain, all INCART beats:"); display(cm)
cm.to_csv(OUT_DIR / "18A_confusion_plain.csv")
""")

md(r"""
## 7. Experiment B: which beats to label (first vs random vs diversity)

Per patient: the k = 0 model predicts pool and test; each strategy picks k pool beats; one fit per (strategy, k, draw) on the training set + chosen beats ×20, with the k = 0 temperature and V threshold. All fits are cached.
""")
code(r"""
def arm_keys(strat, k):
    return [f"random_d{d}_k{k}" for d in range(1 + RANDOM_REPEATS)] if strat == "random" else [f"{strat}_k{k}"]

OUT = {}
t0 = time.time()
for prot in PROTOCOLS:
    for n_done, p in enumerate(INC_PATIENTS, 1):
        pool, test = SPLIT[p]["pool"], SPLIT[p]["test"]
        pos, probs0, T, tau = k0_model(prot, p, "norm")
        path = CACHE / f"{prot}_patient_{p}.npz"
        have = dict(np.load(path)) if path.exists() else {}
        new = False; tr = PROT[prot]["train_of"][p]
        for k in [k for k in K_GRID if k > 0]:
            for strat in STRATEGIES:
                for d, key in enumerate(arm_keys(strat, k)):
                    if key in have:
                        continue
                    chosen = pool[select(strat, k, p, len(pool), X_NORM[pool], draw=d)]
                    assert not np.isin(chosen, test).any()
                    trk = np.r_[tr, chosen]; mult = np.r_[np.ones(len(tr)), np.full(k, float(UPWEIGHT))]
                    have[key] = softmax_temperature(to_logits(fit_predict("xgb", X_NORM[trk], Y[trk], X_NORM[test], SEED, weight_mult=mult)), T).astype(np.float32)
                    have[f"sel_{key}"] = chosen.astype(np.int32); new = True
        if new:
            np.savez_compressed(path, **have)
        OUT[(prot, p)] = {"test": test, "tau": tau, "k0": probs0[pos[test].to_numpy()], **{a: np.asarray(v) for a, v in have.items()}}
        print(f"{prot} [{n_done}/{G}] {p} {'' if new else '(cached)'} | {(time.time() - t0) / 60:.1f} min", flush=True)
if FIT_TIMES:
    print(f"Mean fit time {np.mean(FIT_TIMES):.1f}s over {len(FIT_TIMES)} fits")
""")

md(r"""
### 7a. Label yield

Labeled beats per true class, summed over patients (for `random`: mean over draws), and how many patients with ≥ 10 test beats of a class got at least one beat of it labeled. This is the mechanism: a strategy can only teach the model classes it labels.
""")
code(r"""
yrows = []
for prot in PROTOCOLS:
    for k in [k for k in K_GRID if k > 0]:
        for strat in STRATEGIES:
            keys = arm_keys(strat, k); r = {"protocol": prot, "k": k, "strategy": strat}
            for c in CLASS_NAMES:
                r[f"labeled_{c}"] = float(np.mean([sum((Y[OUT[(prot, p)][f"sel_{key}"]] == c).sum() for p in INC_PATIENTS) for key in keys]))
            for c in ["S", "V", "F"]:
                need = [p for p in INC_PATIENTS if (Y[SPLIT[p]["test"]] == c).sum() >= 10]
                cov = np.mean([sum(1 for p in need if (Y[OUT[(prot, p)][f"sel_{key}"]] == c).any()) for key in keys])
                r[f"{c}_covered"] = f"{cov:.1f}/{len(need)}" if len(keys) > 1 else f"{int(cov)}/{len(need)}"
            yrows.append(r)
YIELD = pd.DataFrame(yrows)
YIELD.to_csv(OUT_DIR / "18B_label_yield.csv", index=False)
display(YIELD)
""")

md(r"""
### 7b. Results on the test halves and paired Δ

Pooled over the 32 patients. CIs resample patients with the same resamples for every arm, so each Δ is paired. `random` = mean over its draws (point and every resample).
""")
code(r"""
def arm_eval(prot, strat, k):
    keys = ["k0"] if k == 0 else arm_keys(strat, k)
    y_by_p = [Y_IDX[OUT[(prot, p)]["test"]].astype(int) for p in INC_PATIENTS]
    pts, bts, aps, pps = [], [], [], []
    for key in keys:
        pr_by_p = [OUT[(prot, p)][key].astype(np.float64) for p in INC_PATIENTS]
        cnt = patient_counts(y_by_p, [apply_v_threshold(x, OUT[(prot, p)]["tau"]) for x, p in zip(pr_by_p, INC_PATIENTS)])
        pts.append(boot_metrics(cnt, W1)); bts.append(boot_metrics(cnt, WB)); pps.append(per_patient_macro(cnt))
        y, pr = np.concatenate(y_by_p), np.concatenate(pr_by_p)
        aps.append({f"{c}_AP": float(average_precision_score(y == CLASS_INDEX[c], pr[:, CLASS_INDEX[c]])) for c in ["S", "V", "F"]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        point = {m: float(np.nanmean([x[m][0] for x in pts])) for m in pts[0]}
        boot = {m: np.nanmean(np.stack([x[m] for x in bts]), axis=0) for m in bts[0]}
    point.update({m: float(np.mean([a[m] for a in aps])) for m in aps[0]})
    return point, boot, np.mean(pps, axis=0)

METRICS = ["macro_F1", "S_F1", "V_F1", "F_F1"]
res_rows, delta_rows, PP = [], [], []
for prot in PROTOCOLS:
    E = {(s, k): arm_eval(prot, s, k) for k in K_GRID for s in (["none"] if k == 0 else STRATEGIES)}
    for (s, k), (pt, _, _) in E.items():
        res_rows.append({"protocol": prot, "strategy": s, "k": k, **pt})
    for k in [k for k in K_GRID if k > 0]:
        for a, b in [("random", "first"), ("diversity", "first"), ("diversity", "random"), ("first", "none")]:
            kb = 0 if b == "none" else k
            for m in METRICS:
                d = E[(a, k)][1][m] - E[(b, kb)][1][m]
                lo, hi = ci(d)
                delta_rows.append({"protocol": prot, "k": k, "comparison": f"{a} - {b}", "metric": m,
                                   "delta": E[(a, k)][0][m] - E[(b, kb)][0][m], "ci_low": lo, "ci_high": hi,
                                   "P(delta<=0)": float(np.nanmean(d <= 0)),
                                   "patients_better": f"{int((E[(a, k)][2] > E[(b, kb)][2] + 1e-12).sum())}/{G}" if m == "macro_F1" else ""})
    kmax = max(K_GRID)
    pp = pd.DataFrame({"protocol": prot, "patient": INC_PATIENTS,
                       **{f"test_{c}": [int((Y[SPLIT[p]["test"]] == c).sum()) for p in INC_PATIENTS] for c in CLASS_NAMES},
                       "macro_F1_k0": E[("none", 0)][2], **{f"macro_F1_{s}_k{kmax}": E[(s, kmax)][2] for s in STRATEGIES}})
    PP.append(pp)
RES = pd.DataFrame(res_rows); DELTA = pd.DataFrame(delta_rows); PP = pd.concat(PP, ignore_index=True)
RES.to_csv(OUT_DIR / "18B_results.csv", index=False); DELTA.to_csv(OUT_DIR / "18B_deltas.csv", index=False)
PP.to_csv(OUT_DIR / "18B_per_patient.csv", index=False)
REC_TABLE.to_csv(OUT_DIR / "18_incart_records.csv", index=False); PAT_TABLE.to_csv(OUT_DIR / "18_incart_patients.csv", index=False)
display(RES[["protocol", "strategy", "k", "macro_F1", "N_F1", "S_F1", "V_F1", "F_F1", "S_AP", "V_AP", "F_AP"]].round(3))
print("Paired deltas (a gain counts when the CI excludes 0):")
display(DELTA[DELTA["metric"] == "macro_F1"].round(3))
display(DELTA[(DELTA["metric"] != "macro_F1") & (DELTA["comparison"] == "diversity - first")].round(3))
""")

md("## 8. Figure")
code(r"""
COL = {"first": "#666666", "random": "#e17055", "diversity": "#00b894"}
fig, axes = plt.subplots(len(PROTOCOLS), 3, figsize=(13, 3.6 * len(PROTOCOLS)), squeeze=False, sharey=True)
xs = list(range(len(K_GRID)))
for row, prot in zip(axes, PROTOCOLS):
    for ax, m in zip(row, ["macro_F1", "S_F1", "F_F1"]):
        base = RES[(RES["protocol"] == prot) & (RES["k"] == 0)][m].iloc[0]
        for s in STRATEGIES:
            ys = [base] + [RES[(RES["protocol"] == prot) & (RES["strategy"] == s) & (RES["k"] == k)][m].iloc[0] for k in K_GRID if k > 0]
            ax.plot(xs, ys, marker="o", lw=2, color=COL[s], label=s, ls="--" if s == "first" else "-")
        ax.set_title(f"{prot}: {m.replace('_', ' ')}", loc="left"); ax.set_xticks(xs, [str(k) for k in K_GRID]); ax.set_ylim(0, 1)
        ax.set_xlabel("labeled beats of the new patient (k)"); ax.grid(axis="y", color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("INCART (32 patients): which beats to label" + ("  [SYNTHETIC]" if IS_SYNTHETIC else ""), x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(OUT_DIR / "18_strategies.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT_DIR / "18_strategies.pdf", bbox_inches="tight")
plt.show()
""")

md("## 9. Save the run record")
code(r"""
kmax = max(K_GRID)
zs = ZS[(ZS["beats"] == "all")].set_index("features")
summary = {"notebook": "18_incart_validation", "mode": MODE, "config_id": CONFIG_ID, "protocols": PROTOCOLS, "k_grid": K_GRID,
           "random_draws": 1 + RANDOM_REPEATS, "incart_beats": INC_COUNTS.to_dict(), "roundtrip_median_spearman": float(rho.median()),
           "zero_shot_all_beats": {f: {m: float(zs.loc[f, m]) for m in ["macro_F1", "S_F1", "V_F1", "F_F1", "accuracy"]} for f in zs.index},
           "results_at_kmax": {prot: {s: {m: float(RES[(RES.protocol == prot) & (RES.strategy == s) & (RES.k == kmax)][m].iloc[0]) for m in METRICS}
                                      for s in STRATEGIES} for prot in PROTOCOLS},
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                        "xgboost": __import__("xgboost").__version__, "wfdb": wfdb.__version__, "scipy": scipy.__version__},
           "align_r": ALIGN_R, "limitations": ["INCART lead II vs MIT-BIH MLII: similar but not identical leads.",
                           "INCART beat positions were not manually corrected (PhysioNet note); records aligned by median R offset when ALIGN_R. Wavelet detail features are shift-variant.",
                           "Records of one patient are joined in record order; their real time gap is unknown.",
                           "F rests on few INCART patients (see 18_incart_patients.csv).", "One seed (42)."]}
json.dump(summary, open(OUT_DIR / "18_run_summary.json", "w"), indent=2, default=str)
print(json.dumps(summary["zero_shot_all_beats"], indent=1)); print(json.dumps(summary["results_at_kmax"], indent=1))
print("Saved to:", OUT_DIR.resolve())
dm = DELTA[(DELTA.metric == "macro_F1") & (DELTA.k == kmax) & (DELTA.comparison == "diversity - first")]
print("\nEXPERIMENT_LOG line to paste:")
print(f"| {date.today().isoformat()} | 18 INCART validation ({MODE}, {', '.join(PROTOCOLS)}, k={K_GRID}) | zero-shot MIT→INCART macro-F1 "
      f"{zs.loc['plain', 'macro_F1']:.3f} (S {zs.loc['plain', 'S_F1']:.2f}, F {zs.loc['plain', 'F_F1']:.2f}); " +
      "; ".join(f"{r.protocol} k={kmax} diversity − first {r.delta:+.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]" for r in dm.itertuples()) + " | |")
""")

md(r"""
## How to read this

* **3a first.** If record 100 does not match notebook 05, nothing else counts. The round-trip correlations show which features the 257 Hz sampling blurs (high-frequency wavelet bands `cD1`/`cD2` are the usual suspects).
* **A (zero-shot)** tells you whether the paradox (high accuracy, low S/F F1) also appears across databases. Compare its macro-F1 with MIT-BIH LOSO (0.505).
* **B** is the replication of notebook 17. The claim survives if `diversity − first` and `random − first` have CIs above 0 on INCART too. `diversity − random` near 0 would again say that spreading the labels is what matters.
* **Label yield** explains the F1 changes. INCART F is rare and concentrated, so read F-F1 per patient (`18B_per_patient.csv`), not as a general result.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = HERE.parents[0] / "notebooks" / "18_incart_validation.ipynb"
nbf.write(nb, out)
print("Wrote", out)
