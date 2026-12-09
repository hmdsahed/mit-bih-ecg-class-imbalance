"""Builds notebooks/17_active_learning.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_version as FV

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(FV.fill(s).strip("\n")))
HERE = Path(__file__).resolve().parent

md(r"""
# 17 — Active learning: which beats of a new patient should a cardiologist label?

**Background.** Notebooks 13 and 15 labeled the **first k beats** of each new patient. Notebook 16 showed why that fails for F: in record 213 the first 200 beats hold only 1 F beat, so the model never sees the patient's F beats. Here the k labels are **chosen**, without looking at labels, from an early part of the recording.

**Design (fixed before any result).**
* Each test patient, in time order: `[ pool = first half of the beats | 10-beat gap | test = second half ]`. Every strategy picks its k beats from the **same pool** and is scored on the **same test beats**.
* The selection uses only the k = 0 model's probabilities and the beats' features. Labels are revealed only for the k chosen beats.
* Model: `M3_XGB` + patient-relative features, the chosen beats weighted ×20 (notebook 13 `norm_add_w20`, the best arm). Temperature and V threshold come from inner CV over the training patients (k = 0 values reused for every k, as in notebooks 13 and 15).

| Strategy | How the k beats are picked (no labels used) |
|---|---|
| `first` | first k beats (notebooks 13/15 baseline) |
| `random` | k random pool beats (control) |
| `uncertainty` | smallest margin between the top two class probabilities |
| `rare` | highest 1 − P(N): the beats most likely to be abnormal |
| `diversity` | k-means with k clusters on the pool's features, the beat nearest each centre |
| `hybrid` | half `rare`, half `diversity` |

* Protocols: **DS2** (train DS1, 22 DS2 records, notebook 15) and **LOSO** (43 subjects, notebook 13).

**Metrics.** Per class F1, macro-F1, AP on the test halves, pooled; **label yield** (how many S, V, F beats each strategy got labeled); paired Δ vs `first` at the same k with patient-bootstrap 95% CIs.

**How to run.** `MODE = "quick"` (DS2 only, k = 0/50, about 5–10 min on an M3). Then `MODE = "full"` (DS2 + LOSO, k = 0/25/50/100, about 2 h; set `PROTOCOLS = ["DS2"]` for a 30-min run). Every fit is cached, so you can stop and resume.
""")

md("## 1. Settings")
code(r"""
from pathlib import Path

# ===================== USER SETTINGS =====================
MODE = "quick"            # "quick" (DS2, k = 0/50) or "full" (DS2 + LOSO, k = 0/25/50/100)
PROTOCOLS = None          # None = by mode. Or e.g. ["DS2"] / ["LOSO"] / ["DS2", "LOSO"]
FEATURE_FILE = None       # None = search. Or e.g. Path("v6/mitdb_features_v6.pkl") or Path("artifacts/v6")
@@FV_SETTING@@
N_JOBS = -1
RANDOM_REPEATS = 0        # section 7b: extra random draws per patient (0 = use the one draw already cached; 4 = about 1 h of new fits)
# =========================================================

import os, sys, json, time, hashlib, warnings, zlib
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
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import average_precision_score

try:
    display
except NameError:
    display = print

assert MODE in {"quick", "full"}
PROTOCOLS = PROTOCOLS or (["DS2"] if MODE == "quick" else ["DS2", "LOSO"])
assert set(PROTOCOLS) <= {"DS2", "LOSO"}

# ---- fixed design ----
K_GRID = [0, 50] if MODE == "quick" else [0, 25, 50, 100]
STRATEGIES = ["first", "random", "uncertainty", "rare", "diversity", "hybrid"]
SEED = 42
POOL_FRACTION = 0.5       # pool = first half of each patient's beats; test = second half after the gap
CALIB_WINDOW = 200        # patient-relative statistics from the first 200 beats (label-free), as notebooks 13/15/16
GAP_BEATS = 10
UPWEIGHT = 20
BOOTSTRAP_REPS = 2000 if MODE == "full" else 300
BOOTSTRAP_SEED = 20261208
assert max(K_GRID) <= 200 and K_GRID[0] == 0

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
print("Repo root:", REPO_ROOT.resolve(), "| mode:", MODE, "| protocols:", PROTOCOLS, "| k:", K_GRID)
print("xgboost", __import__("xgboost").__version__, "| sklearn", sklearn.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
""")

LOADER = (HERE / "build_nb13.py").read_text()
exec(LOADER[LOADER.index('md("""\n## 2. Load the v6 feature table'):LOADER.index('md("""\n## 3. Time order')])
FV.add_cells(md, code)

md(r"""
## 3. Patients, pools, test halves and patient-relative features

* **DS2**: a patient = one DS2 record (202 separate from 201, which is in DS1), training set = DS1.
* **LOSO**: a patient = one of 43 subjects (201 + 202 together, 201 first), training set = the other 42.
* Patient-relative features per patient from its first 200 beats (label-free), as before.
""")
code(r"""
def time_rows(mask):
    r = np.flatnonzero(mask)
    r = r[np.lexsort((SAMPLE[r], RECORD[r]))]                     # 201 before 202
    for rec in np.unique(RECORD[r]):
        assert np.all(np.diff(SAMPLE[r][RECORD[r] == rec]) > 0)
    return r

def rel_features(units):
    # units: dict name -> time-ordered rows. Returns X with patient-relative columns appended (v1: 36, v2: 33)
    scale_cols = MORPH_COLUMNS
    ratio_cols = @@FV_REL_RATIO@@
    si = [FEATURE_COLUMNS.index(c) for c in scale_cols]; ri = [FEATURE_COLUMNS.index(c) for c in ratio_cols]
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

PROT = {}
for prot in PROTOCOLS:
    if prot == "DS2":
        assert set(np.unique(RECORD)) == set(DS1) | set(DS2)
        units = {r: time_rows(RECORD == r) for r in sorted(set(DS1) | set(DS2))}
        patients = DS2
        train_of = {p: np.flatnonzero(np.isin(RECORD, DS1)) for p in patients}   # one shared training set
        boot_group = {p: p for p in patients}
    else:
        units = {s: time_rows(GROUPS == s) for s in SUBJECTS}
        patients = SUBJECTS
        train_of = {p: np.flatnonzero(GROUPS != p) for p in patients}
        boot_group = {p: p for p in patients}
    X = rel_features(units)
    split = {}
    for p in patients:
        rows = units[p]
        n_pool = int(len(rows) * POOL_FRACTION)
        pool, test = rows[:n_pool], rows[n_pool + GAP_BEATS:]
        assert n_pool >= max(K_GRID) and len(test) >= 300 and not np.isin(train_of[p], rows).any()
        split[p] = {"pool": pool, "test": test}
    PROT[prot] = {"X": X, "patients": patients, "train_of": train_of, "split": split}
    pool_c = pd.Series(np.concatenate([Y[s["pool"]] for s in split.values()])).value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)
    test_c = pd.Series(np.concatenate([Y[s["test"]] for s in split.values()])).value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)
    print(f"{prot}: {len(patients)} patients | pool beats {pool_c.to_dict()} | test beats {test_c.to_dict()}")
    # patients whose rare class appears in the test half but is absent from the first 200 beats: where first-k cannot help
    miss = {c: sum(1 for s in split.values() if (Y[s["test"]] == c).sum() >= 10 and (Y[s["pool"][:200]] == c).sum() == 0) for c in ["S", "V", "F"]}
    print(f"   patients with >= 10 test beats of a class but none in their first 200 beats: {miss}")
""")

md("## 4. Model code (notebooks 06/15, unchanged) and the selection strategies")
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

def select(strategy, k, p, pool, p0, Xpool):
    # returns k positions into `pool`. p0 = k = 0 probabilities on the pool, Xpool = its features. No labels used.
    n = len(pool)
    if strategy == "first":
        idx = np.arange(k)
    elif strategy == "random":
        idx = np.random.default_rng(patient_seed(p, k)).choice(n, k, replace=False)
    elif strategy == "uncertainty":
        s = np.sort(p0, axis=1); idx = np.argsort(s[:, -1] - s[:, -2], kind="stable")[:k]
    elif strategy == "rare":
        idx = np.argsort(-(1 - p0[:, N_IDX]), kind="stable")[:k]
    elif strategy in ("diversity", "hybrid"):
        Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(Xpool))
        if strategy == "diversity":
            idx = kmeans_medoids(Z, k, patient_seed(p, k))
        else:
            rare = np.argsort(-(1 - p0[:, N_IDX]), kind="stable")[:k // 2]
            div = [i for i in kmeans_medoids(Z, k, patient_seed(p, k)) if i not in set(rare)]
            idx = np.r_[rare, div[:k - len(rare)]]
        if len(idx) < k:                                          # duplicates / empty clusters: fill by rare score
            extra = [i for i in np.argsort(-(1 - p0[:, N_IDX]), kind="stable") if i not in set(idx)]
            idx = np.r_[idx, extra[:k - len(idx)]]
    else:
        raise ValueError(strategy)
    idx = np.asarray(idx, dtype=int)
    assert len(idx) == k and len(np.unique(idx)) == k and idx.min() >= 0 and idx.max() < n
    return idx
""")

md(r"""
## 5. Run (cached per patient)

Per patient: the k = 0 model (shared by all DS2 records) predicts pool and test; each strategy picks k pool beats; one fit per (strategy, k) on training set + chosen beats ×20. `first` at the same k is the comparator.
""")
code(r"""
config = {"protocols": PROTOCOLS, "k_grid": K_GRID, "strategies": STRATEGIES, "seed": SEED, "pool_fraction": POOL_FRACTION,
          "calib_window": CALIB_WINDOW, "gap": GAP_BEATS, "upweight": UPWEIGHT, "hyperparameters": HYPERPARAMETERS,
          "inner_split_seed": INNER_SPLIT_SEED, "synthetic": IS_SYNTHETIC, "n_beats": int(len(Y))}
if FEATURE_VERSION != "v1":                         # v1 keeps its old run id, so old caches are reused
    config["features"] = FEATURE_COLUMNS
CONFIG_ID = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:10]
CACHE = REPO_ROOT / "artifacts" / "active_learning_17" / f"run_{CONFIG_ID}"
CACHE.mkdir(parents=True, exist_ok=True)
print("Cache:", CACHE.resolve())

def k0_model(prot, p):
    # DS2: one DS1 model for all records. LOSO: one model per held-out subject.
    P = PROT[prot]; key = "DS1" if prot == "DS2" else p
    path = CACHE / f"{prot}_k0_{key}.npz"
    if not path.exists():
        tr = P["train_of"][p]
        T, tau = calibrate(P["X"], tr)
        ev = np.concatenate([np.r_[s["pool"], s["test"]] for s in P["split"].values()]) if prot == "DS2" else np.r_[P["split"][p]["pool"], P["split"][p]["test"]]
        probs = softmax_temperature(to_logits(fit_predict("xgb", P["X"][tr], Y[tr], P["X"][ev], SEED)), T)
        np.savez_compressed(path, rows=ev.astype(np.int32), probs=probs.astype(np.float32), T=T, tau=tau)
    d = np.load(path)
    return dict(zip(d["rows"].tolist(), range(len(d["rows"])))), d["probs"].astype(np.float64), float(d["T"]), float(d["tau"])

OUT = {}         # (prot, p) -> dict
t0 = time.time()
for prot in PROTOCOLS:
    P = PROT[prot]
    for n_done, p in enumerate(P["patients"], 1):
        pool, test = P["split"][p]["pool"], P["split"][p]["test"]
        pos, probs0, T, tau = k0_model(prot, p)
        p0_pool = probs0[[pos[i] for i in pool]]; p0_test = probs0[[pos[i] for i in test]]
        path = CACHE / f"{prot}_patient_{p}.npz"
        have = dict(np.load(path)) if path.exists() else {}
        new = False
        tr = P["train_of"][p]
        for k in [k for k in K_GRID if k > 0]:
            for strat in STRATEGIES:
                key = f"{strat}_k{k}"
                if key not in have:
                    sel = select(strat, k, p, pool, p0_pool, P["X"][pool])
                    chosen = pool[sel]
                    assert not np.isin(chosen, test).any()
                    trk = np.r_[tr, chosen]
                    mult = np.r_[np.ones(len(tr)), np.full(k, float(UPWEIGHT))]
                    have[key] = softmax_temperature(to_logits(fit_predict("xgb", P["X"][trk], Y[trk], P["X"][test], SEED, weight_mult=mult)), T).astype(np.float32)
                    have[f"sel_{key}"] = chosen.astype(np.int32)
                    new = True
        if new:
            np.savez_compressed(path, **have)
        OUT[(prot, p)] = {"test": test, "tau": tau, "k0": p0_test, **{k_: np.asarray(v) for k_, v in have.items()}}
        print(f"{prot} [{n_done}/{len(P['patients'])}] {p:>8} {'(cached)' if not new else ''} | {(time.time() - t0) / 60:.1f} min", flush=True)
if FIT_TIMES:
    print(f"Mean fit time {np.mean(FIT_TIMES):.1f}s")
""")

md(r"""
## 6. Label yield: which beats did each strategy get labeled?

Counts of chosen beats per true class, summed over patients, and the number of patients whose chosen set contains at least one beat of a class that is present in their test half. This shows **why** a strategy helps (or not), before any F1.
""")
code(r"""
OUT_DIR = REPO_ROOT / "results" / (f"{date.today().isoformat()}_active_learning_17_{FEATURE_VERSION}" + ("" if MODE == "full" else "_quick"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
yrows = []
for prot in PROTOCOLS:
    for k in [k for k in K_GRID if k > 0]:
        for strat in STRATEGIES:
            r = {"protocol": prot, "k": k, "strategy": strat}
            for c in CLASS_NAMES:
                r[f"labeled_{c}"] = int(sum((Y[OUT[(prot, p)][f"sel_{strat}_k{k}"]] == c).sum() for p in PROT[prot]["patients"]))
            for c in ["S", "V", "F"]:
                need = [p for p in PROT[prot]["patients"] if (Y[OUT[(prot, p)]["test"]] == c).sum() >= 10]
                r[f"{c}_covered"] = f"{sum(1 for p in need if (Y[OUT[(prot, p)][f'sel_{strat}_k{k}']] == c).any())}/{len(need)}"
            yrows.append(r)
YIELD = pd.DataFrame(yrows)
YIELD.to_csv(OUT_DIR / "17_label_yield.csv", index=False)
print("X_covered = patients with >= 10 test beats of class X whose chosen beats include at least one X")
display(YIELD)
""")

md(r"""
## 7. Results on the test halves, paired Δ vs `first`

Pooled over patients. CIs resample patients (the same resamples for every arm, so Δ is paired).
""")
code(r"""
def f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)

ARMS = [("none", 0)] + [(s, k) for k in K_GRID if k > 0 for s in STRATEGIES]
res_rows, delta_rows, BOOT = [], [], {}
for prot in PROTOCOLS:
    pats = PROT[prot]["patients"]; G = len(pats)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(BOOTSTRAP_REPS)]).astype(float)
    y = np.concatenate([Y_IDX[OUT[(prot, p)]["test"]] for p in pats]).astype(int)
    g = np.concatenate([np.full(len(OUT[(prot, p)]["test"]), i) for i, p in enumerate(pats)])
    tagF = np.concatenate([np.full(len(OUT[(prot, p)]["test"]), p in ("208", "213")) for p in pats])
    for strat, k in ARMS:
        pr = np.concatenate([OUT[(prot, p)]["k0" if k == 0 else f"{strat}_k{k}"].astype(np.float64) for p in pats])
        pred = np.concatenate([apply_v_threshold(OUT[(prot, p)]["k0" if k == 0 else f"{strat}_k{k}"].astype(np.float64), OUT[(prot, p)]["tau"]) for p in pats])
        r = {"protocol": prot, "strategy": strat, "k": k, "test_beats": len(y), "accuracy": float((pred == y).mean())}
        b = {}
        for c, i in CLASS_INDEX.items():
            yt, yp = y == i, pred == i
            cnt = [np.bincount(g[m], minlength=G).astype(float) for m in (yt & yp, ~yt & yp, yt & ~yp)]
            r[f"{c}_F1"] = float(f1(*(x.sum() for x in cnt)))
            if c != "N":
                r[f"{c}_AP"] = float(average_precision_score(yt, pr[:, i])) if yt.any() else np.nan
            bb = f1(*(W @ x for x in cnt)); bb[(W @ (cnt[0] + cnt[2])) == 0] = np.nan; b[f"{c}_F1"] = bb
        r["macro_F1"] = float(np.mean([r[f"{c}_F1"] for c in CLASS_NAMES if (y == CLASS_INDEX[c]).any()]))
        b["macro_F1"] = np.nanmean(np.stack([b[f"{c}_F1"] for c in CLASS_NAMES]), axis=0)
        if tagF.any() and (y[tagF] == F_IDX).any():
            m = tagF; yt = y[m] == F_IDX; tp = int((yt & (pred[m] == F_IDX)).sum()); fp = int((~yt & (pred[m] == F_IDX)).sum())
            r["F_F1_208_213"] = float(f1(tp, fp, int(yt.sum()) - tp)); r["F_AP_208_213"] = float(average_precision_score(yt, pr[m][:, F_IDX]))
        res_rows.append(r); BOOT[(prot, strat, k)] = b
    for strat, k in ARMS:
        if k == 0 or strat == "first":
            continue
        for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]:
            d = BOOT[(prot, strat, k)][m] - BOOT[(prot, "first", k)][m]
            pt = [x for x in res_rows if x["protocol"] == prot and x["k"] == k]
            point = next(x for x in pt if x["strategy"] == strat)[m] - next(x for x in pt if x["strategy"] == "first")[m]
            delta_rows.append({"protocol": prot, "strategy": strat, "k": k, "metric": m, "delta_vs_first": point,
                               "ci_low": np.nanpercentile(d, 2.5), "ci_high": np.nanpercentile(d, 97.5), "P(delta<=0)": float(np.nanmean(d <= 0))})
RES = pd.DataFrame(res_rows); DELTA = pd.DataFrame(delta_rows)
RES.to_csv(OUT_DIR / "17_results.csv", index=False); DELTA.to_csv(OUT_DIR / "17_delta_vs_first.csv", index=False)
show = ["protocol", "strategy", "k", "macro_F1", "N_F1", "S_F1", "V_F1", "F_F1", "S_AP", "F_AP"] + [c for c in ["F_F1_208_213", "F_AP_208_213"] if c in RES]
display(RES[show].round(3))
print("Paired delta vs `first` at the same k (a gain counts when its CI excludes 0):")
display(DELTA[DELTA["k"] == max(K_GRID)].round(3))

# ---- checks ----
for prot in PROTOCOLS:
    k0 = RES[(RES["protocol"] == prot) & (RES["k"] == 0)].iloc[0]
    print(f"{prot} k = 0 macro-F1 on test halves: {k0['macro_F1']:.3f} (notebooks 13/15 label-free arm: about 0.51-0.55; a different test segment, so only roughly comparable)")
    if not IS_SYNTHETIC and not 0.35 <= k0["macro_F1"] <= 0.75:
        print("WARNING: k = 0 is far from earlier notebooks. Check FEATURE_FILE.")
""")

md(r"""
## 7b. Diversity vs random: paired test

Is choosing beats by **diversity** (k-means medoids) better than choosing them **at random** from the same pool? Same patients, same test beats, same patient-bootstrap resamples, so Δ = diversity − random is paired. With `RANDOM_REPEATS = 0` this reuses the cached fits (no training, about 1 min). With `RANDOM_REPEATS > 0`, extra random draws are fitted (cached) and Δ uses their mean, which removes the luck of a single random draw.

Also reported: in how many patients diversity has the higher macro-F1 (classes present in that patient's test half).
""")
code(r"""
rand_keys = lambda k: [f"random_k{k}"] + [f"random_r{r}_k{k}" for r in range(1, RANDOM_REPEATS + 1)]
if RANDOM_REPEATS:
    t0 = time.time()
    for prot in PROTOCOLS:
        P = PROT[prot]
        for p in P["patients"]:
            pool, test = P["split"][p]["pool"], P["split"][p]["test"]
            _, _, T, _ = k0_model(prot, p)
            path = CACHE / f"{prot}_patient_{p}.npz"
            have = dict(np.load(path)); new = False
            tr = P["train_of"][p]
            for r in range(1, RANDOM_REPEATS + 1):
                for k in [k for k in K_GRID if k > 0]:
                    key = f"random_r{r}_k{k}"
                    if key not in have:
                        chosen = pool[np.random.default_rng(patient_seed(p, k) + 1000 * r).choice(len(pool), k, replace=False)]
                        trk = np.r_[tr, chosen]; mult = np.r_[np.ones(len(tr)), np.full(k, float(UPWEIGHT))]
                        have[key] = softmax_temperature(to_logits(fit_predict("xgb", P["X"][trk], Y[trk], P["X"][test], SEED, weight_mult=mult)), T).astype(np.float32)
                        have[f"sel_{key}"] = chosen.astype(np.int32); new = True
                    OUT[(prot, p)][key] = np.asarray(have[key])
            if new:
                np.savez_compressed(path, **have)
        print(f"{prot}: extra random draws ready | {(time.time() - t0) / 60:.1f} min", flush=True)

def patient_counts(prot, key):
    pats = PROT[prot]["patients"]; G = len(pats)
    out = {c: [np.zeros(G), np.zeros(G), np.zeros(G)] for c in CLASS_NAMES}
    for gi, p in enumerate(pats):
        o = OUT[(prot, p)]; y = Y_IDX[o["test"]].astype(int)
        pred = apply_v_threshold(o[key].astype(np.float64), o["tau"])
        for c, i in CLASS_INDEX.items():
            out[c][0][gi] = ((y == i) & (pred == i)).sum(); out[c][1][gi] = ((y != i) & (pred == i)).sum(); out[c][2][gi] = ((y == i) & (pred != i)).sum()
    return out

def boot_metrics(cnt, W):
    b = {}
    for c in CLASS_NAMES:
        v = f1(*(W @ x for x in cnt[c])); v[(W @ (cnt[c][0] + cnt[c][2])) == 0] = np.nan; b[f"{c}_F1"] = v
    b["macro_F1"] = np.nanmean(np.stack([b[f"{c}_F1"] for c in CLASS_NAMES]), axis=0)
    return b

def per_patient_macro(cnt):
    G = len(cnt["N"][0]); m = np.full(G, np.nan)
    for gi in range(G):
        vals = [float(f1(cnt[c][0][gi], cnt[c][1][gi], cnt[c][2][gi])) for c in CLASS_NAMES if cnt[c][0][gi] + cnt[c][2][gi] > 0]
        m[gi] = np.mean(vals)
    return m

dvr = []
for prot in PROTOCOLS:
    G = len(PROT[prot]["patients"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(BOOTSTRAP_REPS)]).astype(float)
    W_point = np.ones((1, G))
    for k in [k for k in K_GRID if k > 0]:
        cd = patient_counts(prot, f"diversity_k{k}")
        crs = [patient_counts(prot, key) for key in rand_keys(k)]
        bd, pd_ = boot_metrics(cd, W), boot_metrics(cd, W_point)
        brs, prs = [boot_metrics(c, W) for c in crs], [boot_metrics(c, W_point) for c in crs]
        md_ = per_patient_macro(cd); mr = np.mean([per_patient_macro(c) for c in crs], axis=0)
        for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)      # resamples without a class give NaN, excluded
                d = bd[m] - np.nanmean(np.stack([b[m] for b in brs]), axis=0)
            point_r = float(np.nanmean([x[m][0] for x in prs]))
            dvr.append({"protocol": prot, "k": k, "metric": m, "random_draws": len(crs),
                        "diversity": float(pd_[m][0]), "random": point_r, "delta": float(pd_[m][0]) - point_r,
                        "ci_low": np.nanpercentile(d, 2.5), "ci_high": np.nanpercentile(d, 97.5), "P(delta<=0)": float(np.nanmean(d <= 0)),
                        "patients_diversity_better": f"{int((md_ > mr + 1e-12).sum())}/{G}" if m == "macro_F1" else "",
                        "patients_tied": int(np.isclose(md_, mr).sum()) if m == "macro_F1" else np.nan})
DVR = pd.DataFrame(dvr)
DVR.to_csv(OUT_DIR / "17b_diversity_vs_random.csv", index=False)
display(DVR.round(3))
for prot in PROTOCOLS:
    sub = DVR[(DVR["protocol"] == prot) & (DVR["metric"] == "macro_F1")]
    sig = sub[(sub["ci_low"] > 0)]["k"].tolist()
    print(f"{prot}: diversity > random on macro-F1 with CI excluding 0 at k = {sig if sig else 'none'}"
          + ("" if RANDOM_REPEATS else "  (one random draw; set RANDOM_REPEATS = 4 for a firmer comparison)"))
""")

md(r"""
## 7c. With and without record 232

Record 232 holds 75% of DS2's S beats (1,382 of 1,837), so pooled S results on DS2 mostly reflect one record. This section repeats the main comparison on all patients and on all patients except 232 (record 232 under DS2, subject 232 under LOSO). Cached fits only, no training. Random = mean over its draws, as in 7b. CIs resample the patients of each subset (same resamples for every arm, so Δ is paired).
""")
code(r"""
SUBSETS = {"all": lambda p: True, "without_232": lambda p: str(p) != "232"}
wo = []
for prot in PROTOCOLS:
    pats = PROT[prot]["patients"]; G = len(pats)
    cnt = {(a, k): patient_counts(prot, "k0" if a == "none" else f"{a}_k{k}") for a, k in [("none", 0)] + [(a, k) for k in K_GRID if k > 0 for a in ("first", "diversity")]}
    cnt_r = {k: [patient_counts(prot, key) for key in rand_keys(k)] for k in K_GRID if k > 0}
    for sub, keep in SUBSETS.items():
        idx = np.array([i for i, p in enumerate(pats) if keep(p)])
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        W = np.zeros((BOOTSTRAP_REPS, G)); W_point = np.zeros((1, G)); W_point[0, idx] = 1
        for b in range(BOOTSTRAP_REPS):
            W[b] += np.bincount(idx[rng.integers(0, len(idx), len(idx))], minlength=G)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            def arm(a, k, w):
                if a == "random":
                    ms = [boot_metrics(c, w) for c in cnt_r[k]]
                    return {m: np.nanmean(np.stack([x[m] for x in ms]), axis=0) for m in ms[0]}
                return boot_metrics(cnt[(a, k)], w)
            n_S = int(sum((Y[OUT[(prot, pats[i])]["test"]] == "S").sum() for i in idx))
            for k in [0] + [k for k in K_GRID if k > 0]:
                arms = ["none"] if k == 0 else ["first", "random", "diversity"]
                pt = {a: arm(a, k, W_point) for a in arms}
                bt = {a: arm(a, k, W) for a in arms} if k > 0 else {}
                for a in arms:
                    for m in ["macro_F1", "S_F1"]:
                        r = {"protocol": prot, "subset": sub, "patients": len(idx), "test_S_beats": n_S, "k": k, "strategy": a,
                             "metric": m, "value": float(pt[a][m][0])}
                        if a in ("random", "diversity"):
                            d = bt[a][m] - bt["first"][m]
                            r.update({"delta_vs_first": float(pt[a][m][0] - pt["first"][m][0]),
                                      "ci_low": np.nanpercentile(d, 2.5), "ci_high": np.nanpercentile(d, 97.5)})
                        wo.append(r)
WO232 = pd.DataFrame(wo)
WO232.to_csv(OUT_DIR / "17c_with_without_232.csv", index=False)
show = WO232.pivot_table(index=["protocol", "subset", "metric", "k"], columns="strategy", values="value").round(3)
display(show[[c for c in ["none", "first", "random", "diversity"] if c in show]])
print("Paired delta vs first:")
display(WO232.dropna(subset=["delta_vs_first"])[["protocol", "subset", "metric", "k", "strategy", "delta_vs_first", "ci_low", "ci_high"]].round(3))
""")

md("## 8. Figure: macro-F1, S-F1 and F-F1 against k, per strategy")
code(r"""
COL = {"first": "#666666", "random": "#b2bec3", "uncertainty": "#257de0", "rare": "#d63031", "diversity": "#00b894", "hybrid": "#6c5ce7"}
fig, axes = plt.subplots(len(PROTOCOLS), 3, figsize=(13, 3.6 * len(PROTOCOLS)), squeeze=False, sharey=True)
xs = list(range(len(K_GRID)))
for row, prot in zip(axes, PROTOCOLS):
    for ax, m in zip(row, ["macro_F1", "S_F1", "F_F1"]):
        base = RES[(RES["protocol"] == prot) & (RES["k"] == 0)][m].iloc[0]
        for s in STRATEGIES:
            ys = [base] + [RES[(RES["protocol"] == prot) & (RES["strategy"] == s) & (RES["k"] == k)][m].iloc[0] for k in K_GRID if k > 0]
            ax.plot(xs, ys, marker="o", lw=2.4 if s in ("first", "hybrid") else 1.5, color=COL[s], label=s, ls="--" if s == "first" else "-")
        ax.set_title(f"{prot}: {m.replace('_', ' ')}", loc="left"); ax.set_xticks(xs, [str(k) for k in K_GRID]); ax.set_ylim(0, 1)
        ax.set_xlabel("labeled beats of the new patient (k)"); ax.grid(axis="y", color="#e6e6e6"); ax.spines[["top", "right"]].set_visible(False)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("Which beats to label: chosen vs first k (same pool, same test beats)" + ("  [SYNTHETIC]" if IS_SYNTHETIC else ""), x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(OUT_DIR / "17_strategies.png", dpi=200, bbox_inches="tight"); fig.savefig(OUT_DIR / "17_strategies.pdf", bbox_inches="tight")
plt.show()
""")

md("## 9. Save the run record")
code(r"""
kmax = max(K_GRID)
best = {}
for prot in PROTOCOLS:
    sub = RES[(RES["protocol"] == prot) & (RES["k"] == kmax)].sort_values("macro_F1", ascending=False)
    first = sub[sub["strategy"] == "first"].iloc[0]; top = sub.iloc[0]
    best[prot] = {"k": kmax, "first": {m: float(first[m]) for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]},
                  "best_strategy": top["strategy"], "best": {m: float(top[m]) for m in ["macro_F1", "S_F1", "V_F1", "F_F1"]}}
summary = {"notebook": "17_active_learning", "mode": MODE, "config_id": CONFIG_ID, "synthetic_data": IS_SYNTHETIC,
           "protocols": PROTOCOLS, "k_grid": K_GRID, "strategies": STRATEGIES, "results_at_kmax": best,
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": __import__("xgboost").__version__},
           "limitations": ["One selection round from the k = 0 model (no iterative re-selection).", "One seed (42).",
                           "Adapted models reuse the k = 0 temperature and V threshold.",
                           "Pool = first half of the recording: assumes a cardiologist reviews early beats before the model runs alone.",
                           "F rests on records 208 and 213."]}
json.dump(summary, open(OUT_DIR / "17_run_summary.json", "w"), indent=2, default=str)
print(json.dumps(best, indent=2))
print("Saved to:", OUT_DIR.resolve())
print("\nEXPERIMENT_LOG line to paste:")
print(f"| {date.today().isoformat()} | 17 active learning ({MODE}, {', '.join(PROTOCOLS)}, k={K_GRID}) | " +
      "; ".join(f"{p} k={kmax}: first {v['first']['macro_F1']:.3f} (S {v['first']['S_F1']:.2f}, F {v['first']['F_F1']:.2f}) vs "
                f"{v['best_strategy']} {v['best']['macro_F1']:.3f} (S {v['best']['S_F1']:.2f}, F {v['best']['F_F1']:.2f})" for p, v in best.items()) + " | |")
""")

md(r"""
## How to read this

* **Label yield (section 6)** first: if `rare` / `hybrid` label many more S and F beats than `first`, and F-F1 on 208/213 rises, notebook 16's diagnosis is confirmed in a deployable setting.
* `random` is the control: a strategy is only useful if it beats both `first` **and** `random`.
* `uncertainty` can pick confusing N beats near class borders. `diversity` covers morphology modes but may miss rare beats. `hybrid` tries to get both.
* A gain counts when its paired CI vs `first` excludes 0 (section 7).
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = HERE.parents[0] / "notebooks" / "17_active_learning.ipynb"
nbf.write(nb, out)
print("Wrote", out)
