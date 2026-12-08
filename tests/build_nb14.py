"""Builds notebooks/14_threshold_gap.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 14 — Threshold gap: how much of the low LOSO F1 is miscalibration, and how much is lost separability?

**Question.** LOSO macro-F1 is 0.505 (notebook 06, `M3_XGB`). Is that because the decision **threshold** tuned on training patients is wrong for a new patient (miscalibration), or because the model **cannot rank** the rare beats of a new patient above its normal beats (lost separability)? A better threshold can fix the first, never the second.

**Design (no retraining).** Uses only the saved notebook 06 outputs: test probabilities of every held-out patient, inner out-of-fold (OOF) probabilities of the training patients, and each fold's temperature and V threshold.

For each rare class c ∈ {S, V, F}, one-vs-rest rule *flag c if P(c) ≥ τ*, scored by F1 pooled over the 43 held-out patients:

| Level | Threshold τ | Who could use it |
|---|---|---|
| 1. **Tuned** | max F1 on the training patients' OOF probabilities (exactly as notebook 06 does for V) | deployable |
| 2. **Oracle global** | one τ for all patients, best on the test patients | upper bound: same threshold for everyone |
| 3. **Oracle per-patient** | one τ per test patient, jointly best for pooled F1 (exact, Dinkelbach) | upper bound: perfect per-patient calibration |

* gap from 1 → 2 = **global miscalibration** (training and new patients need different thresholds). Tuned τ differs a little per fold, so this gain can be slightly negative
* gap from 2 → 3 = **patient-specific miscalibration** (each patient needs its own threshold)
* gap from 3 → 1.0 = **lost separability**. Checked with AUROC / AUPRC, pooled and per patient (threshold-free)

Extras: an **honest per-patient threshold** (τ fitted on the first half of each patient's recording, scored on the second half) and the **multiclass** view (macro-F1 of the 06 rule vs class-bias offsets tuned on OOF vs oracle).

**How to run.** `MODE = "quick"` (M3_XGB only, about 1 min), then `MODE = "full"` (all four 06 models, 2,000 bootstrap reps, about 3–5 min). It finds the notebook 06 run folder by itself. If not, set `RESULTS_06_DIR` in cell 1.
""")

md("## 1. Settings")
code(r"""
from pathlib import Path

# ===================== USER SETTINGS =====================
MODE = "quick"            # "quick" (M3_XGB only, 300 bootstrap reps) or "full" (all 06 models found, 2000 reps)
RESULTS_06_DIR = None     # None = search. Notebook 06 run folder with the .npz files, e.g. Path("artifacts/baseline_loso_v6_fixed/run_6d7cdf0a9f")
FEATURE_FILE = None       # Only needed if 06's predictions_primary.pkl is missing. None = search (as notebook 13)
PRIMARY_MODEL = "M3_XGB"  # model of the headline numbers and figure
# =========================================================

import json, time, warnings
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score

try:
    display
except NameError:
    display = print

assert MODE in {"quick", "full"}

CLASS_NAMES = ["N", "S", "V", "F"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}
V_IDX = CLASS_INDEX["V"]
RARE = ["S", "V", "F"]
ALL_MODELS = ["M1_RF", "M2_LogReg", "M3_XGB", "M4_XGB_morph"]

THRESHOLD_GRID = np.round(np.arange(0.02, 0.9801, 0.01), 2)                 # notebook 06 grid (tuned level)
ORACLE_GRID = np.round(np.r_[np.arange(0.01, 0.9901, 0.01), 1.01], 2)       # superset; 1.01 = "flag nothing"
assert np.isin(THRESHOLD_GRID, ORACLE_GRID).all()
BIAS_GRID = np.round(np.arange(-4.0, 4.001, 0.25), 2)                       # multiclass log-prior offsets
MIN_POS_PATIENT = 5        # per-patient AUROC/AP and threshold plots: patients with >= 5 beats of the class (and >= 5 others)
SPLIT_MIN_POS = 3          # honest per-patient tau: refit only if the first half holds >= 3 beats of the class
BOOTSTRAP_REPS = 2000 if MODE == "full" else 300
BOOTSTRAP_SEED = 20261208
N_EXPECTED = 100693

REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir() and (p / "results").is_dir()), Path.cwd())

def n_npz(folder, model):
    return len(list(Path(folder).glob(f"{model}_fold*_subject_*.npz")))

def find_results_06():
    if RESULTS_06_DIR is not None:
        return Path(RESULTS_06_DIR)
    cands = []
    for base in dict.fromkeys([Path.cwd(), REPO_ROOT, Path.cwd().parent, REPO_ROOT.parent]):
        cands += sorted(base.glob("**/baseline_loso_v6_fixed/run_*"))
        cands += sorted(base.glob("*/run_*"))
    ok = [c for c in dict.fromkeys(cands) if c.is_dir() and n_npz(c, PRIMARY_MODEL) == 43]
    ok.sort(key=lambda c: (c.name != "run_6d7cdf0a9f", str(c)))           # prefer the full 06 run
    return ok[0] if ok else None

RESULTS_06 = find_results_06()
if RESULTS_06 is None or n_npz(RESULTS_06, PRIMARY_MODEL) != 43:
    raise FileNotFoundError(
        f"Notebook 06 .npz files for {PRIMARY_MODEL} not found (looked under {REPO_ROOT.resolve()}). "
        "Set RESULTS_06_DIR in cell 1 to the 06 run folder, e.g. Path('artifacts/baseline_loso_v6_fixed/run_6d7cdf0a9f'). "
        "It must contain files like M3_XGB_fold00_subject_100.npz.")
found = [m for m in ALL_MODELS if n_npz(RESULTS_06, m) == 43]
MODELS = [PRIMARY_MODEL] if MODE == "quick" else [PRIMARY_MODEL] + [m for m in found if m != PRIMARY_MODEL]
OUT_DIR = REPO_ROOT / "results" / (f"{date.today().isoformat()}_threshold_gap_14" + ("" if MODE == "full" else "_quick"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Notebook 06 run folder:", RESULTS_06.resolve())
print("Models with 43 folds:", found, "| analysed:", MODELS, "| mode:", MODE)
print("Output folder:", OUT_DIR.resolve())
""")

md(r"""
## 2. Load labels and the notebook 06 outputs

Labels and beat times come from 06's `predictions_primary.pkl` (or, if it is missing, from the v6 feature table). Structural checks stop the notebook if anything does not line up.
""")
code(r"""
def load_metadata():
    pkl = RESULTS_06 / "predictions_primary.pkl"
    if pkl.exists():
        t = pd.read_pickle(pkl)
        t = t.drop_duplicates("row").sort_values("row")
        assert len(t) == N_EXPECTED and (t["row"].to_numpy() == np.arange(N_EXPECTED)).all(), "predictions_primary.pkl does not cover every beat once"
        return t.rename(columns={"y_true": "label"})[["record", "subject_id", "sample", "label"]].reset_index(drop=True), pkl
    # fallback: v6 feature source (same search as notebook 13)
    src = Path(FEATURE_FILE) if FEATURE_FILE is not None else None
    if src is None:
        for base in [Path.cwd(), REPO_ROOT, REPO_ROOT / "data"]:
            for cand in [base / "artifacts/v6", base / "v6/mitdb_features_v6.pkl", base / "mitdb_cache_v6/mitdb_features_v6.pkl"]:
                if cand.exists():
                    src = cand; break
            if src is not None:
                break
    if src is None:
        raise FileNotFoundError("No predictions_primary.pkl in the 06 folder and no feature table found. Set FEATURE_FILE in cell 1.")
    if src.is_dir():
        man = json.load(open(next(src / n for n in ("manifest_v6.json", "manifest.json") if (src / n).exists()), encoding="utf-8"))
        key = next(k for k in ("model_metadata_v6", "meta") if k in man["files"])
        p = Path(man["files"][key]["path"])
        p = next((c for c in [p, src / p.name, src.parent / p, Path.cwd() / p] if c.exists()), p)
        meta = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_pickle(p)
    else:
        meta = pd.read_pickle(src)["metadata"]
    return meta[["record", "subject_id", "sample", "label"]].reset_index(drop=True), src

metadata, META_SRC = load_metadata()
print("Labels from:", Path(META_SRC).resolve())
assert len(metadata) == N_EXPECTED
assert metadata["label"].value_counts().to_dict() == {"N": 90102, "V": 7008, "S": 2781, "F": 802}, metadata["label"].value_counts().to_dict()
Y_IDX = metadata["label"].map(CLASS_INDEX).to_numpy().astype(np.int8)
GROUPS = metadata["subject_id"].astype(str).to_numpy()
RECORD = metadata["record"].astype(str).to_numpy()
SAMPLE = metadata["sample"].to_numpy()
SUBJECTS = sorted(np.unique(GROUPS))
assert len(SUBJECTS) == 43
SUBJ_CODE = {s: i for i, s in enumerate(SUBJECTS)}
SUBJ_OF_ROW = np.array([SUBJ_CODE[g] for g in GROUPS])
N_SUBJ = len(SUBJECTS)

# time position inside each patient (0 = first beat, 1 = last), 201 before 202
TIME_FRAC = np.zeros(N_EXPECTED)
for s in SUBJECTS:
    r = np.flatnonzero(GROUPS == s)
    r = r[np.lexsort((SAMPLE[r], RECORD[r]))]
    TIME_FRAC[r] = np.arange(len(r)) / len(r)

def softmax_T(probs, T):
    z = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0)) / float(T)     # same as 06: to_logits + softmax_temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def load_model(model):
    test_rows, probs, pred06, tau06, folds, oof = [], [], [], [], [], []
    params = []
    for f in sorted(RESULTS_06.glob(f"{model}_fold*_subject_*.npz")):
        with np.load(f, allow_pickle=False) as d:
            p = json.loads(str(d["params_json"]))
            tr, orow = d["test_rows"].astype(np.int64), d["oof_rows"].astype(np.int64)
            assert set(GROUPS[tr]) == {str(p["test_subject"])}, f"{f.name}: test rows are not one subject"
            assert not set(GROUPS[orow]) & set(GROUPS[tr]), f"{f.name}: test subject inside OOF set (leak)"
            assert len(tr) + len(orow) == N_EXPECTED
            oof_cal = softmax_T(d["oof_probs_raw"], p["temperature"])
            test_rows.append(tr); probs.append(d["probs_ens"].astype(np.float64)); pred06.append(d["pred_ens"].astype(int))
            tau06.append(np.full(len(tr), p["v_threshold"])); folds.append(np.full(len(tr), int(p["fold"])))
            oof.append((orow, oof_cal)); params.append(p)
    R = {"rows": np.concatenate(test_rows), "probs": np.concatenate(probs), "pred06": np.concatenate(pred06),
         "tau06": np.concatenate(tau06), "fold": np.concatenate(folds), "oof": oof, "params": pd.DataFrame(params)}
    assert len(R["params"]) == 43 and R["params"]["test_subject"].astype(str).nunique() == 43
    assert len(np.unique(R["rows"])) == N_EXPECTED, "every beat must be a test beat exactly once"
    assert np.allclose(R["probs"].sum(1), 1, atol=1e-3)
    assert R["params"]["config_id"].nunique() == 1, "06 files from different configurations mixed in one folder"
    R["y"] = Y_IDX[R["rows"]].astype(int)
    R["subj"] = SUBJ_OF_ROW[R["rows"]]
    R["tfrac"] = TIME_FRAC[R["rows"]]
    return R

t0 = time.time()
DATA = {m: load_model(m) for m in MODELS}
IS_SYNTHETIC = any(bool(R["params"].get("synthetic", pd.Series([False])).fillna(False).any()) for R in DATA.values())
print(f"Loaded {len(DATA)} model(s) in {time.time() - t0:.1f}s. Config:", DATA[PRIMARY_MODEL]["params"]["config_id"].iloc[0])
if IS_SYNTHETIC:
    print("WARNING: SYNTHETIC test data. Numbers below mean nothing.")
print("Structural checks passed.")
""")

md(r"""
## 3. Core tools

* `select_threshold`: the notebook 06 V-threshold search (vectorised grid, ties → 0.50), now for any class.
* `patient_counts`: TP and FP of every patient at every threshold, so all levels and the bootstrap reuse one table.
* `oracle_per_patient`: the per-patient thresholds that maximise **pooled** F1. F1 is a ratio, so it is solved exactly with Dinkelbach's method (start from the oracle global τ; every step can only raise F1).
""")
code(r"""
def select_threshold(is_pos, p, grid=THRESHOLD_GRID):
    y = np.asarray(is_pos, dtype=np.int64)
    P = int(y.sum())
    if P == 0 or P == len(y):
        return 0.50
    o = np.argsort(-p, kind="stable")
    cum = np.r_[0, np.cumsum(y[o])]
    k = np.searchsorted(-p[o], -grid, side="right")            # beats with p >= tau
    tp = cum[k]
    f1 = 2 * tp / np.maximum(k + P, 1)                          # 2TP + FP + FN = (TP + FP) + P = k + P
    c = grid[np.isclose(f1, f1.max(), atol=1e-12)]
    return float(c[np.argmin(np.abs(c - 0.50))])

def patient_counts(score, is_pos, subj, grid=ORACLE_GRID, n_subj=N_SUBJ):
    TP = np.zeros((n_subj, len(grid)), np.int64); FP = np.zeros_like(TP); P = np.zeros(n_subj, np.int64)
    for s in range(n_subj):
        m = subj == s
        if not m.any():
            continue
        sc, y = score[m], is_pos[m].astype(np.int64)
        o = np.argsort(-sc, kind="stable")
        cum = np.r_[0, np.cumsum(y[o])]
        k = np.searchsorted(-sc[o], -grid, side="right")
        TP[s], FP[s], P[s] = cum[k], k - cum[k], y.sum()
    return TP, FP, P

def f1_from(tp, fp, P):
    return 2 * tp / max(tp + fp + P, 1)                          # 2TP + FP + FN = TP + FP + P

def oracle_global(TP, FP, P):
    tp, fp = TP.sum(0), FP.sum(0)
    f1 = 2 * tp / np.maximum(tp + fp + P.sum(), 1)
    g = int(np.argmax(f1))
    return float(f1[g]), g

def oracle_per_patient(TP, FP, P, start):
    ar = np.arange(len(P))
    idx = np.broadcast_to(np.asarray(start), len(P)).copy()            # one grid index, or one per patient
    lam = f1_from(TP[ar, idx].sum(), FP[ar, idx].sum(), P.sum())
    for _ in range(500):
        new = np.argmax(2 * TP - lam * (TP + FP), axis=1)
        tp, fp = TP[ar, new].sum(), FP[ar, new].sum()
        val = 2 * tp - lam * (tp + fp + P.sum())
        if val <= 1e-9:
            break
        lam_new = f1_from(tp, fp, P.sum())
        assert lam_new >= lam - 1e-12
        idx, lam = new, lam_new
    return float(lam), idx

def per_patient_best_tau(TP, FP, P, grid=ORACLE_GRID):
    # each patient's own max-F1 threshold (middle of ties). NaN if the patient has no beat of the class
    out = np.full(len(P), np.nan)
    for s in np.flatnonzero(P > 0):
        f = 2 * TP[s] / np.maximum(TP[s] + FP[s] + P[s], 1)
        best = np.flatnonzero(np.isclose(f, f.max(), atol=1e-12))
        out[s] = grid[best[len(best) // 2]]
    return out

def grid_index(tau):
    i = np.searchsorted(ORACLE_GRID, np.round(tau, 2))
    assert np.allclose(ORACLE_GRID[i], tau, atol=1e-9), "tuned tau not on the oracle grid"
    return i

# self-test on a tiny case: per-patient oracle >= global oracle >= any fixed tau
_rng = np.random.default_rng(0)
_s = _rng.random(400); _y = (_rng.random(400) < 0.1 + 0.4 * _s).astype(int); _g = np.repeat(np.arange(4), 100)
_TP, _FP, _P = patient_counts(_s + 0.2 * (_g == 1), _y, _g, n_subj=4)
_fg, _gi = oracle_global(_TP, _FP, _P); _fp, _ = oracle_per_patient(_TP, _FP, _P, _gi)
assert _fp >= _fg - 1e-12 and _fg >= max(f1_from(_TP[:, j].sum(), _FP[:, j].sum(), _P.sum()) for j in range(len(ORACLE_GRID))) - 1e-12
print("Core tools ready (self-test passed).")
""")

md(r"""
## 4. Tuned thresholds and the notebook 06 reproduction check

For every fold and class, τ is re-tuned on the fold's OOF probabilities (temperature from 06). For V this is exactly what 06 did, so it must reproduce 06's V threshold and predictions.

Tolerances (float32 storage can move a tie or a borderline beat): V τ identical in ≥ 90 % of folds and median |Δτ| ≤ 0.01; 06 predictions reproduced for ≥ 99.5 % of beats; macro-F1 within 0.005 of 06's `pooled_metrics.csv` when that file is present.
""")
code(r"""
def macro_f1_4(y, pred):
    cm = np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)
    tp = np.diag(cm); P = cm.sum(1); Q = cm.sum(0)
    f1 = np.where(P + Q > 0, 2 * tp / np.maximum(P + Q, 1), 0.0)
    return float(f1.mean()), f1

def rule06(probs, tau):
    others = [i for i in range(4) if i != V_IDX]
    pred = np.asarray(others)[np.argmax(probs[:, others], axis=1)]
    pred[probs[:, V_IDX] >= tau] = V_IDX
    return pred

def find_pooled_metrics_06(config_id):
    for p in [RESULTS_06 / "pooled_metrics.csv", REPO_ROOT / "results/2026-11-27_baseline_loso_v6/pooled_metrics.csv"]:
        if p.exists():
            if p.parent != RESULTS_06:                           # repo copy only matches the real full run
                if IS_SYNTHETIC or config_id != "6d7cdf0a9f":
                    continue
            return p
    return None

CHECKS = []
for m, R in DATA.items():
    # tuned tau per fold and class (rows of the fold's test patient)
    R["tau_tuned"] = {c: np.zeros(len(R["rows"])) for c in RARE}
    tau_by_fold = []
    for (orow, oof_cal), (_, p) in zip(R["oof"], R["params"].iterrows()):
        fold_mask = R["fold"] == int(p["fold"])
        row = {"fold": int(p["fold"]), "test_subject": str(p["test_subject"]), "tau06_V": p["v_threshold"]}
        for c in RARE:
            k = CLASS_INDEX[c]
            t = select_threshold(Y_IDX[orow] == k, oof_cal[:, k])
            R["tau_tuned"][c][fold_mask] = t
            row[f"tau_{c}"] = t
        tau_by_fold.append(row)
    R["tau_by_fold"] = pd.DataFrame(tau_by_fold)

    dv = (R["tau_by_fold"]["tau_V"] - R["tau_by_fold"]["tau06_V"]).abs()
    pred_re = rule06(R["probs"], R["tau06"])
    agree = float((pred_re == R["pred06"]).mean())
    mf_re, _ = macro_f1_4(R["y"], R["pred06"])
    pm = find_pooled_metrics_06(R["params"]["config_id"].iloc[0])
    mf_06 = np.nan
    if pm is not None:
        t = pd.read_csv(pm)
        t = t[(t["model"] == m) & t["variant"].str.startswith("strategy")]
        mf_06 = float(t["macro_f1"].iloc[0]) if len(t) else np.nan
    CHECKS.append({"model": m, "V_tau_identical_folds": int((dv < 1e-9).sum()), "V_tau_median_abs_diff": float(dv.median()),
                   "V_tau_max_abs_diff": float(dv.max()), "pred06_reproduced": agree,
                   "macroF1_from_06_preds": mf_re, "macroF1_06_csv": mf_06})
    assert (dv < 1e-9).mean() >= 0.90 and dv.median() <= 0.01, f"{m}: V threshold not reproduced ({(dv < 1e-9).sum()}/43 folds)"
    assert agree >= 0.995, f"{m}: only {agree:.4f} of 06 predictions reproduced"
    if np.isfinite(mf_06):
        assert abs(mf_re - mf_06) <= 0.005, f"{m}: macro-F1 {mf_re:.4f} vs 06 csv {mf_06:.4f}"

display(pd.DataFrame(CHECKS).round(4))
print("Notebook 06 reproduction checks passed.", "" if np.isfinite(CHECKS[0]["macroF1_06_csv"]) else "(06 pooled_metrics.csv not found: csv check skipped)")
""")

md(r"""
## 5. Gap decomposition per class (one-vs-rest)

F1 pooled over all held-out beats. Gains are in F1 points; **shares** are of the total gap `1 − F1_tuned`.
""")
code(r"""
def decompose(R, c, rows_mask=None):
    k = CLASS_INDEX[c]
    msk = np.ones(len(R["rows"]), bool) if rows_mask is None else rows_mask
    score, pos, subj = R["probs"][msk, k], (R["y"][msk] == k), R["subj"][msk]
    TP, FP, P = patient_counts(score, pos, subj)
    tuned_idx = np.zeros(N_SUBJ, int)
    for s in range(N_SUBJ):
        t = R["tau_tuned"][c][msk][subj == s]
        tuned_idx[s] = grid_index(t[0]) if len(t) else 0
    ar = np.arange(N_SUBJ)
    return {"TP": TP, "FP": FP, "P": P, "tuned_idx": tuned_idx, "ar": ar, "score": score, "pos": pos, "subj": subj}

def levels(D, idx_tuned=None):
    TP, FP, P, ar = D["TP"], D["FP"], D["P"], D["ar"]
    it = D["tuned_idx"] if idx_tuned is None else idx_tuned
    f_t = f1_from(TP[ar, it].sum(), FP[ar, it].sum(), P.sum())
    f_g, g = oracle_global(TP, FP, P)
    f_p, idx_p = oracle_per_patient(TP, FP, P, g if f_g >= f_t else it)   # start from the better of the two
    return f_t, f_g, g, f_p, idx_p

def separability(D):
    score, pos, subj = D["score"], D["pos"], D["subj"]
    out = {"prevalence": float(pos.mean()), "AUROC_pooled": roc_auc_score(pos, score), "AUPRC_pooled": average_precision_score(pos, score)}
    au, ap, prev = [], [], []
    for s in range(N_SUBJ):
        m = subj == s
        npos = int(pos[m].sum())
        if npos >= MIN_POS_PATIENT and (m.sum() - npos) >= MIN_POS_PATIENT:
            au.append(roc_auc_score(pos[m], score[m])); ap.append(average_precision_score(pos[m], score[m])); prev.append(pos[m].mean())
    out.update({"n_patients_eval": len(au), "AUROC_patient_median": float(np.median(au)) if au else np.nan,
                "AUPRC_patient_median": float(np.median(ap)) if ap else np.nan,
                "AUPRC_patient_mean_prevalence": float(np.mean(prev)) if prev else np.nan})
    return out

DECOMP, PER_PATIENT, DCACHE = [], [], {}
for m, R in DATA.items():
    for c in RARE:
        D = decompose(R, c); DCACHE[(m, c)] = D
        f_t, f_g, g, f_p, idx_p = levels(D)
        assert f_p >= max(f_t, f_g) - 1e-9, f"{m} {c}: per-patient oracle below another level (bug)"
        if f_g < f_t - 1e-4:
            print(f"Note {m} {c}: tuned F1 {f_t:.3f} > best single tau {f_g:.3f}. Possible because tuned tau differs per fold; global gain is negative.")
        gap = 1 - f_t
        sep = separability(D)
        DECOMP.append({"model": m, "class": c, "n_beats": int(D["P"].sum()), "n_patients_with_class": int((D["P"] > 0).sum()),
                       "F1_tuned": f_t, "F1_oracle_global": f_g, "F1_oracle_patient": f_p,
                       "tau_tuned_median": float(np.median(ORACLE_GRID[D["tuned_idx"]])), "tau_oracle_global": float(ORACLE_GRID[g]),
                       "gain_global_recal": f_g - f_t, "gain_patient_recal": f_p - f_g, "residual_separability": 1 - f_p,
                       "share_global_recal": (f_g - f_t) / gap if gap > 0 else np.nan,
                       "share_patient_recal": (f_p - f_g) / gap if gap > 0 else np.nan,
                       "share_separability": (1 - f_p) / gap if gap > 0 else np.nan, **sep})
        best_tau = per_patient_best_tau(D["TP"], D["FP"], D["P"])
        for s in range(N_SUBJ):
            Ps = int(D["P"][s]); it, ip = D["tuned_idx"][s], idx_p[s]
            m_s = D["subj"] == s
            ok = Ps >= MIN_POS_PATIENT and (m_s.sum() - Ps) >= MIN_POS_PATIENT
            PER_PATIENT.append({"model": m, "class": c, "subject": SUBJECTS[s], "n_class_beats": Ps, "n_beats": int(m_s.sum()),
                                "tau_tuned": ORACLE_GRID[it], "tau_own_best": best_tau[s], "tau_joint_oracle": ORACLE_GRID[ip],
                                "TP_tuned": int(D["TP"][s, it]), "FP_tuned": int(D["FP"][s, it]),
                                "F1_tuned": f1_from(D["TP"][s, it], D["FP"][s, it], Ps) if Ps else np.nan,
                                "F1_own_best": (2 * D["TP"][s] / np.maximum(D["TP"][s] + D["FP"][s] + Ps, 1)).max() if Ps else np.nan,
                                "AUROC": roc_auc_score(D["pos"][m_s], D["score"][m_s]) if ok else np.nan,
                                "AUPRC": average_precision_score(D["pos"][m_s], D["score"][m_s]) if ok else np.nan})

DECOMP = pd.DataFrame(DECOMP); PER_PATIENT = pd.DataFrame(PER_PATIENT)
DECOMP.to_csv(OUT_DIR / "14_gap_decomposition.csv", index=False)
PER_PATIENT.to_csv(OUT_DIR / "14_per_patient.csv", index=False)
show = ["model", "class", "F1_tuned", "F1_oracle_global", "F1_oracle_patient", "share_global_recal", "share_patient_recal",
        "share_separability", "tau_tuned_median", "tau_oracle_global", "AUROC_pooled", "AUROC_patient_median", "AUPRC_pooled", "AUPRC_patient_median"]
display(DECOMP[show].round(3))
""")

md(r"""
**Reading the AUROC columns.** *Pooled* AUROC ranks beats of all patients together, so a patient whose scores are shifted up or down lowers it even if the model ranks that patient's beats perfectly. *Per-patient* AUROC (median over patients with ≥ 5 beats of the class) is free of that shift: it is the cleanest separability measure. Pooled ≪ per-patient → the problem is calibration across patients. Both low → the features do not separate the class.

**Caution.** The per-patient oracle is optimistic for patients with few beats of the class (with 1–2 beats, a lucky threshold gives F1 = 1). Section 7 gives the honest version.
""")

md(r"""
## 6. Subject-bootstrap 95% CIs

Patients are resampled with replacement (`BOOTSTRAP_REPS` times). Every level, including the per-patient oracle, is recomputed in every replicate.
""")
code(r"""
rng = np.random.default_rng(BOOTSTRAP_SEED)
BOOT_IDX = rng.integers(0, N_SUBJ, size=(BOOTSTRAP_REPS, N_SUBJ))
CI_ROWS = []
t0 = time.time()
for (m, c), D in DCACHE.items():
    vals = []
    for b in BOOT_IDX:
        Db = {"TP": D["TP"][b], "FP": D["FP"][b], "P": D["P"][b], "ar": np.arange(N_SUBJ)}
        if Db["P"].sum() == 0:
            continue
        f_t, f_g, _, f_p, _ = levels(Db, idx_tuned=D["tuned_idx"][b])
        gap = 1 - f_t
        vals.append([f_t, f_g, f_p, f_g - f_t, f_p - f_g, (f_g - f_t) / gap, (f_p - f_g) / gap, (1 - f_p) / gap])
    vals = np.array(vals)
    names = ["F1_tuned", "F1_oracle_global", "F1_oracle_patient", "gain_global_recal", "gain_patient_recal",
             "share_global_recal", "share_patient_recal", "share_separability"]
    point = DECOMP[(DECOMP["model"] == m) & (DECOMP["class"] == c)].iloc[0]
    for j, n in enumerate(names):
        lo, hi = np.percentile(vals[:, j], [2.5, 97.5])
        CI_ROWS.append({"model": m, "class": c, "metric": n, "estimate": point[n], "ci_low": lo, "ci_high": hi, "n_reps": len(vals)})
CI = pd.DataFrame(CI_ROWS)
CI.to_csv(OUT_DIR / "14_bootstrap_ci.csv", index=False)
print(f"Bootstrap done in {time.time() - t0:.0f}s ({BOOTSTRAP_REPS} reps).")
fmt = CI[CI["model"] == PRIMARY_MODEL].assign(value=lambda d: d.apply(lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1))
display(fmt.pivot(index="metric", columns="class", values="value").reindex(names)[RARE])
""")

md(r"""
## 7. Honest per-patient threshold (split-half)

Each test patient's recording is cut in time: **first half** = labeled calibration data, **second half** = scored. τ is re-fitted on the first half when it holds ≥ `SPLIT_MIN_POS` beats of the class; otherwise the tuned τ is kept. All levels are scored on the **second halves only**, so they are comparable with each other (not with section 5).

This is a threshold-only form of the patient adaptation in notebook 13 (no retraining). It needs about half a recording (~15 min) of labels.
""")
code(r"""
SPLIT_ROWS = []
for m, R in DATA.items():
    first, second = R["tfrac"] < 0.5, R["tfrac"] >= 0.5
    for c in RARE:
        k = CLASS_INDEX[c]
        D1 = decompose(R, c, first)
        D2 = decompose(R, c, second)
        idx_split = D2["tuned_idx"].copy()
        n_refit = 0
        for s in range(N_SUBJ):
            if D1["P"][s] >= SPLIT_MIN_POS:
                f = 2 * D1["TP"][s] / np.maximum(D1["TP"][s] + D1["FP"][s] + D1["P"][s], 1)
                best = np.flatnonzero(np.isclose(f, f.max(), atol=1e-12))
                idx_split[s] = best[np.argmin(np.abs(best - D2["tuned_idx"][s]))]       # ties -> closest to tuned tau
                n_refit += 1
        f_t, f_g, _, f_p, _ = levels(D2)
        ar = np.arange(N_SUBJ)
        f_s = f1_from(D2["TP"][ar, idx_split].sum(), D2["FP"][ar, idx_split].sum(), D2["P"].sum())
        SPLIT_ROWS.append({"model": m, "class": c, "n_beats_second_half": int(D2["P"].sum()), "patients_refit": n_refit,
                           "F1_tuned": f_t, "F1_split_half_patient": f_s, "F1_oracle_global": f_g, "F1_oracle_patient": f_p,
                           "recovered_share_of_patient_oracle_gain": (f_s - f_t) / (f_p - f_t) if f_p - f_t > 1e-9 else np.nan})
SPLIT = pd.DataFrame(SPLIT_ROWS)
SPLIT.to_csv(OUT_DIR / "14_split_half.csv", index=False)
display(SPLIT.round(3))
""")

md(r"""
## 8. Multiclass view: macro-F1 (N, S, V, F)

Section 5 treats each class alone. A real classifier gives one label per beat. Three rules, all on the 06 calibrated probabilities:

* **06 rule**: V if P(V) ≥ τ_V, else argmax of N, S, F (the 0.505 baseline).
* **Bias, tuned**: label = argmax(log P + b), with one offset per class (b_N = 0), fitted per fold on the training patients' OOF probabilities to maximise macro-F1 (coordinate search). Deployable.
* **Bias, oracle global**: same rule, offsets fitted on the test patients. Upper bound for one shared rule.

(A per-patient multiclass oracle is not computed: section 5 covers per-patient calibration class by class.)
""")
code(r"""
def fit_bias(logp, y, sweeps=3):
    b = np.zeros(4)
    best, _ = macro_f1_4(y, np.argmax(logp, axis=1))
    for _ in range(sweeps):
        changed = False
        for c in (1, 2, 3):
            for v in BIAS_GRID:
                bb = b.copy(); bb[c] = v
                f, _ = macro_f1_4(y, np.argmax(logp + bb, axis=1))
                if f > best + 1e-12:
                    best, b, changed = f, bb, True
        if not changed:
            break
    return b, best

MC_ROWS, BIAS_BY_FOLD = [], []
for m, R in DATA.items():
    t0 = time.time()
    logp_test = np.log(np.clip(R["probs"], 1e-12, 1))
    pred_bias = np.zeros(len(R["rows"]), int)
    for (orow, oof_cal), (_, p) in zip(R["oof"], R["params"].iterrows()):
        b, f_oof = fit_bias(np.log(np.clip(oof_cal, 1e-12, 1)), Y_IDX[orow].astype(int))
        fm = R["fold"] == int(p["fold"])
        pred_bias[fm] = np.argmax(logp_test[fm] + b, axis=1)
        BIAS_BY_FOLD.append({"model": m, "fold": int(p["fold"]), "test_subject": str(p["test_subject"]),
                             **{f"b_{c}": b[CLASS_INDEX[c]] for c in RARE}, "oof_macro_F1": f_oof})
    b_or, _ = fit_bias(logp_test, R["y"])
    pred_or = np.argmax(logp_test + b_or, axis=1)
    for name, pred in [("06 rule (tuned V threshold)", R["pred06"]), ("bias, tuned on OOF", pred_bias), ("bias, oracle global", pred_or)]:
        mf, f1s = macro_f1_4(R["y"], pred)
        MC_ROWS.append({"model": m, "rule": name, "macro_F1": mf, **{f"{c}_F1": f1s[CLASS_INDEX[c]] for c in CLASS_NAMES},
                        **({f"b_{c}": b_or[CLASS_INDEX[c]] for c in RARE} if name.endswith("oracle global") else {})})
    print(f"{m}: bias search {time.time() - t0:.0f}s")
MC = pd.DataFrame(MC_ROWS)
MC.to_csv(OUT_DIR / "14_multiclass.csv", index=False)
pd.DataFrame(BIAS_BY_FOLD).to_csv(OUT_DIR / "14_bias_by_fold.csv", index=False)
display(MC.round(3))
""")

md(r"""
## 9. Figure

(a) Where the F1 gap goes, per class. (b) Each patient's own best threshold vs the tuned threshold: a wide spread means one threshold cannot fit all patients.
""")
code(r"""
COL = {"tuned": "#257de0", "global": "#f47230", "patient": "#00b894", "resid": "#e6e6e6", "text": "#191919", "muted": "#666666"}
d = DECOMP[DECOMP["model"] == PRIMARY_MODEL].set_index("class").reindex(RARE)
# bar widths (a negative global gain is drawn as 0 and taken off the per-patient segment, so bars still sum to 1)
d["bar_global"] = (d["F1_oracle_global"] - d["F1_tuned"]).clip(lower=0)
d["bar_patient"] = d["F1_oracle_patient"] - d[["F1_oracle_global", "F1_tuned"]].max(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})

ax = axes[0]
segs = [("F1_tuned", "Tuned threshold (deployable)", COL["tuned"], None),
        ("bar_global", "+ best single threshold (oracle)", COL["global"], None),
        ("bar_patient", "+ best threshold per patient (oracle)", COL["patient"], None),
        ("residual_separability", "Remaining gap: lost separability", COL["resid"], "///")]
ypos = np.arange(len(RARE))[::-1]
left = np.zeros(len(RARE))
for col, lab, colr, hatch in segs:
    w = d[col].to_numpy()
    ax.barh(ypos, w, left=left, height=0.55, color=colr, edgecolor="white", linewidth=2, hatch=hatch, label=lab)
    for yv, l, ww in zip(ypos, left, w):
        if ww >= 0.06:
            ax.text(l + ww / 2, yv, f"{ww:.2f}", ha="center", va="center", fontsize=9, color=COL["text"])
    left += w
ax.set_yticks(ypos, [f"{c}  (AUROC/pt {d.loc[c, 'AUROC_patient_median']:.2f})" for c in RARE])
ax.set_xlim(0, 1); ax.set_xlabel(f"F1, pooled over {N_SUBJ} held-out patients ({PRIMARY_MODEL})")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.5)
ax.set_title("(a) Decomposition of the F1 gap", loc="left", fontsize=11)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

ax = axes[1]
pp = PER_PATIENT[(PER_PATIENT["model"] == PRIMARY_MODEL) & (PER_PATIENT["n_class_beats"] >= MIN_POS_PATIENT)]
rng_j = np.random.default_rng(1)
for i, c in enumerate(RARE):
    q = pp[pp["class"] == c]
    x = i + rng_j.uniform(-0.18, 0.18, len(q))
    ax.scatter(x, q["tau_own_best"], s=28, color=COL["tuned"], alpha=0.75, edgecolor="white", linewidth=0.8, zorder=3,
               label="Patient's own best threshold" if i == 0 else None)
    ax.hlines(d.loc[c, "tau_tuned_median"], i - 0.3, i + 0.3, color=COL["text"], linewidth=2, zorder=4,
              label="Tuned threshold (median over folds)" if i == 0 else None)
    ax.hlines(d.loc[c, "tau_oracle_global"], i - 0.3, i + 0.3, color=COL["global"], linewidth=2, linestyle="--", zorder=4,
              label="Best single threshold (oracle)" if i == 0 else None)
    ax.text(i, 1.06, f"n={len(q)}", ha="center", fontsize=8, color=COL["muted"])
ax.set_xticks(range(len(RARE)), RARE); ax.set_ylim(0, 1.1); ax.set_ylabel("Threshold on calibrated P(class)")
ax.grid(axis="y", color="#eeeeee", linewidth=0.8); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=8.5)
ax.set_title(f"(b) Per-patient thresholds (patients with ≥ {MIN_POS_PATIENT} beats)", loc="left", fontsize=11)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
if IS_SYNTHETIC:
    fig.suptitle("SYNTHETIC TEST DATA: numbers mean nothing", color="#dc3c3d")
fig.tight_layout()
fig.savefig(OUT_DIR / "14_threshold_gap.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT_DIR / "14_threshold_gap.pdf", bbox_inches="tight")
plt.show()
""")

md("## 10. Summary and log line")
code(r"""
d = DECOMP[DECOMP["model"] == PRIMARY_MODEL].set_index("class")
sp = SPLIT[SPLIT["model"] == PRIMARY_MODEL].set_index("class")
mc = MC[MC["model"] == PRIMARY_MODEL].set_index("rule")["macro_F1"]
lines = []
for c in RARE:
    r = d.loc[c]
    lines.append(f"{c}: F1 tuned {r.F1_tuned:.3f} -> best single tau {r.F1_oracle_global:.3f} -> per-patient tau {r.F1_oracle_patient:.3f}. "
                 f"Gap share: global miscalibration {r.share_global_recal:.0%}, patient miscalibration {r.share_patient_recal:.0%}, "
                 f"separability {r.share_separability:.0%}. AUROC pooled {r.AUROC_pooled:.3f} vs per-patient median {r.AUROC_patient_median:.3f}. "
                 f"Honest split-half per-patient tau: {sp.loc[c, 'F1_tuned']:.3f} -> {sp.loc[c, 'F1_split_half_patient']:.3f} (2nd halves).")
lines.append("Macro-F1: " + ", ".join(f"{k} {v:.3f}" for k, v in mc.items()))
print("\n".join(lines))

summary = {"notebook": "14_threshold_gap", "mode": MODE, "synthetic": IS_SYNTHETIC, "primary_model": PRIMARY_MODEL, "models": MODELS,
           "results_06_dir": str(RESULTS_06.resolve()), "config_id_06": str(DATA[PRIMARY_MODEL]["params"]["config_id"].iloc[0]),
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "settings": {"threshold_grid_06": [0.02, 0.98, 0.01], "oracle_grid": [0.01, 0.99, 0.01, "+1.01"], "bias_grid": [-4, 4, 0.25],
                        "min_pos_patient": MIN_POS_PATIENT, "split_min_pos": SPLIT_MIN_POS, "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED},
           "checks": CHECKS, "summary_lines": lines,
           "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}}
json.dump(summary, open(OUT_DIR / "14_run_summary.json", "w"), indent=2, default=str)
print("\nSaved to:", OUT_DIR.resolve())
print("\nEXPERIMENT_LOG line to paste:")
print(f"| {date.today().isoformat()} | 14 threshold gap ({MODE}, {PRIMARY_MODEL}) | " +
      "; ".join(f"{c}-F1 {d.loc[c, 'F1_tuned']:.3f}/{d.loc[c, 'F1_oracle_global']:.3f}/{d.loc[c, 'F1_oracle_patient']:.3f} (tuned/global/patient oracle)" for c in RARE) +
      f"; macro-F1 06 {mc.iloc[0]:.3f}, bias-tuned {mc.iloc[1]:.3f}, oracle {mc.iloc[2]:.3f} | |")
""")

md(r"""
## How to read this

* **Big share for global miscalibration** → the training-patient threshold is simply in the wrong place for new patients. Cheap fix: pick τ differently (e.g. on held-out *patients*, not pooled beats), or adapt the class prior without labels (EM prior correction, Saerens et al. 2002).
* **Big share for patient miscalibration** → every patient needs its own threshold. Fix: patient adaptation (notebook 13) or label-free per-patient score normalisation. Section 7 tells you how much a few labels buy.
* **Big share for separability, and per-patient AUROC/AUPRC low** → no threshold helps; the features or model must change (that is the F story in notebooks 09–10).
* Per-patient AUROC high but pooled AUROC low → scores are shifted per patient: miscalibration, not lost information.
* The oracles use test labels. They are **bounds** for the paper's argument, never results to report as performance.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "14_threshold_gap.ipynb"
nbf.write(nb, out)
print("Wrote", out)
