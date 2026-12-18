"""Builds notebooks/27_incart_external_strict.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 27 — External check on INCART: strict models trained on DS1, tested on a new database

**Question.** On MIT-BIH DS2, one record (232) holds 75% of S beats, so pooled S-F1 mostly measures that record. A reviewer will ask: *is this just about record 232?* We test every strict model on a second database, **without retraining**, and ask (1) what pooled S-F1 they reach there, and (2) whether a few INCART patients also hold most S beats and decide the score.

**Models (all trained on MIT-BIH DS1 only, exactly as in notebooks 23 and 24, strict protocol).**

| Model | Source | Strict choices (made on DS1, read from the verified nb24 / nb23 runs) |
|---|---|---|
| Ours, CNN + causal RR | nb23 `cnn_rr_causal` | 3 seeds × 4 DS1 folds, argmax |
| Mondéjar-Guerra 2019, SVM ensemble | nb24 strict | AAMI labels, causal RR, members chosen on DS1 (RR + own morphology) |
| Saenz-Cogollo 2020, random forest | nb24 strict | k = 3 features chosen on DS1, 40 trees |
| Zhang 2021, adversarial CNN | nb24 strict | patient validation, causal RR, 3 seeds |

de Chazal 2004 is left out (not reproduced in nb24). Nothing is tuned on INCART. Each model is also scored on DS2 again as a check that the retrained models are the nb23 / nb24 models.

**INCART.** 75 half-hour records, **32 patients**, 12 leads at 257 Hz (PhysioNet `incartdb`). We convert each record once to the MIT-BIH format so every method's own feature code runs unchanged: lead **II** → `MLII`, lead V1 → second lead, resampled 257 → 360 Hz (`resample_poly`), annotation times scaled to 360 Hz. As in notebook 18 (`ALIGN_R`), each record is shifted by its median R offset (label-free, one number per record), because INCART beat marks are not on the R peak. INCART's `n` (escape) and `B` (bundle branch block) beats are AAMI N.

**Scoring.** Gross statistics over all INCART N/S/V/F beats (AAMI), pooled over patients. 95% CI by resampling the 32 patients. **Leave-one-patient-out**: pooled S-F1 with each patient removed in turn (records of one patient come from one Holter, so the patient is the unit); the record-level version is saved too. No new significance tests.

**How to run.** Colab, then *Run all*. Uses a GPU if there is one (CNN and Zhang only). `MODE = "full"`: about 2–3 h on Colab CPU, much less with a GPU. Every model is saved on Drive (`cache_nb27/`), so a re-run, or a run after a disconnect, loads the saved models instead of training again. The first run also downloads INCART (~800 MB).
""")

md("## 0. Setup (Colab or local)")
code(r"""
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/hmdsahed/mit-bih-ecg-class-imbalance.git"
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ.setdefault("ECG_DATA_DIR", "/content/drive/MyDrive/mitbih_data")   # data, models and cache survive restarts
    repo = Path("/content/mit-bih-ecg-class-imbalance")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    os.chdir(repo / "notebooks")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb"], check=True)

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))
print("Repo:", REPO_ROOT, "| Colab:", IN_COLAB)
""")

md("## 1. Settings")
code(r"""
# ===================== USER SETTINGS =====================
MODE = os.environ.get("NB27_MODE", "full")     # "full" or "smoke" (tiny training, code check only)
ALIGN_R = True                                 # shift each INCART record by its median R offset (as notebook 18)
# =========================================================

import json, time, hashlib, re, warnings
from datetime import date
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F_
import wfdb
import joblib
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from src import config as cfg
from src.data import bandpass, robust_normalise
from src.metrics import summary
from src.utils import get_device, set_seed
from src.repro import mondejar as MG, saenz as SZ, zhang as ZH
from src.repro.common import AAMI_STANDARD

try:
    display
except NameError:
    display = print
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=r".*is deprecated; use .*")
assert MODE in {"full", "smoke"}

METHODS = os.environ.get("NB27_METHODS", "ours,mondejar,saenz,zhang").split(",")
CLASSES = cfg.CLASSES
DS1 = [str(r) for r in cfg.DS1]; DS2 = [str(r) for r in cfg.DS2]
RAW_DIR = cfg.RAW_DIR
INCART_DIR = cfg.DATA_DIR / "raw" / "incartdb"          # original files (I01.hea ... I75.atr)
INC360_DIR = cfg.DATA_DIR / "raw" / "incart360"         # converted: MLII + V1 at 360 Hz
INC_FS, FS = 257, 360
INC_RECORDS = [f"I{i:02d}" for i in range(1, 76)]
SEEDS = [42, 123, 2026] if MODE == "full" else [42]
SMOKE_FRACTION = 0.05
BOOTSTRAP_REPS = 2000 if MODE == "full" else 300
N_JOBS = os.cpu_count() or 1

NB24_DIR = REPO_ROOT / "results" / "2026-12-15_reproduce_strict_24"   # verified strict run (choices + DS2 numbers)
NB23_DIR = REPO_ROOT / "results" / "2026-12-15_dl_ds1_ds2_23"
CACHE_DIR = cfg.DATA_DIR / "cache_nb27"                               # saved models + INCART features
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE24, CACHE23 = cfg.DATA_DIR / "cache_nb24", cfg.DATA_DIR / "cache_nb23"   # MIT-BIH features from nb23/nb24, reused if there
RESULTS_BASE = cfg.DATA_DIR / "results" if IN_COLAB else cfg.RESULTS_DIR
RUN_DIR = RESULTS_BASE / f"{date.today().isoformat()}_incart_strict_27{'' if MODE == 'full' else '_' + MODE}"
RUN_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = get_device()
torch.set_num_threads(N_JOBS)
print(f"mode {MODE} | methods {METHODS} | seeds {SEEDS} | cpus {N_JOBS} | device {DEVICE} | torch {torch.__version__}")
print("data:", cfg.DATA_DIR, "| models:", CACHE_DIR, "| results:", RUN_DIR)

# ---- strict choices, read from the verified notebook 24 run (made on DS1 only; not changed here) ----
MG_SUB = pd.read_csv(NB24_DIR / "24_mondejar_ensembles_DS1.csv").sort_values("DS1_OOF_macroF1", ascending=False)
MG_MEMBERS = MG_SUB.iloc[0]["members"].split("+")
SZ_KTAB = pd.read_csv(NB24_DIR / "24_saenz_k_DS1.csv")
SZ_K = int(SZ_KTAB.loc[SZ_KTAB["DS1_OOF_macroF1"].idxmax(), "k"])
NB24 = json.load(open(NB24_DIR / "24_run_summary.json"))
assert MG_MEMBERS == ["RR", "myMorph"] and SZ_K == 3, (MG_MEMBERS, SZ_K)
SVM_C, SAENZ_TREES, ZHANG_MAX_EPOCHS = NB24["svm_C"], 40, NB24["zhang_max_epochs"]
if MODE == "smoke":
    ZHANG_MAX_EPOCHS = 2
print("Mondéjar members:", MG_MEMBERS, "| Saenz k:", SZ_K, "| SVM C:", SVM_C, "| Zhang max epochs:", ZHANG_MAX_EPOCHS)

# DS2 S-F1 of the strict models in the verified runs (the retrained models below must match)
A24 = pd.read_csv(NB24_DIR / "24_all_steps.csv")
A23 = pd.read_csv(NB23_DIR / "23_ablation.csv")
EXPECTED_DS2 = {"Mondejar": A24.query("method == 'Mondejar' and step == 'strict'")["S_F1"].item(),
                "Saenz": A24.query("method == 'Saenz' and step == 'strict'")["S_F1"].item(),
                "Zhang": A24.query("method == 'Zhang' and step == 'strict'")["S_F1"].item(),
                "Ours": A23.query("run == 'cnn_rr_causal' and rule == 'argmax'")["S_F1"].item()}
print("expected DS2 S-F1:", {k: round(v, 3) for k, v in EXPECTED_DS2.items()})

def smoke_subset(idx, seed=0):
    if MODE != "smoke":
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, max(200, int(SMOKE_FRACTION * len(idx))), replace=False))

def cached_df(path, build):
    if path.exists():
        return pd.read_parquet(path)
    df = build()
    df.to_parquet(path)
    return df
""")

md("""
## 2. Data

### 2a. MIT-BIH (as notebooks 23 and 24) and the DS2 check set
""")
code(r"""
def ensure_mitdb(dest=RAW_DIR):
    dest.mkdir(parents=True, exist_ok=True)
    need = [f"{r}.{e}" for r in cfg.RECORDS for e in ("hea", "dat", "atr")]
    missing = [n for n in need if not (dest / n).exists()]
    if not missing:
        return
    print(f"Downloading {len(missing)} MIT-BIH files to {dest} ...")
    try:
        wfdb.dl_database("mitdb", dl_dir=str(dest), records=sorted({n.split('.')[0] for n in missing}))
    except Exception as e:                      # PhysioNet down or blocked: official AWS open-data mirror
        print("PhysioNet failed:", type(e).__name__, "-> using physionet-open S3 mirror")
        import urllib.request
        for n in missing:
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/{n}", dest / n)
    assert not [n for n in need if not (dest / n).exists()], "download incomplete"

ensure_mitdb()

def reference_beats(records, raw_dir):
    # every N/S/V/F beat (AAMI) whose [R-90, R+90) window fits in the record (notebook 05 / 24 rule)
    rows = []
    for r in records:
        n = wfdb.rdheader(str(raw_dir / str(r))).sig_len
        ann = wfdb.rdann(str(raw_dir / str(r)), "atr")
        for s, sym in zip(ann.sample, ann.symbol):
            if sym in AAMI_STANDARD and s - cfg.WIN_BEFORE >= 0 and s + cfg.WIN_AFTER <= n:
                rows.append((str(r), int(s), sym, AAMI_STANDARD[sym]))
    return pd.DataFrame(rows, columns=["record", "sample", "symbol", "label"])

REF_MIT = reference_beats(cfg.RECORDS, RAW_DIR)
REF_MIT["set"] = np.where(REF_MIT["record"].isin(DS1), "DS1", "DS2")
cnt = REF_MIT.groupby(["set", "label"]).size().unstack(0).reindex(CLASSES)
assert cnt.loc["S", "DS2"] == 1837 and cnt.loc["S", "DS1"] == 944, cnt
REF_DS2 = REF_MIT[REF_MIT["set"] == "DS2"].reset_index(drop=True)
REF_DS2["unit"] = REF_DS2["record"]

# nb24's DS1 folds (Zhang's validation patients = fold 0); must equal the verified run
r1 = REF_MIT[REF_MIT["set"] == "DS1"]
FOLD_OF = {}
for k, (_, va) in enumerate(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=NB24["fold_seed"]).split(r1, r1["label"], groups=r1["record"])):
    FOLD_OF.update({rec: k for rec in r1["record"].iloc[va].unique()})
assert {str(k): sorted(r for r, f in FOLD_OF.items() if f == k) for k in range(4)} == NB24["ds1_folds"]
print("PASS: DS1/DS2 counts and nb24's DS1 folds reproduced.")
""")

md("""
### 2b. INCART: download, patient map, conversion to the MIT-BIH format

Lead II → `MLII`, V1 → `V1`, 257 → 360 Hz. Annotation times × 360/257, then the record's R shift (`ALIGN_R`, computed exactly as in notebook 18 on the 0.5–40 Hz filtered lead II). `n` and `B` → `N`. The shifts are compared with notebook 18's table.
""")
code(r"""
def ensure_incart(dest=INCART_DIR):
    dest.mkdir(parents=True, exist_ok=True)
    need = [f"{r}.{e}" for r in INC_RECORDS for e in ("hea", "dat", "atr")]
    missing = [n for n in need if not (dest / n).exists()]
    if not missing:
        return
    print(f"Downloading {len(missing)} INCART files (~800 MB, once) to {dest} ...")
    try:
        wfdb.dl_database("incartdb", dl_dir=str(dest), records=sorted({n.split('.')[0] for n in missing}))
    except Exception as e:
        print("PhysioNet failed:", type(e).__name__, "-> using physionet-open S3 mirror")
        import urllib.request
        for n in missing:
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/incartdb/1.0.0/{n}", dest / n)
    assert not [n for n in need if not (dest / n).exists()], "download incomplete"

ensure_incart()

# PhysioNet incartdb files-patients-diagnoses.txt (same as notebook 18; checked against every header)
INCART_PATIENTS = {
    1: "I01 I02", 2: "I03 I04 I05", 3: "I06 I07", 4: "I08", 5: "I09 I10 I11", 6: "I12 I13 I14", 7: "I15",
    8: "I16 I17", 9: "I18 I19", 10: "I20 I21 I22", 11: "I23 I24", 12: "I25 I26", 13: "I27 I28",
    14: "I29 I30 I31 I32", 15: "I33 I34", 16: "I35 I36 I37", 17: "I38 I39", 18: "I40 I41", 19: "I42 I43",
    20: "I44 I45 I46", 21: "I47 I48", 22: "I49 I50", 23: "I51 I52 I53", 24: "I54 I55 I56", 25: "I57 I58",
    26: "I59 I60 I61", 27: "I62 I63 I64", 28: "I65 I66 I67", 29: "I68 I69", 30: "I70 I71", 31: "I72 I73", 32: "I74 I75",
}
PATIENT_OF = {r: f"P{p:02d}" for p, rs in INCART_PATIENTS.items() for r in rs.split()}
assert sorted(PATIENT_OF) == INC_RECORDS
TO_N = {"n": "N", "B": "N"}            # AAMI EC57: escape and bundle-branch beats are N

def r_shift(x360, c):
    # notebook 18: median offset of the largest |amplitude| in [R-14, R+15) of the filtered, normalised lead, rounded
    norm = robust_normalise(bandpass(x360))
    c = c[(c >= 90) & (c + 90 <= len(norm))]
    W = norm[c[:, None] + np.arange(-14, 15)[None, :]]
    return int(np.rint(np.median(np.argmax(np.abs(W), axis=1) - 14)))

def convert_record(r):
    rec = wfdb.rdrecord(str(INCART_DIR / r)); ann = wfdb.rdann(str(INCART_DIR / r), "atr")
    assert rec.fs == INC_FS
    names = [n.strip() for n in rec.sig_name]
    hdr = [int(m.group(1)) for m in (re.match(r"\s*patient\s+(\d+)", c) for c in rec.comments) if m]
    assert hdr and f"P{hdr[0]:02d}" == PATIENT_OF[r], (r, hdr)
    x = np.column_stack([resample_poly(rec.p_signal[:, names.index(l)], FS, INC_FS) for l in ("II", "V1")])
    sym = np.array([TO_N.get(s, s) for s in ann.symbol])
    samp = np.rint(np.asarray(ann.sample) * FS / INC_FS).astype(int)
    beat = np.isin(sym, list(AAMI_STANDARD))
    shift = r_shift(x[:, 0], samp[beat]) if ALIGN_R else 0
    samp = samp + shift
    ok = (samp >= 0) & (samp < len(x))
    wfdb.wrsamp(r, fs=FS, units=["mV", "mV"], sig_name=["MLII", "V1"], p_signal=np.clip(x, -32, 32),
                fmt=["16", "16"], adc_gain=[1000, 1000], baseline=[0, 0], comments=rec.comments, write_dir=str(INC360_DIR))
    wfdb.wrann(r, "atr", samp[ok], symbol=list(sym[ok]), write_dir=str(INC360_DIR))
    return {"record": r, "patient": PATIENT_OF[r], "R_shift": shift, "annotations_dropped": int((~ok).sum())}

INC360_DIR.mkdir(parents=True, exist_ok=True)
conv_file = INC360_DIR / f"conversion{'_aligned' if ALIGN_R else ''}.csv"
if conv_file.exists() and all((INC360_DIR / f"{r}.atr").exists() for r in INC_RECORDS):
    CONV = pd.read_csv(conv_file)
else:
    CONV = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(convert_record)(r) for r in INC_RECORDS))
    CONV.to_csv(conv_file, index=False)
print("R shifts (360 Hz samples):", CONV["R_shift"].value_counts().sort_index().to_dict())

nb18 = REPO_ROOT / "results" / "2026-12-09_incart_18" / "18_incart_records.csv"
if ALIGN_R and nb18.exists():
    t18 = pd.read_csv(nb18).set_index("record")["R_shift_applied"]
    diff = (CONV.set_index("record")["R_shift"] - t18.reindex(CONV["record"]).to_numpy()).abs()
    print(f"R shift equal to notebook 18 in {int((diff == 0).sum())}/75 records (max |difference| {diff.max():.0f} sample)")
    assert (diff <= 1).all()

REF_INC = reference_beats(INC_RECORDS, INC360_DIR)
REF_INC["unit"] = REF_INC["record"].map(PATIENT_OF)
INC_COUNTS = REF_INC["label"].value_counts().reindex(CLASSES)
print("INCART beats:", len(REF_INC), INC_COUNTS.to_dict(), "| notebook 18: N 153,674, S 1,959, V 20,007, F 219")
for c, ref in {"N": 153674, "S": 1959, "V": 20007, "F": 219}.items():
    assert abs(INC_COUNTS[c] - ref) <= max(5, round(0.01 * ref)), (c, INC_COUNTS[c])
PAT = REF_INC.pivot_table(index="unit", columns="label", values="sample", aggfunc="count", fill_value=0).reindex(columns=CLASSES, fill_value=0)
PAT["S_share"] = PAT["S"] / PAT["S"].sum()
PAT = PAT.sort_values("S", ascending=False)
PAT["records"] = [" ".join(rs) for rs in (pd.Series(PATIENT_OF).groupby(pd.Series(PATIENT_OF)).groups[p] for p in PAT.index)]
TOP_P = PAT.index[0]
print(f"S beats per patient (top 6). {TOP_P} holds {PAT['S_share'].iloc[0]:.0%} of INCART S beats; "
      f"{(PAT['S'] > 0).sum()} of 32 patients have any.")
display(PAT.head(6))
PAT.to_csv(RUN_DIR / "27_incart_patients.csv")
""")

md("""
## 3. Scoring helpers

`score()` matches a model's predictions to the reference beats by (record, annotation sample). A predicted class outside N/S/V/F (Saenz's forest can say Q) counts as an error. CIs resample patients (INCART) or records (DS2).
""")
code(r"""
RESULTS, PRED_ROWS, SEED_ROWS = [], [], []   # SEED_ROWS: S-F1 of each seed's model alone (CNNs), to show the seed spread

def _cm_by_unit(y, p, unit):
    ci = {c: i for i, c in enumerate(CLASSES)}
    yi = np.array([ci[c] for c in y]); pi = np.array([ci.get(c, 4) for c in p])
    units = np.unique(unit)
    CM = np.zeros((len(units), 4, 5), int)
    for k, u in enumerate(units):
        m = unit == u
        np.add.at(CM[k], (yi[m], pi[m]), 1)
    return units, CM

def _f1(cm):
    tp = np.diag(cm[:, :4]).astype(float); sup = cm.sum(1); prd = cm[:, :4].sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(tp > 0, 2 * tp / (sup + prd), 0.0)
    return np.where(sup > 0, f, np.nan)

def boot_ci(CM, n_boot=BOOTSTRAP_REPS, seed=20261218):
    rng = np.random.default_rng(seed)
    b = np.array([_f1(CM[rng.integers(0, len(CM), len(CM))].sum(0)) for _ in range(n_boot)])
    return {"S_F1": np.nanpercentile(b[:, 1], [2.5, 97.5]), "macro_F1": np.nanpercentile(np.nanmean(b, 1), [2.5, 97.5])}

def score(method, db, pred_df):
    ref = REF_INC if db == "INCART" else REF_DS2
    m = ref.merge(pred_df[["record", "sample", "pred"]], on=["record", "sample"], how="left")
    cov = m["pred"].notna().mean()
    m = m[m["pred"].notna()]
    y, p, u = m["label"].to_numpy(), m["pred"].astype(str).to_numpy(), m["unit"].to_numpy()
    s = summary(y, p)
    units, CM = _cm_by_unit(y, p, u)
    ci = boot_ci(CM)
    top = TOP_P if db == "INCART" else "232"
    keep = u != top
    row = {"method": method, "db": db, "beats": len(m), "coverage": cov,
           **{f"{c}_{k}": s[f"{kk}_{c}"] * (100 if k != "F1" else 1) for c in CLASSES
              for k, kk in [("Se", "recall"), ("+P", "precision"), ("F1", "f1")]},
           "macro_F1": s["macro_f1"], "accuracy": s["accuracy"],
           "S_F1_ci": f"[{ci['S_F1'][0]:.2f}, {ci['S_F1'][1]:.2f}]", "macro_F1_ci": f"[{ci['macro_F1'][0]:.2f}, {ci['macro_F1'][1]:.2f}]",
           "without_top": top, "S_F1_without_top": summary(y[keep], p[keep])["f1_S"]}
    RESULTS.append(row)
    if db == "INCART":
        PRED_ROWS.append(pd.DataFrame({"method": method, "record": m["record"].to_numpy(), "patient": u,
                                       "sample": m["sample"].to_numpy(), "label": y, "pred": p}))
    print(f"{method:9s} {db:6s} S Se/+P {row['S_Se']:5.1f}/{row['S_+P']:5.1f}  S-F1 {row['S_F1']:.3f} {row['S_F1_ci']} "
          f"(without {top}: {row['S_F1_without_top']:.3f})  V-F1 {row['V_F1']:.3f}  macro-F1 {row['macro_F1']:.3f}  coverage {cov:.4f}")
    if db == "DS2":
        exp = EXPECTED_DS2[method]
        print(f"          DS2 check: {row['S_F1']:.3f} vs verified run {exp:.3f} (difference {row['S_F1'] - exp:+.3f})")
    return row

def seed_row(method, seed, y_ds2, p_ds2, y_inc, p_inc):
    SEED_ROWS.append({"method": method, "seed": seed, "DS2_S_F1": summary(y_ds2, p_ds2)["f1_S"], "INCART_S_F1": summary(y_inc, p_inc)["f1_S"]})

def pred_frame(records, samples, pred):
    return pd.DataFrame({"record": np.asarray(records).astype(str), "sample": np.asarray(samples, int), "pred": pred})
""")

md("""
## 4. Ours: CNN + causal RR (notebook 23 `cnn_rr_causal`)

Code copied from notebook 23 (must stay identical): 250-sample beat (100 before R, 150 after, MLII, 0.5–40 Hz, per-record (x − median)/IQR) + 5 log RR ratios with the trailing 5-min mean. One model per seed × DS1 fold (early stopping on the held-out DS1 patients); prediction = mean of the 12 models' probabilities, argmax. Each model is saved (`cache_nb27/ours_*.pt`) and loaded on re-runs.
""")
code(r"""
if "ours" in METHODS:
    from src.data import load_record
    WIN_BEFORE, WIN_AFTER, LOCAL_BEATS, CAUSAL_WINDOW_S = 100, 150, 10, 300
    MAX_EPOCHS, PATIENCE, BATCH, LR, WEIGHT_DECAY, CLASS_WEIGHT_POWER = (30 if MODE == "full" else 2), 6, 256, 1e-3, 1e-4, 0.5
    N_FOLDS_23, FOLD_SEED_23 = 4, 20261215

    def build_record23(record, raw_dir):
        # notebook 23 build_record, with the folder as an argument
        sig, samples, symbols = load_record(record, raw_dir)
        anchor = np.isin(symbols, list(cfg.RR_ANCHOR_SYMBOLS))
        s, sym = samples[anchor], symbols[anchor]
        assert np.all(np.diff(s) > 0)
        rr = np.diff(s) / FS
        pre, post = np.r_[np.nan, rr], np.r_[rr, np.nan]
        local = pd.Series(pre).rolling(LOCAL_BEATS, min_periods=1).mean().to_numpy()
        ser = pd.Series(pre, index=pd.to_timedelta(s / FS, unit="s"))
        avg_causal = ser.rolling(f"{CAUSAL_WINDOW_S}s", min_periods=1).mean().to_numpy()
        avg_global = np.full(len(pre), np.nanmean(pre))
        keep = np.isin(sym, list(cfg.AAMI)) & (s - WIN_BEFORE >= 0) & (s + WIN_AFTER <= len(sig))
        idx = s[keep]
        win = np.stack([sig[i - WIN_BEFORE: i + WIN_AFTER] for i in idx]).astype(np.float32)
        return dict(record=np.full(keep.sum(), str(record)), sample=idx, label=np.array([cfg.AAMI[x] for x in sym[keep]]),
                    pre=pre[keep], post=post[keep], local=local[keep], avg_causal=avg_causal[keep],
                    avg_global=avg_global[keep], X=win)

    def beats23(records, raw_dir, files):
        for f in files:
            if f.exists():
                print("loaded", f)
                return dict(np.load(f, allow_pickle=False))
        parts = [build_record23(r, raw_dir) for r in records]
        D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez_compressed(files[-1], **D)
        return D

    def rr_feats23(D):
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.column_stack([D["pre"] / D["avg_causal"], D["post"] / D["avg_causal"], D["local"] / D["avg_causal"],
                                 D["pre"] / D["local"], D["post"] / D["pre"]])
        f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
        return np.log(np.clip(f, 0.1, 10.0)).astype(np.float32)

    DM = beats23(cfg.RECORDS, RAW_DIR, [CACHE23 / f"beats_w{WIN_BEFORE}_{WIN_AFTER}.npz", CACHE_DIR / f"mit_beats_w{WIN_BEFORE}_{WIN_AFTER}.npz"])
    DI = beats23(INC_RECORDS, INC360_DIR, [CACHE_DIR / f"incart_beats_w{WIN_BEFORE}_{WIN_AFTER}{'_aligned' if ALIGN_R else ''}.npz"])
    REC_M, Y_M = DM["record"].astype(str), np.array([CLASSES.index(c) for c in DM["label"].astype(str)])
    XW_M, XW_I = torch.from_numpy(DM["X"]), torch.from_numpy(DI["X"])
    RR_M, RR_I = rr_feats23(DM), rr_feats23(DI)
    TRAIN_IDX = np.flatnonzero(np.isin(REC_M, DS1)); TEST_IDX = np.flatnonzero(np.isin(REC_M, DS2))
    FOLDS = [(TRAIN_IDX[a], TRAIN_IDX[b]) for a, b in
             StratifiedGroupKFold(n_splits=N_FOLDS_23, shuffle=True, random_state=FOLD_SEED_23).split(TRAIN_IDX, Y_M[TRAIN_IDX], groups=REC_M[TRAIN_IDX])]
    print(f"MIT-BIH {len(Y_M):,} beats | INCART {len(DI['label']):,} beats | DS1 folds (validation records):",
          [" ".join(sorted(set(REC_M[va]))) for _, va in FOLDS])

    # ---- model (notebook 23, unchanged) ----
    class ResBlock(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False); self.b1 = nn.BatchNorm1d(cout)
            self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False); self.b2 = nn.BatchNorm1d(cout)
            self.skip = (nn.Identity() if stride == 1 and cin == cout else
                         nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout)))
        def forward(self, x):
            return F_.relu(self.b2(self.c2(F_.relu(self.b1(self.c1(x))))) + self.skip(x))

    class BeatNet(nn.Module):
        def __init__(self, w=32, p_drop=0.3, n_rr=5):
            super().__init__()
            self.cnn = nn.Sequential(nn.Conv1d(1, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU(),
                                     ResBlock(w, w, 1), ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w, 1),
                                     ResBlock(2 * w, 4 * w, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.rr = nn.Sequential(nn.Linear(n_rr, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
            self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(4 * w + 32, 64), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(64, 4))
        def forward(self, x, rr, lam=0.0):
            return self.head(torch.cat([self.cnn(x.unsqueeze(1)), self.rr(rr)], 1)), None

    def augment(x, g):
        n = x.shape[0]
        x = x * torch.empty(n, 1, device=x.device).uniform_(0.9, 1.1, generator=g)
        x = x + torch.empty(n, 1, device=x.device).uniform_(-0.1, 0.1, generator=g)
        x = x + 0.03 * torch.randn(x.shape, device=x.device, generator=g)
        shift = int(torch.randint(-5, 6, (1,), generator=g, device=x.device))
        return torch.roll(x, shift, dims=1)

    @torch.no_grad()
    def predict23(model, XW, rr_t, idx, bs=2048):
        model.eval()
        out = []
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            logits, _ = model(XW[j].to(DEVICE), rr_t[j].to(DEVICE))
            out.append(torch.softmax(logits.float(), 1).cpu().numpy())
        return np.concatenate(out)

    def train23(seed, fold):
        tr, va = FOLDS[fold]
        if MODE == "smoke":
            tr = np.random.default_rng(seed).choice(tr, int(0.15 * len(tr)), replace=False)
        set_seed(seed * 100 + fold)
        g = torch.Generator(device="cpu").manual_seed(seed * 100 + fold)
        mu, sd = RR_M[tr].mean(0), RR_M[tr].std(0) + 1e-6                 # training folds only
        rr_t = torch.from_numpy(((RR_M - mu) / sd).astype(np.float32))
        counts = np.bincount(Y_M[tr], minlength=4).astype(float)
        cw_t = torch.tensor((counts.sum() / (4 * np.maximum(counts, 1))) ** CLASS_WEIGHT_POWER, dtype=torch.float32, device=DEVICE)
        model = BeatNet().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        y_t = torch.from_numpy(Y_M)
        best, best_state, best_ep, wait = -1, None, -1, 0
        spe = int(np.ceil(len(tr) / BATCH))
        for ep in range(MAX_EPOCHS):
            model.train()
            perm = tr[torch.randperm(len(tr), generator=g).numpy()]
            for b in range(spe):
                j = perm[b * BATCH:(b + 1) * BATCH]
                logits, _ = model(augment(XW_M[j], g).to(DEVICE), rr_t[j].to(DEVICE))
                loss = F_.cross_entropy(logits, y_t[j].to(DEVICE), weight=cw_t)
                opt.zero_grad(); loss.backward(); opt.step()
            P = predict23(model, XW_M, rr_t, va)
            f1 = summary(np.array(CLASSES)[Y_M[va]], np.array(CLASSES)[P.argmax(1)])["macro_f1"]
            if f1 > best + 1e-4:
                best, best_ep, wait = f1, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        return {"state": best_state, "mu": mu, "sd": sd, "best_ep": best_ep, "best_val_f1": best}

    def ours_model(seed, fold):
        f = CACHE_DIR / f"ours_cnn_rr_causal_s{seed}_f{fold}_{MODE}.pt"
        if f.exists():
            return torch.load(f, weights_only=False)
        t = time.time()
        r = train23(seed, fold)
        torch.save(r, f)
        print(f"  seed {seed} fold {fold}: best epoch {r['best_ep']}, val macro-F1 {r['best_val_f1']:.3f} ({(time.time() - t) / 60:.1f} min) -> {f.name}")
        return r

    P_DS2, P_INC = [], []
    for seed in SEEDS:
        for fold in range(N_FOLDS_23):
            r = ours_model(seed, fold)
            model = BeatNet().to(DEVICE); model.load_state_dict(r["state"])
            P_DS2.append(predict23(model, XW_M, torch.from_numpy((RR_M - r["mu"]) / r["sd"]).float(), TEST_IDX))
            P_INC.append(predict23(model, XW_I, torch.from_numpy((RR_I - r["mu"]) / r["sd"]).float(), np.arange(len(XW_I))))
    lab = lambda P: np.array(CLASSES)[np.mean(P, 0).argmax(1)]
    for k, seed in enumerate(SEEDS):
        sl = slice(k * N_FOLDS_23, (k + 1) * N_FOLDS_23)
        seed_row("Ours", seed, DM["label"][TEST_IDX].astype(str), lab(P_DS2[sl]), DI["label"].astype(str), lab(P_INC[sl]))
    score("Ours", "DS2", pred_frame(REC_M[TEST_IDX], DM["sample"][TEST_IDX], lab(P_DS2)))
    score("Ours", "INCART", pred_frame(DI["record"], DI["sample"], lab(P_INC)))
""")

md("""
## 5. Mondéjar-Guerra 2019, strict (notebook 24)

One RBF SVM per member (RR with causal normalisation, own morphology), C = 0.001, γ = 1/n_features, class weight n/n_c, AAMI labels, trained on all DS1; one-vs-one sigmoid votes, product rule. The two fitted SVMs are saved (`cache_nb27/mondejar_*.joblib`). SVM prediction on 176k INCART beats takes a while; it runs in parallel chunks.
""")
code(r"""
if "mondejar" in METHODS:
    D_MGM = cached_df(CACHE24 / "mondejar_features.parquet" if (CACHE24 / "mondejar_features.parquet").exists() else CACHE_DIR / "mondejar_features_mit.parquet",
                      lambda: pd.concat(Parallel(n_jobs=N_JOBS)(delayed(MG.build_record)(r, RAW_DIR) for r in cfg.RECORDS), ignore_index=True))
    D_MGI = cached_df(CACHE_DIR / f"mondejar_features_incart{'_aligned' if ALIGN_R else ''}.parquet",
                      lambda: pd.concat(Parallel(n_jobs=N_JOBS)(delayed(MG.build_record)(r, INC360_DIR) for r in INC_RECORDS), ignore_index=True))
    rec_m = D_MGM["record"].to_numpy()
    y_m = np.array([CLASSES.index(AAMI_STANDARD[s]) for s in D_MGM["symbol"]])
    tr_m = smoke_subset(np.flatnonzero(np.isin(rec_m, DS1))); te_m = np.flatnonzero(np.isin(rec_m, DS2))

    def mg_model(desc):
        f = CACHE_DIR / f"mondejar_{desc}_C{SVM_C}_{MODE}.joblib"
        if f.exists():
            return joblib.load(f)
        X = MG.descriptor_matrix(D_MGM, desc, "causal")
        sc = StandardScaler().fit(X[tr_m])
        cw = {c: len(tr_m) / max(1, (y_m[tr_m] == c).sum()) for c in range(4)}
        t = time.time()
        m = SVC(C=SVM_C, kernel="rbf", gamma="auto", class_weight=cw, decision_function_shape="ovo").fit(sc.transform(X[tr_m]), y_m[tr_m])
        joblib.dump((sc, m), f)
        print(f"  {desc}: fitted in {(time.time() - t) / 60:.1f} min, {m.n_support_.sum()} support vectors -> {f.name}")
        return sc, m

    def mg_votes(sc, m, X):
        chunks = np.array_split(np.arange(len(X)), max(1, 4 * N_JOBS))
        D = Parallel(n_jobs=N_JOBS)(delayed(m.decision_function)(sc.transform(X[c])) for c in chunks)
        return MG.ovo_votes(np.concatenate(D), m.classes_)

    MGM = dict(zip(MG_MEMBERS, Parallel(n_jobs=len(MG_MEMBERS))(delayed(mg_model)(d) for d in MG_MEMBERS)))
    for db, D, idx in [("DS2", D_MGM, te_m), ("INCART", D_MGI, np.arange(len(D_MGI)))]:
        votes = [mg_votes(*MGM[d], MG.descriptor_matrix(D, d, "causal")[idx]) for d in MG_MEMBERS]
        p = np.array(CLASSES)[MG.product_rule(votes).argmax(1)]
        score("Mondejar", db, pred_frame(D["record"].to_numpy()[idx], D["sample"].to_numpy()[idx], p))
""")

md("""
## 6. Saenz-Cogollo 2020, strict (notebook 24)

Their features (causal 32-beat buffers, which run over the records of one data set in order), mutual-information ranking on DS1 N/S/V beats, random forest (40 trees, random_state 42) on the top k = 3, 5 classes (Q kept; a Q prediction counts as an error). INCART is one data set, records I01–I75 in order. The forest is saved (`cache_nb27/saenz_*.joblib`).
""")
code(r"""
if "saenz" in METHODS:
    f24 = CACHE24 / "saenz_features.parquet"
    D_SZM = cached_df(f24 if f24.exists() else CACHE_DIR / "saenz_features_mit.parquet",
                      lambda: pd.concat([SZ.extract_own(DS1, RAW_DIR), SZ.extract_own(DS2, RAW_DIR)], ignore_index=True))
    D_SZI = cached_df(CACHE_DIR / f"saenz_features_incart{'_aligned' if ALIGN_R else ''}.parquet",
                      lambda: SZ.extract_own(INC_RECORDS, INC360_DIR))
    FEATS_SZ = [c for c in D_SZM.columns if c not in ("record", "sample", "symbol", "their_label")]
    rec_s, y_s = D_SZM["record"].to_numpy(), D_SZM["their_label"].to_numpy()
    tr_s = smoke_subset(np.flatnonzero(np.isin(rec_s, DS1))); te_s = np.flatnonzero(np.isin(rec_s, DS2))
    nsv = tr_s[np.isin(y_s[tr_s], ["N", "S", "V"])]
    mi = mutual_info_classif(D_SZM[FEATS_SZ].to_numpy()[nsv], pd.Series(y_s[nsv]).map({"N": 0, "S": 1, "V": 2}).to_numpy(), random_state=42)
    RANK_SZ = list(np.array(FEATS_SZ)[np.argsort(mi)[-1:0:-1]])          # as notebook 24 (their ordering)
    TOP_SZ = RANK_SZ[:SZ_K]
    print("Saenz top", SZ_K, "features (DS1):", TOP_SZ)
    f = CACHE_DIR / f"saenz_rf_k{SZ_K}_{MODE}.joblib"
    if f.exists():
        rf_cols, rf = joblib.load(f)
        assert rf_cols == TOP_SZ
    else:
        rf = RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=42, n_jobs=N_JOBS).fit(D_SZM[TOP_SZ].to_numpy()[tr_s], y_s[tr_s])
        joblib.dump((TOP_SZ, rf), f)
    score("Saenz", "DS2", pred_frame(rec_s[te_s], D_SZM["sample"].to_numpy()[te_s], rf.predict(D_SZM[TOP_SZ].to_numpy()[te_s])))
    score("Saenz", "INCART", pred_frame(D_SZI["record"], D_SZI["sample"], rf.predict(D_SZI[TOP_SZ].to_numpy())))
""")

md("""
## 7. Zhang 2021, strict (notebook 24)

Adversarial CNN + 2 RR channels with causal normalisation; validation = the DS1 records of nb24's fold 0 (held-out patients); 3 seeds, ensemble = mean of the softmax outputs. Each seed's model is saved (`cache_nb27/zhang_*.pt`).
""")
code(r"""
if "zhang" in METHODS:
    zf, zx = CACHE24 / "zhang_features.parquet", CACHE24 / "zhang_segments.npy"
    if not (zf.exists() and zx.exists()):
        zf, zx = CACHE_DIR / "zhang_features_mit.parquet", CACHE_DIR / "zhang_segments_mit.npy"
    def zhang_data(records, raw_dir, zf, zx):
        if zf.exists() and zx.exists():
            return pd.read_parquet(zf), np.load(zx)
        parts = Parallel(n_jobs=N_JOBS)(delayed(ZH.build_record)(r, raw_dir) for r in records)
        D, S = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
        D.to_parquet(zf); np.save(zx, S)
        return D, S
    D_ZM, SEG_ZM = zhang_data(cfg.RECORDS, RAW_DIR, zf, zx)
    tag = "_aligned" if ALIGN_R else ""
    D_ZI, SEG_ZI = zhang_data(INC_RECORDS, INC360_DIR, CACHE_DIR / f"zhang_features_incart{tag}.parquet", CACHE_DIR / f"zhang_segments_incart{tag}.npy")
    rec_z = D_ZM["record"].to_numpy()
    y_z = np.array([CLASSES.index(AAMI_STANDARD[s]) for s in D_ZM["symbol"]])
    tr_all = smoke_subset(np.flatnonzero(np.isin(rec_z, DS1))); te_z = np.flatnonzero(np.isin(rec_z, DS2))
    subj = np.zeros(len(y_z), np.int64)
    subj[np.isin(rec_z, DS1)] = [DS1.index(r) for r in rec_z[np.isin(rec_z, DS1)]]
    VAL_RECORDS = sorted(r for r, f in FOLD_OF.items() if f == 0)
    X_ZM = ZH.make_input(SEG_ZM, ZH.rr_inputs(D_ZM, "causal"))
    X_ZI = ZH.make_input(SEG_ZI, ZH.rr_inputs(D_ZI, "causal"))
    isva = np.isin(rec_z[tr_all], VAL_RECORDS)
    tr_z, va_z = tr_all[~isva], tr_all[isva]

    def zhang_model(seed):
        f = CACHE_DIR / f"zhang_strict_s{seed}_e{ZHANG_MAX_EPOCHS}_{MODE}.pt"
        model = ZH.ZhangNet(int(subj[tr_z].max()) + 1).to(DEVICE)
        if f.exists():
            model.load_state_dict(torch.load(f, map_location=DEVICE))
            return model
        t = time.time()
        model, hist = ZH.train(X_ZM, y_z, subj, tr_z, va_z, seed, DEVICE, max_epochs=ZHANG_MAX_EPOCHS)
        torch.save(model.state_dict(), f)
        print(f"  seed {seed}: {len(hist)} epochs, best val loss {hist.min():.4f} ({(time.time() - t) / 60:.1f} min) -> {f.name}")
        return model

    ZMODELS = {s: zhang_model(s) for s in SEEDS}
    ZP = {}
    for db, D, X, idx in [("DS2", D_ZM, X_ZM, te_z), ("INCART", D_ZI, X_ZI, np.arange(len(D_ZI)))]:
        ZP[db] = {s: ZH.softmax(ZH.predict_logits(m, X, idx, DEVICE)) for s, m in ZMODELS.items()}
        P = np.mean(list(ZP[db].values()), 0)
        score("Zhang", db, pred_frame(D["record"].to_numpy()[idx], D["sample"].to_numpy()[idx], np.array(CLASSES)[P.argmax(1)]))
    ylab = lambda D, idx: np.array([AAMI_STANDARD[s] for s in D["symbol"].to_numpy()[idx]])
    for s in SEEDS:
        seed_row("Zhang", s, ylab(D_ZM, te_z), np.array(CLASSES)[ZP["DS2"][s].argmax(1)],
                 ylab(D_ZI, np.arange(len(D_ZI))), np.array(CLASSES)[ZP["INCART"][s].argmax(1)])
""")

md("""
## 8. Results table: DS2 (check) and INCART (external)

`DS2 S-F1` must be close to the verified run. The SVMs, the forest and Zhang 2021 reproduce it exactly. Our CNN does not reproduce notebook 23 bit for bit on another machine (different early-stopping epochs; seeds vary a lot, see `27_seeds.csv`), so its DS2 value from **this** run is reported next to its INCART value. The INCART columns are the new result.
""")
code(r"""
ALL = pd.DataFrame(RESULTS)
ALL.to_csv(RUN_DIR / "27_all_scores.csv", index=False)
NAME = {"Ours": "Ours, CNN + causal RR", "Mondejar": "Mondéjar-Guerra 2019 (strict)",
        "Saenz": "Saenz-Cogollo 2020 (strict)", "Zhang": "Zhang 2021 (strict)"}
rows = []
for m in [k for k in NAME if k in set(ALL["method"])]:
    d2 = ALL.query("method == @m and db == 'DS2'").iloc[0]; inc = ALL.query("method == @m and db == 'INCART'").iloc[0]
    rows.append({"method": NAME[m], "DS2 S-F1 (verified run)": EXPECTED_DS2[m], "DS2 S-F1 (this run)": d2["S_F1"],
                 "DS2 S-F1 without 232": d2["S_F1_without_top"],
                 "INCART S Se/+P": f"{inc['S_Se']:.1f}/{inc['S_+P']:.1f}", "INCART S-F1": inc["S_F1"], "INCART S-F1 95% CI": inc["S_F1_ci"],
                 f"INCART S-F1 without {TOP_P}": inc["S_F1_without_top"], "INCART V-F1": inc["V_F1"], "INCART F-F1": inc["F_F1"],
                 "INCART macro-F1": inc["macro_F1"], "INCART macro-F1 95% CI": inc["macro_F1_ci"], "INCART accuracy": inc["accuracy"]})
TABLE = pd.DataFrame(rows)
TABLE.to_csv(RUN_DIR / "27_incart_table.csv", index=False)
display(TABLE.round(3))
dev = (TABLE["DS2 S-F1 (this run)"] - TABLE["DS2 S-F1 (verified run)"]).abs()
print("DS2 check, |this run - verified run| S-F1:", dict(zip(TABLE["method"], dev.round(3))))
if MODE == "full" and (dev > 0.05).any():
    print("WARNING: a retrained model differs from the verified run by > 0.05 S-F1 on DS2. Report it.")
if SEED_ROWS:
    SEED_TAB = pd.DataFrame(SEED_ROWS)
    SEED_TAB.to_csv(RUN_DIR / "27_seeds.csv", index=False)
    print("Each seed alone (CNNs; the table above uses the seed ensemble):")
    display(SEED_TAB.round(3))
""")

md("""
## 9. Does a single patient decide INCART S-F1? (leave one patient out)

For each model, pooled S-F1 on INCART with each of the 32 patients removed in turn. If removing one patient moves S-F1 far more than removing any other, INCART has the same problem as DS2 (record 232). The record-level version (75 records) is saved as well.
""")
code(r"""
PRED_INC = pd.concat(PRED_ROWS, ignore_index=True)
PRED_INC.to_parquet(RUN_DIR / "27_predictions_INCART.parquet", index=False)

def leave_one_out(unit_col):
    out = []
    for m, d in PRED_INC.groupby("method", sort=False):
        g = d.assign(n=d["label"] == "S", tp=(d["label"] == "S") & (d["pred"] == "S"), ps=d["pred"] == "S").groupby(unit_col)[["n", "tp", "ps"]].sum()
        tot = g.sum()
        full = 2 * tot["tp"] / (tot["n"] + tot["ps"])
        for u, r in g.iterrows():
            rest = tot - r
            out.append({"method": m, "dropped": u, "S_beats_dropped": int(r["n"]), "S_share_dropped": r["n"] / tot["n"],
                        "S_F1_full": full, "S_F1": 2 * rest["tp"] / (rest["n"] + rest["ps"]) if rest["n"] + rest["ps"] else np.nan})
    o = pd.DataFrame(out)
    o["delta"] = o["S_F1"] - o["S_F1_full"]
    return o

LOPO, LORO = leave_one_out("patient"), leave_one_out("record")
LOPO.to_csv(RUN_DIR / "27_leave_one_patient_out_S_F1.csv", index=False)
LORO.to_csv(RUN_DIR / "27_leave_one_record_out_S_F1.csv", index=False)
summ = []
for m, d in LOPO.groupby("method", sort=False):
    big = d.loc[d["delta"].abs().idxmax()]
    oth = d[d["dropped"] != big["dropped"]]["delta"].abs()
    summ.append({"method": NAME[m], "S-F1 full": d["S_F1_full"].iloc[0], "largest change when removing": big["dropped"],
                 "its S share": big["S_share_dropped"], "S-F1 without it": big["S_F1"], "change": big["delta"],
                 "largest change from any other patient": oth.max(), "median |change|, other patients": oth.median()})
LOPO_SUM = pd.DataFrame(summ)
LOPO_SUM.to_csv(RUN_DIR / "27_leave_one_patient_out_summary.csv", index=False)
display(LOPO_SUM.round(3))
""")

md("### Figure: INCART S-F1 with each patient left out (same layout as the manuscript's DS2 leave-one-record-out figure)")
code(r"""
order = [m for m in NAME if m in set(LOPO["method"])]
fig, ax = plt.subplots(figsize=(6.8, 0.6 * len(order) + 1.4))
rng = np.random.default_rng(0)
for i, m in enumerate(order):
    y = len(order) - 1 - i
    d = LOPO[LOPO["method"] == m]
    full = d["S_F1_full"].iloc[0]
    oth = d[d["dropped"] != TOP_P]["S_F1"].to_numpy()
    ax.scatter(oth, y + rng.uniform(-.12, .12, len(oth)), s=12, c="#8c8c8c", zorder=2, label="any other patient removed" if i == 0 else None)
    ax.plot([full] * 2, [y - .3, y + .3], c="k", lw=2, zorder=3, label="all 32 patients" if i == 0 else None)
    v = d[d["dropped"] == TOP_P]["S_F1"].item()
    ax.scatter([v], [y], s=60, c="#d55e00", marker="D", zorder=4, edgecolor="k", lw=.5,
               label=f"{TOP_P} removed ({PAT.loc[TOP_P, 'S_share']:.0%} of S beats)" if i == 0 else None)
    ax.annotate("", xy=(v, y), xytext=(full, y), arrowprops=dict(arrowstyle="->", color="#d55e00", lw=1, alpha=.6))
ax.set_yticks(range(len(order))); ax.set_yticklabels([NAME[m] for m in order[::-1]])
ax.set_xlim(0, 1); ax.set_xlabel("Pooled S-F1 on INCART (trained on MIT-BIH DS1, no retraining)"); ax.grid(axis="x", alpha=.3)
ax.legend(loc="lower right", fontsize=8, frameon=True)
fig.tight_layout()
fig.savefig(RUN_DIR / "27_incart_leave_one_patient_out.png", dpi=300); fig.savefig(RUN_DIR / "27_incart_leave_one_patient_out.pdf")
plt.show()
""")

md("## 10. Save run summary")
code(r"""
summary_json = {
    "notebook": "27_incart_external_strict", "mode": MODE, "date": date.today().isoformat(), "device": str(DEVICE),
    "torch": torch.__version__, "methods": METHODS, "seeds": SEEDS, "align_r": ALIGN_R,
    "strict_choices": {"mondejar_members": MG_MEMBERS, "saenz_k": SZ_K, "saenz_features": TOP_SZ if "saenz" in METHODS else None,
                       "zhang_validation_records": VAL_RECORDS if "zhang" in METHODS else None},
    "incart_counts": INC_COUNTS.astype(int).to_dict(), "top_patient": TOP_P, "top_patient_S_share": float(PAT.loc[TOP_P, "S_share"]),
    "r_shifts": CONV.set_index("record")["R_shift"].to_dict(),
    "table": TABLE.to_dict("records"), "leave_one_patient_out": LOPO_SUM.to_dict("records"),
}
json.dump(summary_json, open(RUN_DIR / "27_run_summary.json", "w"), indent=2, default=float)
print("saved to", RUN_DIR)
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "27_incart_external_strict.ipynb"
nbf.write(nb, out)
print("wrote", out)
