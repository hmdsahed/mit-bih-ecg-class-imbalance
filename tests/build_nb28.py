"""Builds notebooks/28_incart_irregularity_check.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 28 — Does the rhythm-irregularity fix hold on INCART? (plan written before any INCART result)

**Why.** In notebook 26, `irr / tauS` (CNN + causal RR + 3 rhythm-irregularity features, S threshold chosen on DS1) cut DS2 false S alarms from 1,802 to 482 and gave the best S-F1 without record 232 (0.415). But it was not the model the DS1 rule picked, and we saw DS2 before naming it. So DS2 cannot confirm it. INCART can: nothing was tuned there.

**Plan (fixed before running; this notebook was committed before any INCART score of `irr` existed).**

| | |
|---|---|
| Model tested | `irr / tauS` from notebook 26: its saved weights (3 seeds × 4 DS1 folds), its τ from DS1 (`26_run_summary.json`). **No retraining, nothing tuned on INCART.** |
| Primary comparison | `irr / tauS` vs our base CNN (notebook 27 INCART predictions, `cnn_rr_causal`, argmax) |
| Primary outcome | Δ pooled INCART S-F1, 95% CI by resampling the 32 patients |
| Supported if | Δ > 0 **and** its 95% CI excludes 0. Otherwise "not confirmed" |
| Secondary | false S alarms; S-F1 without patient P15 (57% of INCART S beats); Wilcoxon on per-patient S-F1 (patient = unit), Holm within the family |
| Also compared | Mondéjar 2019, Saenz-Cogollo 2020, Zhang 2021 (strict, notebook 27); `irr / argmax` shown, not tested |

The same INCART conversion as notebook 27 is used (lead II → MLII, 257 → 360 Hz, per-record R shift). Every model is scored on **exactly the beats notebook 27 scored for our CNN**.

**How to run.** Colab, *Run all*, same Drive as notebook 26 (it needs `cache_nb26/nb26_irr_*.pt` and the notebook 26 results folder). The first run downloads and converts INCART (~800 MB, ~10 min); if notebook 27 ran on this Drive, its converted files are reused. Prediction only: a few minutes.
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
    os.environ.setdefault("ECG_DATA_DIR", "/content/drive/MyDrive/mitbih_data")   # same Drive folder as notebook 26
    repo = Path("/content/mit-bih-ecg-class-imbalance")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    os.chdir(repo / "notebooks")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb"], check=True)

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))
print("Repo:", REPO_ROOT, "| Colab:", IN_COLAB)
""")

md("## 1. Settings and the fixed plan")
code(r"""
# ===================== USER SETTINGS =====================
MODE = os.environ.get("NB28_MODE", "full")      # must match the notebook 26 run whose models are loaded ("full")
NB26_SUMMARY = None                             # e.g. Path(".../results/2026-12-18_reduce_s_false_alarms_26/26_run_summary.json"); None = newest
NB27_PRED = None                                # None = results/2026-12-18_incart_strict_27/27_predictions_INCART.parquet (in the repo)
ALIGN_R = True                                  # as notebook 27
# =========================================================

import json, re, hashlib, warnings
from datetime import date
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F_
import wfdb
from joblib import Parallel, delayed
from scipy.signal import resample_poly

from src import config as cfg
from src.data import load_record, bandpass, robust_normalise
from src.metrics import summary
from src.utils import get_device
from src import rr_context
from src import paired_tests as pt
from src.repro.common import AAMI_STANDARD

try:
    display
except NameError:
    display = print
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=r".*is deprecated; use .*")
assert MODE in {"full", "quick", "smoke"}

PLAN = {
    "tested": "nb26 irr / tauS (saved weights, tau from DS1)",
    "primary": "delta pooled INCART S-F1, irr/tauS minus base CNN (nb27), 95% CI over 32 patients",
    "supported_if": "delta > 0 and 95% CI excludes 0",
    "secondary": ["false S alarms", "S-F1 without P15", "Wilcoxon per-patient S-F1 (Holm)"],
    "others": ["Mondejar strict", "Saenz strict", "Zhang strict"],
    "nothing_tuned_on_INCART": True,
}

CLASSES = cfg.CLASSES; S = CLASSES.index("S")
DS2 = [str(r) for r in cfg.DS2]
FS, INC_FS = cfg.FS, 257
RAW_DIR = cfg.RAW_DIR
INCART_DIR = cfg.DATA_DIR / "raw" / "incartdb"          # shared with notebook 27
INC360_DIR = cfg.DATA_DIR / "raw" / "incart360"
INC_RECORDS = [f"I{i:02d}" for i in range(1, 76)]
N_JOBS = os.cpu_count() or 1
CACHE23, CACHE26 = cfg.DATA_DIR / "cache_nb23", cfg.DATA_DIR / "cache_nb26"
CACHE28 = cfg.DATA_DIR / "cache_nb28"; CACHE28.mkdir(parents=True, exist_ok=True)
RESULTS_BASE = cfg.DATA_DIR / "results" if IN_COLAB else cfg.RESULTS_DIR
RUN_DIR = RESULTS_BASE / f"{date.today().isoformat()}_incart_irr_28{'' if MODE == 'full' else '_' + MODE}"
RUN_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = get_device()
json.dump(PLAN, open(RUN_DIR / "28_plan.json", "w"), indent=2)

# ---- notebook 26: tau and seeds of the irr run ----
bases = [b for b in dict.fromkeys([cfg.DATA_DIR / "results", cfg.RESULTS_DIR]) if b.exists()]
tag = "" if MODE == "full" else "_" + MODE
if NB26_SUMMARY is None:
    hits = sorted([p for b in bases for p in b.glob(f"*_reduce_s_false_alarms_26{tag}/26_run_summary.json")], key=lambda p: p.parent.name)
    assert hits, f"notebook 26 ({MODE}) results not found in {bases}. Run notebook 26 first or set NB26_SUMMARY."
    NB26_SUMMARY = hits[-1]
NB26 = json.load(open(NB26_SUMMARY))
assert NB26["mode"] == MODE, (NB26["mode"], MODE)
TAU = float(NB26["tau_S_from_DS1_OOF"]["irr"]); SEEDS = NB26["seeds"]; IRR_GROUPS = NB26["rr_groups"]["irr"]
assert IRR_GROUPS == ["causal5", "irr3"]
print(f"notebook 26: {NB26_SUMMARY} | irr tau_S = {TAU} (chosen on DS1) | seeds {SEEDS}")

NB27_PRED = Path(NB27_PRED) if NB27_PRED else REPO_ROOT / "results" / "2026-12-18_incart_strict_27" / "27_predictions_INCART.parquet"
assert NB27_PRED.exists(), "notebook 27 INCART predictions not found (merge notebook 27 first)"
P27 = pd.read_parquet(NB27_PRED)
print("notebook 27:", NB27_PRED, P27.groupby("method").size().to_dict())
print("results:", RUN_DIR)
""")

md("## 2. INCART: download and convert (same code as notebook 27)")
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
""")

md("""
## 3. Beats and RR inputs (as notebooks 23 and 26)

250-sample beat window and the 5 causal RR ratios (notebook 23 code), plus the 3 irregularity features (`src/rr_context.py`, notebook 26). INCART beats are built the same way from the converted records.
""")
code(r"""
WIN_BEFORE, WIN_AFTER, LOCAL_BEATS, CAUSAL_WINDOW_S = 100, 150, 10, 300

def build_record23(record, raw_dir):                # notebook 23 build_record, with the folder as an argument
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

def beats(records, raw_dir, files):
    for f in files:
        if f.exists():
            print("loaded", f); return dict(np.load(f, allow_pickle=False))
    parts = [build_record23(r, raw_dir) for r in records]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(files[-1], **D)
    return D

def causal5(D):                                      # notebook 23 rr_features("causal")
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.column_stack([D["pre"] / D["avg_causal"], D["post"] / D["avg_causal"], D["local"] / D["avg_causal"],
                             D["pre"] / D["local"], D["post"] / D["pre"]])
    f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
    return np.log(np.clip(f, 0.1, 10.0)).astype(np.float32)

def irr3(D, records, raw_dir):                       # notebook 26: features from all anchor beats, matched by sample
    parts = []
    for r in records:
        ann = wfdb.rdann(str(raw_dir / str(r)), "atr")
        smp, sym = np.asarray(ann.sample), np.asarray(ann.symbol)
        a = np.isin(sym, list(cfg.RR_ANCHOR_SYMBOLS))
        f = rr_context.record_features(smp[a], FS, window_s=CAUSAL_WINDOW_S, local_beats=LOCAL_BEATS)
        f.insert(0, "record", str(r)); parts.append(f)
    E = pd.DataFrame({"record": D["record"].astype(str), "sample": D["sample"].astype(np.int64)}).merge(
        pd.concat(parts, ignore_index=True), on=["record", "sample"], how="left", validate="one_to_one")
    assert E[rr_context.NAMES["irr3"]].notna().all().all()
    return E[rr_context.NAMES["irr3"]].to_numpy(np.float32)

def ensure_mitdb(dest=RAW_DIR):
    dest.mkdir(parents=True, exist_ok=True)
    missing = [f"{r}.{e}" for r in cfg.RECORDS for e in ("hea", "dat", "atr") if not (dest / f"{r}.{e}").exists()]
    if missing:
        import urllib.request
        for n in missing:
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/{n}", dest / n)

ensure_mitdb()
DM = beats(cfg.RECORDS, RAW_DIR, [CACHE23 / f"beats_w{WIN_BEFORE}_{WIN_AFTER}.npz"])     # built by notebook 23/26
DI = beats(INC_RECORDS, INC360_DIR, [cfg.DATA_DIR / "cache_nb27" / f"incart_beats_w{WIN_BEFORE}_{WIN_AFTER}{'_aligned' if ALIGN_R else ''}.npz",
                                     CACHE28 / f"incart_beats_w{WIN_BEFORE}_{WIN_AFTER}{'_aligned' if ALIGN_R else ''}.npz"])
TEST_IDX = np.flatnonzero(np.isin(DM["record"].astype(str), DS2))
RR_M = np.concatenate([causal5(DM), irr3(DM, cfg.RECORDS, RAW_DIR)], 1)
RR_I = np.concatenate([causal5(DI), irr3(DI, INC_RECORDS, INC360_DIR)], 1)
print(f"MIT-BIH DS2 {len(TEST_IDX):,} beats | INCART {len(DI['label']):,} beats | RR inputs {RR_M.shape[1]}")
""")

md("## 4. Load the notebook 26 `irr` models and predict (no training)")
code(r"""
class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False); self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False); self.b2 = nn.BatchNorm1d(cout)
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout)))
    def forward(self, x):
        return F_.relu(self.b2(self.c2(F_.relu(self.b1(self.c1(x))))) + self.skip(x))

class BeatNet(nn.Module):                            # notebook 26
    def __init__(self, n_rr=5, w=32, p_drop=0.3):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(1, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU(),
                                 ResBlock(w, w, 1), ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w, 1),
                                 ResBlock(2 * w, 4 * w, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.rr = nn.Sequential(nn.Linear(n_rr, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(4 * w + 32, 64), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(64, 4))
    def forward(self, x, rr):
        return self.head(torch.cat([self.cnn(x.unsqueeze(1)), self.rr(rr)], 1))

def nb26_hash(groups):                               # notebook 26 cfg_hash for a non-base run
    keys = dict(spec={"arch": "cnn_rr", "rr": groups, "adv": False}, ep={"quick": 25, "full": 30, "smoke": 2}[MODE], pat=6, bs=256,
                lr=1e-3, wd=1e-4, cw=0.5, adv=0.3, win=(WIN_BEFORE, WIN_AFTER), loc=LOCAL_BEATS, cw_s=CAUSAL_WINDOW_S,
                folds=(4, 20261215), smoke=0.15 if MODE == "smoke" else None, v=3)
    return hashlib.sha1(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:10]

@torch.no_grad()
def predict(model, XW, rr, bs=4096):
    model.eval(); out = []
    for i in range(0, len(XW), bs):
        out.append(torch.softmax(model(torch.from_numpy(XW[i:i + bs]).to(DEVICE), torch.from_numpy(rr[i:i + bs]).to(DEVICE)).float(), 1).cpu().numpy())
    return np.concatenate(out)

h = nb26_hash(IRR_GROUPS)
P_DS2, P_INC, P_DS2_saved = [], [], []
for seed in SEEDS:
    for fold in range(4):
        f = CACHE26 / f"nb26_irr_s{seed}_f{fold}_{h}.pt"
        assert f.exists(), f"{f} not found: run notebook 26 ({MODE}) on this Drive first"
        w = torch.load(f, map_location="cpu", weights_only=False)
        assert list(w["rr_groups"]) == IRR_GROUPS
        model = BeatNet(n_rr=RR_M.shape[1]).to(DEVICE); model.load_state_dict(w["state_dict"])
        norm = lambda R: ((R - w["rr_mu"]) / w["rr_sd"]).astype(np.float32)
        P_DS2.append(predict(model, DM["X"][TEST_IDX], norm(RR_M[TEST_IDX])))
        P_INC.append(predict(model, DI["X"], norm(RR_I)))
        P_DS2_saved.append(np.load(f.with_suffix(".npz"))["ds2"])
P_DS2, P_INC = np.mean(P_DS2, 0), np.mean(P_INC, 0)

def decide(P, tau=None):                             # notebook 26
    if tau is None:
        return P.argmax(1)
    Q = P.copy(); Q[:, S] = -1
    pred = Q.argmax(1); pred[P[:, S] >= tau] = S
    return pred
lab = lambda a: np.array(CLASSES)[a]

# check: the loaded models reproduce notebook 26's own DS2 probabilities (same models, same inputs)
diff = np.abs(P_DS2 - np.mean(P_DS2_saved, 0)).max()
print(f"max |DS2 probability - notebook 26| = {diff:.2e}")
assert diff < 1e-3, "loaded models do not reproduce notebook 26: wrong files or inputs"
print("PASS: loaded irr models reproduce notebook 26 on DS2.")
""")

md("""
## 5. Scores on INCART (all methods on the same beats)

The beats are exactly those notebook 27 scored for our base CNN. 95% CIs resample the 32 patients.
""")
code(r"""
base = P27[P27["method"] == "Ours"][["record", "patient", "sample", "label"]].reset_index(drop=True)
irr = pd.DataFrame({"record": DI["record"].astype(str), "sample": DI["sample"].astype(np.int64),
                    "label_irr": DI["label"].astype(str), "irr_tauS": lab(decide(P_INC, TAU)), "irr_argmax": lab(decide(P_INC))})
M = base.merge(irr, on=["record", "sample"], how="left")
cov = M["irr_tauS"].notna().mean()
print(f"coverage of notebook 27's beats: {cov:.5f}")
assert cov > 0.999 and (M.dropna()["label"] == M.dropna()["label_irr"]).all()
M = M.dropna(subset=["irr_tauS"])

NAMES = {"irr_tauS": "Ours, CNN + irr (tauS)", "irr_argmax": "Ours, CNN + irr (argmax)", "Ours": "Ours, CNN + causal RR (base)",
         "Saenz": "Saenz-Cogollo 2020 (strict)", "Mondejar": "Mondéjar-Guerra 2019 (strict)", "Zhang": "Zhang 2021 (strict)"}
PATIENTS = sorted(set(PATIENT_OF.values()))
PRED = {"irr_tauS": M[["record", "patient", "sample", "label"]].assign(pred=M["irr_tauS"].to_numpy()),
        "irr_argmax": M[["record", "patient", "sample", "label"]].assign(pred=M["irr_argmax"].to_numpy())}
keys = M[["record", "sample"]]
for m in ("Ours", "Saenz", "Mondejar", "Zhang"):
    d = P27[P27["method"] == m]
    PRED[m] = keys.merge(d, on=["record", "sample"], how="inner")      # same beats for every method
COUNTS = {k: pt.counts_from_preds(v.assign(record=v["patient"]), records=PATIENTS) for k, v in PRED.items()}
NO_P15 = np.array([p != "P15" for p in PATIENTS])

def boot_ci(C, n=2000, seed=20261218):
    rng = np.random.default_rng(seed)
    b = [pt.metrics_from(C[rng.integers(0, len(C), len(C))].sum(0))["S_F1"] for _ in range(n)]
    return np.nanpercentile(b, [2.5, 97.5])

rows = []
for k, C in COUNTS.items():
    f, w = pt.pooled(C), pt.pooled(C, NO_P15)
    lo, hi = boot_ci(C)
    rows.append({"method": NAMES[k], "beats": int(C[:, :, [pt.TP, pt.FN]].sum()), "S_found": f["S_found"], "S_false_alarms": f["S_false_alarms"],
                 "S_Se": f["S_Se"], "S_+P": f["S_+P"], "S_F1": f["S_F1"], "S_F1_ci": f"[{lo:.2f}, {hi:.2f}]",
                 "S_F1_without_P15": w["S_F1"], "V_F1": f["V_F1"], "macro_F1": f["macro_F1"]})
INC = pd.DataFrame(rows)
INC.to_csv(RUN_DIR / "28_incart_scores.csv", index=False)
display(INC.round(3))

# check: notebook 27's own numbers are reproduced on these beats (within 0.005: a handful of edge beats may differ)
t27 = REPO_ROOT / "results" / "2026-12-18_incart_strict_27" / "27_incart_table.csv"
if t27.exists() and MODE == "full":
    T = pd.read_csv(t27)
    name27 = {"Ours": "Ours, CNN + causal RR", "Mondejar": "Mondéjar-Guerra 2019 (strict)", "Saenz": "Saenz-Cogollo 2020 (strict)", "Zhang": "Zhang 2021 (strict)"}
    for k, n in name27.items():
        a, b = T.set_index("method").loc[n, "INCART S-F1"], INC.set_index("method").loc[NAMES[k], "S_F1"]
        print(f"{n:32s} notebook 27 {a:.3f} | here {b:.3f}")
        assert abs(a - b) < 0.005
""")

md("""
## 6. The planned test: irr / tauS vs base, then vs the published strict methods

Paired over the 32 INCART patients (`src/paired_tests.py`, as notebooks 25 and 26): Δ pooled S-F1 with a 95% patient-bootstrap CI, Wilcoxon on per-patient S-F1 (patients with S beats), Holm within the family, and whether Δ keeps its sign when any single patient is removed.
""")
code(r"""
tester = pt.PairedTester(len(PATIENTS), seed=20261218)
SUBSETS = {"all 32 patients": np.ones(len(PATIENTS), bool), "without P15": NO_P15}
rows = []
for sub, mask in SUBSETS.items():
    for b in ("Ours", "Saenz", "Mondejar", "Zhang"):
        rows += [{"family": "irr tauS vs others", "subset": sub, **r} for r in tester.test(COUNTS["irr_tauS"], COUNTS[b], mask, NAMES["irr_tauS"], NAMES[b])]
TESTS = pt.add_holm(pd.DataFrame(rows))
TESTS.to_csv(RUN_DIR / "28_paired_tests.csv", index=False)
cols = ["B", "A_value", "B_value", "delta", "ci_low", "ci_high", "records_A_better", "records_B_better", "p_wilcoxon_holm", "rests_on_one_record"]
for sub in SUBSETS:
    print(f"\n=== {sub} | S-F1 (records = patients) ===")
    display(TESTS[(TESTS["subset"] == sub) & (TESTS["metric"] == "S_F1")][cols].round(3))

prim = TESTS[(TESTS["subset"] == "all 32 patients") & (TESTS["metric"] == "S_F1") & (TESTS["B"] == NAMES["Ours"])].iloc[0]
SUPPORTED = bool(prim["delta"] > 0 and prim["ci_low"] > 0)
VERDICT = (f"Primary (planned): Δ INCART S-F1 irr/tauS − base = {prim['delta']:+.3f} [{prim['ci_low']:+.2f}, {prim['ci_high']:+.2f}] → "
           + ("SUPPORTED (CI excludes 0)." if SUPPORTED else "NOT CONFIRMED (CI includes 0 or Δ ≤ 0)."))
print("\n" + VERDICT)
""")

md("## 7. One table for the paper: DS2 and INCART")
code(r"""
nb26_ds2 = pd.read_csv(Path(NB26_SUMMARY).parent / "26_ds2_metrics.csv")
T27 = pd.read_csv(t27).set_index("method") if t27.exists() else None
rows = []
for k in ["irr_tauS", "Ours", "Saenz", "Mondejar", "Zhang"]:
    inc = INC.set_index("method").loc[NAMES[k]]
    if k == "irr_tauS":
        r = nb26_ds2[(nb26_ds2["run"] == "irr") & (nb26_ds2["rule"] == "tauS")].iloc[0]
        ds2, ds2_wo, src = r["S_F1"], r["S_F1_without_232"], "nb26 (designed after seeing DS2)"
    else:
        n27 = {"Ours": "Ours, CNN + causal RR", "Mondejar": "Mondéjar-Guerra 2019 (strict)", "Saenz": "Saenz-Cogollo 2020 (strict)", "Zhang": "Zhang 2021 (strict)"}[k]
        ds2 = T27.loc[n27, "DS2 S-F1 (this run)"] if T27 is not None else np.nan
        ds2_wo = T27.loc[n27, "DS2 S-F1 without 232"] if T27 is not None else np.nan
        src = "nb27 run"
    rows.append({"method": NAMES[k], "DS2 S-F1": ds2, "DS2 without 232": ds2_wo, "INCART S-F1": inc["S_F1"], "INCART 95% CI": inc["S_F1_ci"],
                 "INCART without P15": inc["S_F1_without_P15"], "INCART false S alarms": inc["S_false_alarms"], "DS2 source": src})
PAPER = pd.DataFrame(rows)
PAPER.to_csv(RUN_DIR / "28_paper_table.csv", index=False)
display(PAPER.round(3))
""")

md("## 8. Summary (auto-generated) and save")
code(r"""
def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"
L = [f"# Notebook 28 ({MODE}), {date.today().isoformat()}: rhythm-irregularity fix on INCART (planned test)", "",
     f"Model: notebook 26 `irr / tauS` (τ = {TAU:.2f} from DS1), saved weights, no retraining. Base: notebook 27 CNN + causal RR.", "",
     f"**{VERDICT}**", "", "| Method | DS2 S-F1 | DS2 without 232 | INCART S-F1 [95% CI] | INCART without P15 | INCART false S alarms |", "|---|---|---|---|---|---|"]
for _, r in PAPER.iterrows():
    L.append(f"| {r['method']} | {r['DS2 S-F1']:.3f} | {r['DS2 without 232']:.3f} | {r['INCART S-F1']:.3f} {r['INCART 95% CI']} | "
             f"{r['INCART without P15']:.3f} | {r['INCART false S alarms']:,} |")
L += ["", "irr / tauS vs each method on INCART: Δ S-F1 [95% CI], patients better (irr/other), Wilcoxon p (Holm)", "",
      "| Other | all patients | patients | p | without P15 | patients | p |", "|---|---|---|---|---|---|---|"]
t = TESTS[TESTS["metric"] == "S_F1"]
for b, g in t.groupby("B", sort=False):
    f, w = g[g["subset"] == "all 32 patients"].iloc[0], g[g["subset"] == "without P15"].iloc[0]
    L.append(f"| {b} | {f['delta']:+.3f} [{f['ci_low']:+.2f}, {f['ci_high']:+.2f}] | {f['records_A_better']}/{f['records_B_better']} | {fmt_p(f['p_wilcoxon_holm'])} | "
             f"{w['delta']:+.3f} [{w['ci_low']:+.2f}, {w['ci_high']:+.2f}] | {w['records_A_better']}/{w['records_B_better']} | {fmt_p(w['p_wilcoxon_holm'])} |")
L += ["", "DS2 for irr / tauS was seen before this test (notebook 26 ablation); INCART is the only untouched evaluation."]
TEXT = "\n".join(L)
(RUN_DIR / "SUMMARY.md").write_text(TEXT + "\n"); print(TEXT)
pd.concat([v.assign(method=k) for k, v in PRED.items() if k.startswith("irr")]).to_parquet(RUN_DIR / "28_predictions_INCART.parquet", index=False)
json.dump({"notebook": "28_incart_irregularity_check", "mode": MODE, "date": date.today().isoformat(), "plan": PLAN, "tau_S": TAU,
           "seeds": SEEDS, "nb26_summary": str(NB26_SUMMARY), "nb27_predictions": str(NB27_PRED), "supported": SUPPORTED, "verdict": VERDICT},
          open(RUN_DIR / "28_run_summary.json", "w"), indent=2, default=float)
print("\nsaved to", RUN_DIR)
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "28_incart_irregularity_check.ipynb"
nbf.write(nb, out)
print("wrote", out)
