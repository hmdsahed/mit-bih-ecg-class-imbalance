"""Builds notebooks/23_deep_learning_ds1_ds2.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 23 — Deep learning on DS1→DS2: can a CNN + RR model lift S-F1?

**Why.** Our XGBoost (38 features) gets S-F1 0.20 on DS2. Published deep models report 0.77 (Niu 2020) and 0.84 (Zhang 2021). This notebook tests a 1D CNN on the raw beat **plus patient-normalised RR features**, under a strict protocol.

**Design (fixed before any result).**
* Train on DS1 (22 records), test **once** on DS2. Paced records excluded, AAMI N/S/V/F.
* **No DS2 in any choice.** Early stopping, the S threshold and the run ranking use **held-out DS1 patients** only (4-fold cross-validation by record inside DS1). DS2 = average of the 4 fold models.
* Input: 250-sample beat window (100 before R, 150 after, MLII, 0.5–40 Hz) + 5 RR ratios (log): pre/avg, post/avg, local/avg, pre/local, post/pre. No absolute RR (notebook 20: it learns each patient's heart rate).
* "avg" = the patient's mean RR. Two label-free versions:
  * `global`: mean over the whole recording. **This is what Zhang 2021, Niu 2020, de Chazal 2004, Lin 2014 and Mondéjar 2019 do** (docs/LIT_COMPARISON_DS2.md §4). Primary run, so we compare like with like.
  * `causal`: mean over the trailing 5 min. Deployable beat by beat.
* Loss: class-weighted cross-entropy (weights = balanced^0.5). Light augmentation (scale, offset, noise, shift).
* Runs (full mode): `cnn_rr_global` (**primary**), `cnn_rr_causal`, `cnn_rr_adv_global` (+ patient-adversarial head, as Zhang 2021), `cnn_only` (no RR), `rr_only_global` (no CNN). The ablations show *where* the gain comes from.

**Metrics.** Per class Se, +P, F1; macro-F1; S-AP. 95% CI by resampling DS2 records. Also without record 232 (75% of DS2 S beats) and without 202 (same person as 201).

**How to run.** Colab: Runtime → GPU, then run all. `MODE = "quick"` (2 runs, 1 seed, about 10 min on a T4), then `MODE = "full"` (5 runs × 3 seeds, about 1–1.5 h). Fits are cached on Drive, so you can stop and resume.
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
    os.environ.setdefault("ECG_DATA_DIR", "/content/drive/MyDrive/mitbih_data")   # data + cache survive restarts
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
MODE = os.environ.get("NB23_MODE", "quick")     # "quick" (2 runs, 1 seed) or "full" (5 runs x 3 seeds)
# =========================================================

import json, time, hashlib, warnings
from datetime import date
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F_
from sklearn.model_selection import StratifiedGroupKFold

from src import config as cfg
from src.data import load_record
from src.metrics import summary, confusion, subject_bootstrap_ci
from src.utils import get_device, set_seed

try:
    display
except NameError:
    display = print

warnings.filterwarnings("ignore", category=FutureWarning)
assert MODE in {"quick", "full", "smoke"}           # "smoke" = 2 epochs, for code checks only

# ---- fixed design (do not change after seeing DS2 results) ----
RUN_SPECS = {
    "cnn_rr_global":     {"arch": "cnn_rr", "rr": "global", "adv": False},   # primary (literature protocol)
    "cnn_rr_causal":     {"arch": "cnn_rr", "rr": "causal", "adv": False},   # deployable RR normalisation
    "cnn_rr_adv_global": {"arch": "cnn_rr", "rr": "global", "adv": True},    # + patient-adversarial head
    "cnn_only":          {"arch": "cnn",    "rr": None,     "adv": False},   # ablation: no RR
    "rr_only_global":    {"arch": "rr",     "rr": "global", "adv": False},   # ablation: no CNN
}
PRIMARY_RUN = "cnn_rr_global"
RUNS = ["cnn_rr_global", "rr_only_global"] if MODE in {"quick", "smoke"} else list(RUN_SPECS)
if os.environ.get("NB23_RUNS"):                     # optional override, e.g. "cnn_rr_causal,cnn_only"
    RUNS = os.environ["NB23_RUNS"].split(",")
assert set(RUNS) <= set(RUN_SPECS) and PRIMARY_RUN in RUNS
SEEDS = [42, 123, 2026] if MODE == "full" else [42]
N_FOLDS = 4                 # inner CV over DS1 records (validation patients for early stopping + threshold)
FOLD_SEED = 20261215        # same folds for every run and seed
MAX_EPOCHS = {"quick": 25, "full": 30, "smoke": 2}[MODE]
PATIENCE = 6                # early stopping on held-out DS1 patients' macro-F1
BATCH = 256
LR, WEIGHT_DECAY = 1e-3, 1e-4
CLASS_WEIGHT_POWER = 0.5    # 0 = no weighting, 1 = fully balanced
ADV_LAMBDA = 0.3            # max gradient-reversal strength (adversarial run only)
WIN_BEFORE, WIN_AFTER = 100, 150   # samples at 360 Hz: 0.28 s before R (P wave), 0.42 s after (T wave)
LOCAL_BEATS = 10            # local RR = mean of the last 10 RR intervals
CAUSAL_WINDOW_S = 300       # causal patient average = trailing 5 min
TAU_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
BOOTSTRAP_REPS = 2000 if MODE == "full" else 300
SMOKE_TRAIN_FRACTION = 0.15  # smoke mode only: train on 15% of DS1 beats

CLASSES = cfg.CLASSES; S, V = CLASSES.index("S"), CLASSES.index("V")
DS1 = [str(r) for r in cfg.DS1]; DS2 = [str(r) for r in cfg.DS2]
FS = cfg.FS
RAW_DIR = cfg.RAW_DIR
CACHE_DIR = cfg.DATA_DIR / "cache_nb23"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_BASE = cfg.DATA_DIR / "results" if IN_COLAB else cfg.RESULTS_DIR   # Colab: keep results on Drive (the clone is wiped)
RUN_DIR = RESULTS_BASE / f"{date.today().isoformat()}_dl_ds1_ds2_23{'' if MODE == 'full' else '_' + MODE}"
RUN_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = get_device()
torch.set_num_threads(max(1, os.cpu_count() or 1))
print(f"mode {MODE} | runs {RUNS} | seeds {SEEDS} | epochs ≤ {MAX_EPOCHS} | device {DEVICE} | torch {torch.__version__}")
print("data:", cfg.DATA_DIR, "| results:", RUN_DIR)
""")

md(r"""
## 2. Data: download MIT-BIH and cut beats

* Same filter and per-record scaling as notebook 05 (`src.data.load_record`: 0.5–40 Hz band-pass, (x − median)/IQR per record). R-peak positions come from the annotations, as in all papers in the table.
* RR intervals use every annotated beat (Q beats too) as an anchor. Only N/S/V/F beats are kept as targets.
* Cached in `cache_nb23/beats_w100_150.npz` after the first run.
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
        import wfdb
        wfdb.dl_database("mitdb", dl_dir=str(dest), records=sorted({n.split('.')[0] for n in missing}))
    except Exception as e:                      # PhysioNet down or blocked: official AWS open-data mirror
        print("PhysioNet failed:", type(e).__name__, "-> using physionet-open S3 mirror")
        import urllib.request
        for n in missing:
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/{n}", dest / n)
    assert not [n for n in need if not (dest / n).exists()], "download incomplete"

def build_record(record):
    sig, samples, symbols = load_record(record, RAW_DIR)
    anchor = np.isin(symbols, list(cfg.RR_ANCHOR_SYMBOLS))
    s, sym = samples[anchor], symbols[anchor]
    assert np.all(np.diff(s) > 0)
    rr = np.diff(s) / FS
    pre, post = np.r_[np.nan, rr], np.r_[rr, np.nan]
    local = pd.Series(pre).rolling(LOCAL_BEATS, min_periods=1).mean().to_numpy()          # last 10 RR, causal
    ser = pd.Series(pre, index=pd.to_timedelta(s / FS, unit="s"))
    avg_causal = ser.rolling(f"{CAUSAL_WINDOW_S}s", min_periods=1).mean().to_numpy()       # trailing 5 min
    avg_global = np.full(len(pre), np.nanmean(pre))                                       # whole recording
    keep = np.isin(sym, list(cfg.AAMI)) & (s - WIN_BEFORE >= 0) & (s + WIN_AFTER <= len(sig))
    idx = s[keep]
    win = np.stack([sig[i - WIN_BEFORE: i + WIN_AFTER] for i in idx]).astype(np.float32)
    return dict(record=np.full(keep.sum(), str(record)), sample=idx, label=np.array([cfg.AAMI[x] for x in sym[keep]]),
                pre=pre[keep], post=post[keep], local=local[keep], avg_causal=avg_causal[keep],
                avg_global=avg_global[keep], X=win)

BEATS_FILE = CACHE_DIR / f"beats_w{WIN_BEFORE}_{WIN_AFTER}.npz"
if BEATS_FILE.exists():
    D = dict(np.load(BEATS_FILE, allow_pickle=False))
    print("loaded", BEATS_FILE)
else:
    ensure_mitdb()
    parts = [build_record(r) for r in cfg.RECORDS]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(BEATS_FILE, **D)
    print("saved", BEATS_FILE)
RECORD, Y_STR, XW = D["record"].astype(str), D["label"].astype(str), D["X"]
Y = np.array([CLASSES.index(c) for c in Y_STR])
print(f"{len(Y):,} beats, {len(np.unique(RECORD))} records, window {XW.shape[1]} samples")
""")

md(r"""
## 3. RR features (label-free) and the DS1 / DS2 split

The 5 RR ratios are log-transformed (so "twice as early" and "twice as late" are symmetric). Beats at a record edge have no pre or post RR: the ratio is set to 1 (= normal).
""")
code(r"""
def rr_features(kind):
    avg = D["avg_global"] if kind == "global" else D["avg_causal"]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.column_stack([D["pre"] / avg, D["post"] / avg, D["local"] / avg, D["pre"] / D["local"], D["post"] / D["pre"]])
    f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
    return np.log(np.clip(f, 0.1, 10.0)).astype(np.float32)
RR_NAMES = ["pre/avg", "post/avg", "local/avg", "pre/local", "post/pre"]
RR = {k: rr_features(k) for k in ("global", "causal")}

TRAIN_IDX = np.flatnonzero(np.isin(RECORD, DS1))
TEST_IDX = np.flatnonzero(np.isin(RECORD, DS2))
assert len(np.intersect1d(TRAIN_IDX, TEST_IDX)) == 0 and len(TRAIN_IDX) + len(TEST_IDX) == len(Y)
assert set(RECORD[TRAIN_IDX]) == set(DS1) and set(RECORD[TEST_IDX]) == set(DS2)

REF_COUNTS = {"DS1": {"N": 45866, "S": 944, "V": 3788, "F": 415},     # de Chazal 2004
              "DS2": {"N": 44259, "S": 1837, "V": 3221, "F": 388}}
rows = []
for name, idx in [("DS1", TRAIN_IDX), ("DS2", TEST_IDX)]:
    for c in CLASSES:
        ours, ref = int((Y_STR[idx] == c).sum()), REF_COUNTS[name][c]
        rows.append({"set": name, "class": c, "ours": ours, "reference": ref, "ok": abs(ours - ref) <= max(5, round(0.01 * ref))})
CNT = pd.DataFrame(rows)
display(CNT.pivot(index="class", columns="set", values=["ours", "reference"]).reindex(CLASSES))
assert CNT["ok"].all(), CNT[~CNT["ok"]]
print("PASS: class counts match the published DS1/DS2 split (tolerance max(5, 1%)).")

# S beats per record: early vs normal RR (global avg), to see why RR matters
tmp = pd.DataFrame({"record": RECORD, "y": Y_STR, "pre_avg": np.exp(RR["global"][:, 0])})
print("Median pre-RR / patient mean RR:", tmp.groupby("y")["pre_avg"].median().reindex(CLASSES).round(2).to_dict())
print("DS2 S beats by record:", tmp[np.isin(RECORD, DS2) & (Y_STR == "S")]["record"].value_counts().head(5).to_dict())
""")

md(r"""
## 4. Validation patients inside DS1

4 folds **by record** (stratified so each fold has some S and V). Each model trains on 3 folds, stops early on the 4th, and predicts the 4th (out-of-fold, OOF). The OOF predictions cover all of DS1 and are the only thing used to choose the S threshold and rank runs.
""")
code(r"""
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
FOLDS = [(TRAIN_IDX[a], TRAIN_IDX[b]) for a, b in sgkf.split(TRAIN_IDX, Y[TRAIN_IDX], groups=RECORD[TRAIN_IDX])]
fold_tab = []
for k, (tr, va) in enumerate(FOLDS):
    assert not set(RECORD[tr]) & set(RECORD[va])
    fold_tab.append({"fold": k, "val_records": " ".join(sorted(set(RECORD[va]))),
                     **{f"val_{c}": int((Y[va] == i).sum()) for i, c in enumerate(CLASSES)}})
display(pd.DataFrame(fold_tab))
assert np.array_equal(np.sort(np.concatenate([va for _, va in FOLDS])), TRAIN_IDX)
""")

md(r"""
## 5. Model

* **CNN branch**: small 1D ResNet (4 residual blocks, 32→128 channels, ~0.3 M parameters) → global average pool.
* **RR branch**: 2-layer MLP on the 5 RR ratios.
* Both are concatenated → classifier (4 classes).
* **Adversarial head** (one run): a second classifier tries to guess *which training patient* the beat came from. A gradient-reversal layer makes the shared features *worse* at that, so they carry less patient identity (Zhang 2021 idea). It uses DS1 patients only.
""")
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

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None

class BeatNet(nn.Module):
    def __init__(self, arch, n_rr=5, n_domains=0, w=32, p_drop=0.3):
        super().__init__()
        self.arch, d = arch, 0
        if arch in ("cnn", "cnn_rr"):
            self.cnn = nn.Sequential(nn.Conv1d(1, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU(),
                                     ResBlock(w, w, 1), ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w, 1),
                                     ResBlock(2 * w, 4 * w, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            d += 4 * w
        if arch in ("rr", "cnn_rr"):
            self.rr = nn.Sequential(nn.Linear(n_rr, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
            d += 32
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(d, 64), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(64, 4))
        self.adv = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_domains)) if n_domains else None
    def forward(self, x, rr, lam=0.0):
        z = []
        if self.arch in ("cnn", "cnn_rr"):
            z.append(self.cnn(x.unsqueeze(1)))
        if self.arch in ("rr", "cnn_rr"):
            z.append(self.rr(rr))
        z = torch.cat(z, 1)
        dom = self.adv(GradReverse.apply(z, lam)) if self.adv is not None else None
        return self.head(z), dom

print("parameters:", {a: sum(p.numel() for p in BeatNet(a).parameters()) for a in ("cnn_rr", "cnn", "rr")})
""")

md(r"""
## 6. Training (one model per run × seed × fold, cached)

* Early stopping on **macro-F1 of the held-out DS1 patients** (classes present only), patience 6. The best epoch's weights are kept.
* RR features are standardised with the training folds' mean and SD only.
""")
code(r"""
XW_T = torch.from_numpy(XW)

def augment(x, g):
    n = x.shape[0]
    x = x * torch.empty(n, 1, device=x.device).uniform_(0.9, 1.1, generator=g)
    x = x + torch.empty(n, 1, device=x.device).uniform_(-0.1, 0.1, generator=g)
    x = x + 0.03 * torch.randn(x.shape, device=x.device, generator=g)
    shift = int(torch.randint(-5, 6, (1,), generator=g, device=x.device))
    return torch.roll(x, shift, dims=1)

@torch.no_grad()
def predict(model, idx, rr_t, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        logits, _ = model(XW_T[j].to(DEVICE), rr_t[j].to(DEVICE))
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out)

def val_macro_f1(y, P):
    return summary(np.array(CLASSES)[y], np.array(CLASSES)[P.argmax(1)])["macro_f1"]

def cfg_hash(run):
    keys = dict(spec=RUN_SPECS[run], ep=MAX_EPOCHS, pat=PATIENCE, bs=BATCH, lr=LR, wd=WEIGHT_DECAY, cw=CLASS_WEIGHT_POWER,
                adv=ADV_LAMBDA, win=(WIN_BEFORE, WIN_AFTER), loc=LOCAL_BEATS, cw_s=CAUSAL_WINDOW_S, folds=(N_FOLDS, FOLD_SEED),
                smoke=SMOKE_TRAIN_FRACTION if MODE == "smoke" else None, v=3)
    return hashlib.sha1(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:10]

def train_one(run, seed, fold):
    spec = RUN_SPECS[run]
    tr, va = FOLDS[fold]
    if MODE == "smoke":
        tr = np.random.default_rng(seed).choice(tr, int(SMOKE_TRAIN_FRACTION * len(tr)), replace=False)
    set_seed(seed * 100 + fold)
    g = torch.Generator(device="cpu").manual_seed(seed * 100 + fold)
    rr_raw = RR[spec["rr"]] if spec["rr"] else np.zeros((len(Y), 5), np.float32)
    mu, sd = rr_raw[tr].mean(0), rr_raw[tr].std(0) + 1e-6                 # training folds only
    rr_t = torch.from_numpy(((rr_raw - mu) / sd).astype(np.float32))
    counts = np.bincount(Y[tr], minlength=4).astype(float)
    cw = (counts.sum() / (4 * np.maximum(counts, 1))) ** CLASS_WEIGHT_POWER
    cw_t = torch.tensor(cw, dtype=torch.float32, device=DEVICE)
    recs = sorted(set(RECORD[tr])); dom = np.array([recs.index(r) for r in RECORD[tr]])
    model = BeatNet(spec["arch"], n_domains=len(recs) if spec["adv"] else 0).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    y_t, dom_t = torch.from_numpy(Y), torch.zeros(len(Y), dtype=torch.long)
    dom_t[tr] = torch.from_numpy(dom)
    best, best_state, best_ep, wait, hist = -1, None, -1, 0, []
    steps_per_epoch = int(np.ceil(len(tr) / BATCH))
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        tot = 0.0
        for b in range(steps_per_epoch):
            j = perm[b * BATCH:(b + 1) * BATCH]
            x = augment(XW_T[j], g).to(DEVICE)
            r, yy = rr_t[j].to(DEVICE), y_t[j].to(DEVICE)
            p = (ep * steps_per_epoch + b) / (MAX_EPOCHS * steps_per_epoch)
            lam = ADV_LAMBDA * (2 / (1 + np.exp(-10 * p)) - 1) if spec["adv"] else 0.0
            logits, dlog = model(x, r, lam)
            loss = F_.cross_entropy(logits, yy, weight=cw_t)
            if dlog is not None:
                loss = loss + F_.cross_entropy(dlog, dom_t[j].to(DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        f1 = val_macro_f1(Y[va], predict(model, va, rr_t))
        hist.append((ep, tot / steps_per_epoch, f1))
        if f1 > best + 1e-4:
            best, best_ep, wait = f1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return dict(oof=predict(model, va, rr_t), ds2=predict(model, TEST_IDX, rr_t), best_ep=best_ep, best_val_f1=best,
                hist=np.array(hist))

RES = {}           # (run, seed, fold) -> dict
t0 = time.time()
for run in RUNS:
    for seed in SEEDS:
        for fold in range(N_FOLDS):
            f = CACHE_DIR / f"{run}_s{seed}_f{fold}_{cfg_hash(run)}.npz"
            if f.exists():
                RES[(run, seed, fold)] = dict(np.load(f))
                continue
            t = time.time()
            r = train_one(run, seed, fold)
            np.savez(f, **r)
            RES[(run, seed, fold)] = r
            print(f"{run:18s} seed {seed} fold {fold}: best epoch {int(r['best_ep']):2d}, val macro-F1 {float(r['best_val_f1']):.3f} "
                  f"({time.time() - t:.0f} s, total {(time.time() - t0) / 60:.1f} min)")
print("all fits done")
""")

md(r"""
## 7. Choices made on DS1 only: S threshold and run ranking

* **Decision rule.** `argmax` = the most likely class. `tuned` = call S when P(S) ≥ τ, else the most likely of N/V/F. τ maximises macro-F1 on the **DS1 out-of-fold** predictions. DS2 is not looked at.
* **Run ranking** on DS1 OOF macro-F1, also DS2-free. The primary run was fixed above; any run that ranks higher here is reported as a secondary result.
""")
code(r"""
def oof_probs(run, seed):
    P = np.zeros((len(Y), 4), np.float32)
    for fold, (_, va) in enumerate(FOLDS):
        P[va] = RES[(run, seed, fold)]["oof"]
    return P[TRAIN_IDX]

def ds2_probs(run, seed):
    return np.mean([RES[(run, seed, f)]["ds2"] for f in range(N_FOLDS)], 0)

def decide(P, tau=None):
    if tau is None:
        return P.argmax(1)
    Q = P.copy(); Q[:, S] = -1
    pred = Q.argmax(1)
    pred[P[:, S] >= tau] = S
    return pred

def lab(a):
    return np.array(CLASSES)[a]

TAU, rank_rows = {}, []
for run in RUNS:
    P = np.mean([oof_probs(run, s) for s in SEEDS], 0)
    yt = lab(Y[TRAIN_IDX])
    scores = [summary(yt, lab(decide(P, t)))["macro_f1"] for t in TAU_GRID]
    TAU[run] = float(TAU_GRID[int(np.argmax(scores))])
    m_arg, m_tun = summary(yt, lab(decide(P)), P), summary(yt, lab(decide(P, TAU[run])), P)
    rank_rows.append({"run": run, "DS1_OOF_macroF1_argmax": m_arg["macro_f1"], "DS1_OOF_macroF1_tuned": m_tun["macro_f1"],
                      "tau_S": TAU[run], "DS1_OOF_S_F1_tuned": m_tun["f1_S"], "DS1_OOF_S_AP": m_arg["ap_S"],
                      "best_epochs": [int(RES[(run, s, f)]["best_ep"]) for s in SEEDS for f in range(N_FOLDS)]})
RANK = pd.DataFrame(rank_rows).sort_values("DS1_OOF_macroF1_tuned", ascending=False)
display(RANK.round(3))
RANK.to_csv(RUN_DIR / "23_ds1_oof_ranking.csv", index=False)
""")

md(r"""
## 8. DS2 results (test set, used once)

Gross statistics over all DS2 beats, as in the published tables. `seed ensemble` = average of all seeds × folds.
""")
code(r"""
YT = lab(Y[TEST_IDX]); REC_T = RECORD[TEST_IDX]

def row(run, label, P, rule, mask=None):
    tau = TAU[run] if rule == "tuned" else None
    m = np.ones(len(YT), bool) if mask is None else mask
    s = summary(YT[m], lab(decide(P[m], tau)), P[m])
    return {"run": run, "variant": label, "rule": rule, "beats": int(m.sum()), "accuracy": s["accuracy"],
            **{f"{c}_{k}": s[f"{kk}_{c}"] * (100 if k != "F1" else 1) for c in CLASSES
               for k, kk in [("Se", "recall"), ("+P", "precision"), ("F1", "f1")]},
            "S_AP": s["ap_S"], "macro_F1": s["macro_f1"]}

PENS = {run: np.mean([ds2_probs(run, s) for s in SEEDS], 0) for run in RUNS}
rows = []
for run in RUNS:
    for rule in ("argmax", "tuned"):
        rows.append(row(run, "seed ensemble", PENS[run], rule))
        rows.append(row(run, "without 232", PENS[run], rule, REC_T != "232"))
        rows.append(row(run, "without 202", PENS[run], rule, REC_T != "202"))
        if len(SEEDS) > 1:
            for s in SEEDS:
                rows.append(row(run, f"seed {s}", ds2_probs(run, s), rule))
DS2M = pd.DataFrame(rows)
DS2M.to_csv(RUN_DIR / "23_ds2_metrics.csv", index=False)

# per-beat DS2 predictions of every run (seed ensemble, both rules): input of notebook 25
PRED_DS2 = pd.concat([pd.DataFrame({"method": run, "step": rule, "labels": "label", "record": REC_T,
                                    "sample": D["sample"][TEST_IDX], "label": YT,
                                    "pred": lab(decide(PENS[run], TAU[run] if rule == "tuned" else None))})
                      for run in RUNS for rule in ("argmax", "tuned")], ignore_index=True)
PRED_DS2.to_parquet(RUN_DIR / "23_predictions_DS2.parquet", index=False)
print(f"saved {len(PRED_DS2):,} DS2 predictions ->", RUN_DIR / "23_predictions_DS2.parquet")
show = ["run", "variant", "rule", "S_Se", "S_+P", "S_F1", "S_AP", "V_Se", "V_+P", "V_F1", "F_F1", "macro_F1", "accuracy"]
display(DS2M[DS2M["variant"].isin(["seed ensemble", "without 232"])][show].round(3))
if len(SEEDS) > 1:
    sd = DS2M[DS2M["variant"].str.startswith("seed ") & (DS2M["variant"] != "seed ensemble")]
    display(sd.groupby(["run", "rule"])[["S_F1", "V_F1", "macro_F1"]].agg(["mean", "std"]).round(3))
""")

md(r"""
### 95% CIs (resampling DS2 records) and per-record S

DS2 has only 22 records and one record (232) holds most S beats, so CIs are wide. Report them.
""")
code(r"""
def f1_from_cm(cm):
    # same definitions as src.metrics.summary: F1 of a class absent from y_true = NaN, macro = mean over present classes
    tp = np.diag(cm).astype(float); sup = cm.sum(1); prd = cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(tp > 0, 2 * tp / (sup + prd), 0.0)
    f1 = np.where(sup > 0, f1, np.nan)
    return {"f1_S": f1[S], "f1_V": f1[V], "macro_f1": np.nanmean(f1)}

def fast_record_bootstrap(y, pred, rec, n_boot, seed):
    # resample records: sum their 4x4 confusion matrices (identical to re-scoring the pooled beats, much faster)
    recs = np.unique(rec)
    ci = {c: i for i, c in enumerate(CLASSES)}
    yi, pi = np.array([ci[c] for c in y]), np.array([ci[c] for c in pred])
    CM = np.zeros((len(recs), 4, 4), int)
    for k, r in enumerate(recs):
        m = rec == r
        np.add.at(CM[k], (yi[m], pi[m]), 1)
    rng = np.random.default_rng(seed)
    boots = [f1_from_cm(CM[rng.integers(0, len(recs), len(recs))].sum(0)) for _ in range(n_boot)]
    point = f1_from_cm(CM.sum(0))
    return {m: (point[m], *np.nanpercentile([b[m] for b in boots], [2.5, 97.5])) for m in point}

ci_rows = []
for run in RUNS:
    for rule in ("argmax", "tuned"):
        pred = lab(decide(PENS[run], TAU[run] if rule == "tuned" else None))
        for met, (pt, lo, hi) in fast_record_bootstrap(YT, pred, REC_T, BOOTSTRAP_REPS, 20261215).items():
            ci_rows.append({"run": run, "rule": rule, "metric": met, "point": pt, "ci_low": lo, "ci_high": hi})
CI = pd.DataFrame(ci_rows)
CI.to_csv(RUN_DIR / "23_bootstrap_ci.csv", index=False)
display(CI.pivot_table(index=["run", "rule"], columns="metric", values=["point", "ci_low", "ci_high"]).round(3))

# per-record S for the primary run (tuned rule) vs XGBoost (notebook 15), if that file is in the repo
pred = lab(decide(PENS[PRIMARY_RUN], TAU[PRIMARY_RUN]))
pr = []
for r in DS2:
    m = REC_T == r
    tp = int(((YT == "S") & (pred == "S") & m).sum())
    pr.append({"record": r, "S_n": int(((YT == "S") & m).sum()), "S_TP": tp, "S_false_alarms": int(((YT != "S") & (pred == "S") & m).sum())})
PER_REC = pd.DataFrame(pr)
xgb_file = REPO_ROOT / "results/2026-12-08_ds1_ds2_15/15_per_record_primary.csv"
if xgb_file.exists():
    x = pd.read_csv(xgb_file, dtype={"record": str})[["record", "S_false_alarms"]].rename(columns={"S_false_alarms": "XGB_S_false_alarms"})
    PER_REC = PER_REC.merge(x, on="record", how="left")
PER_REC.to_csv(RUN_DIR / "23_per_record_S_primary.csv", index=False)
display(PER_REC[(PER_REC["S_n"] > 0) | (PER_REC["S_false_alarms"] > 20)])
display(confusion(YT, pred))
""")

md("## 9. Next to the published table and our XGBoost")
code(r"""
lit = pd.read_csv(REPO_ROOT / "docs/lit_comparison_ds2.csv")
lit = lit[lit["group"] == "inter-patient"][["paper", "year", "method", "S_Se", "S_+P", "S_F1", "V_Se", "V_+P", "V_F1"]].copy()
for c in ("S_F1", "V_F1"):
    lit[c] = pd.to_numeric(lit[c], errors="coerce") / 100
ours = DS2M[(DS2M["variant"] == "seed ensemble")].copy()
ours["paper"] = "Ours, nb23: " + ours["run"] + " (" + ours["rule"] + ")"
ours["method"] = ours["run"].map(lambda r: f"{RUN_SPECS[r]['arch']}, RR avg = {RUN_SPECS[r]['rr']}")
xgb = pd.DataFrame([{"paper": "Ours, nb15: XGBoost 38 features", "S_Se": 19.7, "S_+P": 21.1, "S_F1": 0.204,
                     "V_Se": 87.4, "V_+P": 98.6, "V_F1": 0.926}])
# main columns = full DS2 (incl. 232), as every published row. "without 232" = separate validation column only.
no232 = DS2M[DS2M["variant"] == "without 232"].set_index(["run", "rule"])["S_F1"]
ours["S_F1_without_232"] = [no232[(r, k)] for r, k in zip(ours["run"], ours["rule"])]
xgb["S_F1_without_232"] = 0.29                                     # notebook 20 / LOG (v1, DS2 without 232)
lit["S_F1_without_232"] = np.where(lit["paper"].str.contains("Alforja"), 0.383, np.nan)   # only paper that reports it
# ablation table: every nb23 run (reviewers expect it); the comparison keeps only the primary + deployable models, argmax rule
ABL = ours[["run", "rule", "S_Se", "S_+P", "S_F1", "S_F1_without_232", "V_Se", "V_+P", "V_F1", "F_F1", "macro_F1"]]
ABL.to_csv(RUN_DIR / "23_ablation.csv", index=False)
display(ABL.round(3))
COMPARE_RUNS = ["cnn_rr_global", "cnn_rr_causal"]
ours = ours[ours["run"].isin(COMPARE_RUNS) & (ours["rule"] == "argmax")]
COMP = pd.concat([lit, xgb, ours[["paper", "method", "S_Se", "S_+P", "S_F1", "V_Se", "V_+P", "V_F1", "S_F1_without_232"]]], ignore_index=True)
COMP.to_csv(RUN_DIR / "23_published_comparison.csv", index=False)
display(COMP.round(3))

# unique labels: two "Zhang et al." rows (2014, 2021) would otherwise share one bar position
COMP["label"] = [f"{p} {int(y)}" if pd.notna(y) else str(p) for p, y in zip(COMP["paper"], COMP.get("year", [np.nan] * len(COMP)))]
assert COMP["label"].is_unique
fig, ax = plt.subplots(figsize=(7, 0.32 * len(COMP) + 1))
order = COMP.sort_values("S_F1")
ax.barh(np.arange(len(order)), order["S_F1"], color=["C3" if str(p).startswith("Ours") else "C7" for p in order["paper"]])
ax.set_yticks(np.arange(len(order)), order["label"])
ax.set_xlabel("S-F1 on full DS2 (all 22 records, incl. 232)"); ax.set_xlim(0, 1); ax.grid(axis="x", alpha=0.3)
plt.tight_layout(); fig.savefig(RUN_DIR / "23_s_f1_vs_published.png", dpi=200); plt.show()
""")

md("## 10. Save run summary")
code(r"""
prim = DS2M[(DS2M["run"] == PRIMARY_RUN) & (DS2M["variant"] == "seed ensemble")].set_index("rule")
summary_json = {
    "notebook": "23_deep_learning_ds1_ds2", "mode": MODE, "date": date.today().isoformat(), "device": str(DEVICE),
    "torch": torch.__version__, "runs": RUNS, "seeds": SEEDS, "n_folds": N_FOLDS, "primary_run": PRIMARY_RUN,
    "tau_S_from_DS1_OOF": TAU, "class_counts_check": bool(CNT["ok"].all()),
    "primary_DS2": {rule: {k: float(prim.loc[rule, k]) for k in ["S_Se", "S_+P", "S_F1", "V_Se", "V_+P", "V_F1", "F_F1", "macro_F1"]}
                    for rule in prim.index},
    "settings": dict(MAX_EPOCHS=MAX_EPOCHS, PATIENCE=PATIENCE, BATCH=BATCH, LR=LR, WEIGHT_DECAY=WEIGHT_DECAY,
                     CLASS_WEIGHT_POWER=CLASS_WEIGHT_POWER, ADV_LAMBDA=ADV_LAMBDA, WIN=(WIN_BEFORE, WIN_AFTER),
                     LOCAL_BEATS=LOCAL_BEATS, CAUSAL_WINDOW_S=CAUSAL_WINDOW_S, FOLD_SEED=FOLD_SEED),
}
json.dump(summary_json, open(RUN_DIR / "23_run_summary.json", "w"), indent=2)
print(json.dumps(summary_json["primary_DS2"], indent=1))
print("saved to", RUN_DIR)
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "23_deep_learning_ds1_ds2.ipynb"
nbf.write(nb, out)
print("wrote", out)
