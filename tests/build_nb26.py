"""Builds notebooks/26_reduce_s_false_alarms.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 26 — Fewer false S alarms for the CNN + causal RR model (strict protocol)

**Problem (notebook 25).** On DS2 our CNN finds about as many S beats as Saenz-Cogollo strict (1,244 vs 1,250 of 1,837), but raises **1,802 false S alarms vs 806**. Five records give most of them: 219 (atrial fibrillation), 222, 202, 113, 221. In an irregular rhythm, a short RR looks "early" even for a normal beat.

**Fixes tested** (same CNN, same training as notebook 23; only the RR inputs or the S threshold change):

| Run | RR inputs | Idea |
|---|---|---|
| `base` | 5 ratios to the trailing 5-min **mean** RR | notebook 23 `cnn_rr_causal` (loaded from its cache) |
| `median` | 5 ratios to the trailing 5-min **median** RR | median ignores outliers |
| `irr` | base + 3 **rhythm irregularity** features (last 32 RR before the beat) | "early" means little in AF |
| `saenz` | base + Saenz-Cogollo's 6 RR features (32-beat running mean and SD) | hybrid with the best strict method |

Each run is scored with two rules: `argmax` and `tauS` (call S only when P(S) ≥ τ; τ maximises **S-F1 on DS1** out-of-fold).

**Rule fixed before looking at DS2.** Pick the run + rule with the highest **DS1 out-of-fold S-F1**, if its DS1 V-F1 is no more than 0.02 below `base`. Within 0.005 of the best → the simpler one (order of the table, `argmax` before `tauS`). DS2 is then scored once. All other rows are reported as ablations.

**Outputs.** Pooled S-F1, number of false S alarms, S-F1 without 232, false alarms on the 5 problem records, paired tests vs the notebook 25 baselines (Wilcoxon on per-record S-F1, Holm), and `26_predictions_DS2.parquet` for notebook 25.

**How to run.** Colab: Runtime → GPU, run all. `MODE = "full"` matches notebook 23 full (3 seeds, 30 epochs), so `base` loads from Drive and only 3 runs are trained. Fits are cached; you can stop and resume.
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
    os.environ.setdefault("ECG_DATA_DIR", "/content/drive/MyDrive/mitbih_data")   # same Drive folder as notebook 23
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
MODE = os.environ.get("NB26_MODE", "full")     # "full" (3 seeds, = notebook 23 full) or "quick" (1 seed, = notebook 23 quick)
# =========================================================

import json, time, hashlib, warnings
from datetime import date
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F_
import wfdb
from sklearn.model_selection import StratifiedGroupKFold

from src import config as cfg
from src.data import load_record
from src.metrics import summary, confusion
from src.utils import get_device, set_seed
from src import rr_context
from src import paired_tests as pt

try:
    display
except NameError:
    display = print
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
assert MODE in {"quick", "full", "smoke"}           # "smoke" = 2 epochs on 15% of DS1, code check only

# ---- fixed design (do not change after seeing DS2) ----
RUN_SPECS = {                                        # RR feature groups per run (order = simplicity, for ties)
    "base":   ["causal5"],
    "median": ["median5"],
    "irr":    ["causal5", "irr3"],
    "saenz":  ["causal5", "saenz6"],
}
RULES = ["argmax", "tauS"]
RUNS = list(RUN_SPECS)
if os.environ.get("NB26_RUNS"):
    RUNS = os.environ["NB26_RUNS"].split(",")
assert RUNS[0] == "base" and set(RUNS) <= set(RUN_SPECS)
TIE, V_GUARD = 0.005, 0.02                           # selection rule (see top)

# ---- identical to notebook 23 (so `base` reuses its cached fits) ----
SEEDS = [42, 123, 2026] if MODE == "full" else [42]
N_FOLDS, FOLD_SEED = 4, 20261215
MAX_EPOCHS = {"quick": 25, "full": 30, "smoke": 2}[MODE]
PATIENCE, BATCH, LR, WEIGHT_DECAY = 6, 256, 1e-3, 1e-4
CLASS_WEIGHT_POWER, ADV_LAMBDA = 0.5, 0.3
WIN_BEFORE, WIN_AFTER = 100, 150
LOCAL_BEATS, CAUSAL_WINDOW_S = 10, 300
SMOKE_TRAIN_FRACTION = 0.15
TAU_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
PROBLEM_RECORDS = ["219", "222", "202", "113", "221"]

CLASSES = cfg.CLASSES; S, V = CLASSES.index("S"), CLASSES.index("V")
DS1 = [str(r) for r in cfg.DS1]; DS2 = [str(r) for r in cfg.DS2]
FS, RAW_DIR = cfg.FS, cfg.RAW_DIR
CACHE23 = cfg.DATA_DIR / "cache_nb23"                # notebook 23 cache (beats + base fits)
CACHE26 = cfg.DATA_DIR / "cache_nb26"                # new fits + model weights
for d in (CACHE23, CACHE26):
    d.mkdir(parents=True, exist_ok=True)
RESULTS_BASE = cfg.DATA_DIR / "results" if IN_COLAB else cfg.RESULTS_DIR
RUN_DIR = RESULTS_BASE / f"{date.today().isoformat()}_reduce_s_false_alarms_26{'' if MODE == 'full' else '_' + MODE}"
RUN_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = get_device()
torch.set_num_threads(max(1, os.cpu_count() or 1))
print(f"mode {MODE} | runs {RUNS} | seeds {SEEDS} | epochs <= {MAX_EPOCHS} | device {DEVICE}")
print("data:", cfg.DATA_DIR, "| results:", RUN_DIR)
""")

md("""
## 2. Beats (same as notebook 23)

Loads notebook 23's beat file if it is on Drive; otherwise builds it with the same code.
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
    except Exception as e:
        print("PhysioNet failed:", type(e).__name__, "-> using physionet-open S3 mirror")
        import urllib.request
        for n in missing:
            urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/{n}", dest / n)
    assert not [n for n in need if not (dest / n).exists()], "download incomplete"

def build_record(record):                           # copy of notebook 23
    sig, samples, symbols = load_record(record, RAW_DIR)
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

ensure_mitdb()
BEATS_FILE = CACHE23 / f"beats_w{WIN_BEFORE}_{WIN_AFTER}.npz"
if BEATS_FILE.exists():
    D = dict(np.load(BEATS_FILE, allow_pickle=False)); print("loaded", BEATS_FILE)
else:
    parts = [build_record(r) for r in cfg.RECORDS]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(BEATS_FILE, **D); print("saved", BEATS_FILE)
RECORD, Y_STR, XW, SAMPLE = D["record"].astype(str), D["label"].astype(str), D["X"], D["sample"].astype(np.int64)
Y = np.array([CLASSES.index(c) for c in Y_STR])
TRAIN_IDX = np.flatnonzero(np.isin(RECORD, DS1)); TEST_IDX = np.flatnonzero(np.isin(RECORD, DS2))
assert len(TRAIN_IDX) + len(TEST_IDX) == len(Y)
print(f"{len(Y):,} beats | DS1 {len(TRAIN_IDX):,} | DS2 {len(TEST_IDX):,} | DS2 S beats {(Y[TEST_IDX] == S).sum()}")
assert (Y[TEST_IDX] == S).sum() == 1837 and (Y[TRAIN_IDX] == S).sum() == 944, "class counts differ from de Chazal 2004"
""")

md(r"""
## 3. RR inputs (all causal and label-free)

* `causal5`: notebook 23's 5 log ratios (pre, post, local vs the trailing 5-min mean; pre/local; post/pre).
* `median5`, `irr3`, `saenz6`: `src/rr_context.py` (definitions in its header). Computed from the annotation times of all beats, then matched to our beats by sample.

The plot shows **why `irr3` may help**: in AF records (219, 201, 203) normal beats are often "early" (left), but the rhythm before them is already irregular (right, high CV).
""")
code(r"""
def causal5():                                       # copy of notebook 23 rr_features("causal")
    avg = D["avg_causal"]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.column_stack([D["pre"] / avg, D["post"] / avg, D["local"] / avg, D["pre"] / D["local"], D["post"] / D["pre"]])
    f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
    return np.log(np.clip(f, 0.1, 10.0)).astype(np.float32)

parts = []
for r in cfg.RECORDS:
    ann = wfdb.rdann(str(RAW_DIR / str(r)), "atr")
    smp, sym = np.asarray(ann.sample), np.asarray(ann.symbol)
    a = np.isin(sym, list(cfg.RR_ANCHOR_SYMBOLS))
    f = rr_context.record_features(smp[a], FS, window_s=CAUSAL_WINDOW_S, local_beats=LOCAL_BEATS)
    f.insert(0, "record", str(r)); parts.append(f)
EXTRA = pd.concat(parts, ignore_index=True)
key = pd.DataFrame({"record": RECORD, "sample": SAMPLE})
EXTRA = key.merge(EXTRA, on=["record", "sample"], how="left", validate="one_to_one")
assert len(EXTRA) == len(Y) and EXTRA.notna().all().all(), "RR features missing for some beats"

GROUPS = {"causal5": causal5()}
for g, cols in rr_context.NAMES.items():
    GROUPS[g] = EXTRA[cols].to_numpy(np.float32)
RR_NAMES = {"causal5": ["pre/avg", "post/avg", "local/avg", "pre/local", "post/pre"], **rr_context.NAMES}
# sanity: median5's last two columns equal causal5's (pre/local, post/pre do not use the patient average)
assert np.allclose(GROUPS["median5"][:, 3:], GROUPS["causal5"][:, 3:], atol=1e-5)

def rr_matrix(run):
    return np.concatenate([GROUPS[g] for g in RUN_SPECS[run]], 1)

# figure: normal beats in AF vs S beats elsewhere
T = pd.DataFrame({"record": RECORD, "y": Y_STR, "pre_avg": np.exp(GROUPS["causal5"][:, 0]), "cv": np.exp(EXTRA["log_cv32"])})
grp = np.where(np.isin(RECORD, ["219", "201", "203"]) & (Y_STR == "N"), "N in AF records (219, 201, 203)",
               np.where(Y_STR == "S", "S (all records)", np.where(Y_STR == "N", "N (other records)", "")))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for g, c in [("N (other records)", "#9c9c9c"), ("N in AF records (219, 201, 203)", "#f47230"), ("S (all records)", "#257de0")]:
    m = grp == g
    ax[0].hist(T["pre_avg"][m].clip(0.3, 1.7), bins=60, density=True, histtype="step", lw=1.6, color=c, label=g)
    ax[1].hist(T["cv"][m].clip(0, 0.4), bins=60, density=True, histtype="step", lw=1.6, color=c)
ax[0].set_xlabel("pre-RR / patient mean RR (low = early)"); ax[1].set_xlabel("CV of the last 32 RR (high = irregular)")
ax[0].legend(fontsize=7, frameon=False); [a.set_yticks([]) for a in ax]
plt.tight_layout(); fig.savefig(RUN_DIR / "26_rr_irregularity.png", dpi=200); plt.show()
""")

md("## 4. DS1 folds (same as notebook 23)")
code(r"""
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
FOLDS = [(TRAIN_IDX[a], TRAIN_IDX[b]) for a, b in sgkf.split(TRAIN_IDX, Y[TRAIN_IDX], groups=RECORD[TRAIN_IDX])]
for k, (tr, va) in enumerate(FOLDS):
    assert not set(RECORD[tr]) & set(RECORD[va])
    print(f"fold {k}: validation records {' '.join(sorted(set(RECORD[va])))}")
""")

md("## 5. Model and training (copy of notebook 23; RR branch width follows the number of RR inputs)")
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

class BeatNet(nn.Module):                            # notebook 23's cnn_rr architecture (no adversarial head)
    def __init__(self, n_rr=5, w=32, p_drop=0.3):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(1, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU(),
                                 ResBlock(w, w, 1), ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w, 1),
                                 ResBlock(2 * w, 4 * w, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.rr = nn.Sequential(nn.Linear(n_rr, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(4 * w + 32, 64), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(64, 4))
    def forward(self, x, rr, lam=0.0):
        return self.head(torch.cat([self.cnn(x.unsqueeze(1)), self.rr(rr)], 1)), None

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
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        logits, _ = model(XW_T[j].to(DEVICE), rr_t[j].to(DEVICE))
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out)

def val_macro_f1(y, P):
    return summary(np.array(CLASSES)[y], np.array(CLASSES)[P.argmax(1)])["macro_f1"]

def cfg_hash(run):
    # `base` uses notebook 23's exact key, so its cached cnn_rr_causal fits are found
    spec = {"arch": "cnn_rr", "rr": "causal", "adv": False} if run == "base" else {"arch": "cnn_rr", "rr": RUN_SPECS[run], "adv": False}
    keys = dict(spec=spec, ep=MAX_EPOCHS, pat=PATIENCE, bs=BATCH, lr=LR, wd=WEIGHT_DECAY, cw=CLASS_WEIGHT_POWER,
                adv=ADV_LAMBDA, win=(WIN_BEFORE, WIN_AFTER), loc=LOCAL_BEATS, cw_s=CAUSAL_WINDOW_S, folds=(N_FOLDS, FOLD_SEED),
                smoke=SMOKE_TRAIN_FRACTION if MODE == "smoke" else None, v=3)
    return hashlib.sha1(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:10]

def cache_file(run, seed, fold):
    name = f"{'cnn_rr_causal' if run == 'base' else 'nb26_' + run}_s{seed}_f{fold}_{cfg_hash(run)}"
    return (CACHE23 if run == "base" else CACHE26) / f"{name}.npz"

def train_one(run, seed, fold):
    tr, va = FOLDS[fold]
    if MODE == "smoke":
        tr = np.random.default_rng(seed).choice(tr, int(SMOKE_TRAIN_FRACTION * len(tr)), replace=False)
    set_seed(seed * 100 + fold)
    g = torch.Generator(device="cpu").manual_seed(seed * 100 + fold)
    rr_raw = rr_matrix(run)
    mu, sd = rr_raw[tr].mean(0), rr_raw[tr].std(0) + 1e-6                 # training folds only
    rr_t = torch.from_numpy(((rr_raw - mu) / sd).astype(np.float32))
    counts = np.bincount(Y[tr], minlength=4).astype(float)
    cw_t = torch.tensor((counts.sum() / (4 * np.maximum(counts, 1))) ** CLASS_WEIGHT_POWER, dtype=torch.float32, device=DEVICE)
    model = BeatNet(n_rr=rr_raw.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    y_t = torch.from_numpy(Y)
    best, best_state, best_ep, wait, hist = -1, None, -1, 0, []
    steps = int(np.ceil(len(tr) / BATCH))
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        tot = 0.0
        for b in range(steps):
            j = perm[b * BATCH:(b + 1) * BATCH]
            logits, _ = model(augment(XW_T[j], g).to(DEVICE), rr_t[j].to(DEVICE))
            loss = F_.cross_entropy(logits, y_t[j].to(DEVICE), weight=cw_t)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        f1 = val_macro_f1(Y[va], predict(model, va, rr_t))
        hist.append((ep, tot / steps, f1))
        if f1 > best + 1e-4:
            best, best_ep, wait = f1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    r = dict(oof=predict(model, va, rr_t), ds2=predict(model, TEST_IDX, rr_t), best_ep=best_ep, best_val_f1=best, hist=np.array(hist))
    return r, {"state_dict": best_state, "rr_mu": mu, "rr_sd": sd, "rr_groups": RUN_SPECS[run]}

RES, t0 = {}, time.time()
for run in RUNS:
    for seed in SEEDS:
        for fold in range(N_FOLDS):
            f = cache_file(run, seed, fold)
            if f.exists():
                RES[(run, seed, fold)] = dict(np.load(f)); continue
            t = time.time()
            r, weights = train_one(run, seed, fold)
            np.savez(f, **r); torch.save(weights, f.with_suffix(".pt"))      # weights kept for later reuse
            RES[(run, seed, fold)] = r
            print(f"{run:7s} seed {seed} fold {fold}: best epoch {int(r['best_ep']):2d}, val macro-F1 {float(r['best_val_f1']):.3f} "
                  f"({time.time() - t:.0f} s, total {(time.time() - t0) / 60:.1f} min)")
print("all fits done; base loaded from notebook 23 cache:", all(cache_file("base", s, f).exists() for s in SEEDS for f in range(N_FOLDS)))
""")

md(r"""
## 6. Choice on DS1 only (DS2 not used)

For every run: seed-averaged out-of-fold (OOF) probabilities on DS1 → τ that maximises DS1 S-F1 → DS1 S-F1, V-F1, S false alarms. Then the rule from the top picks one run + rule. The choice is saved **before** any DS2 score is computed.
""")
code(r"""
def lab(a):
    return np.array(CLASSES)[a]

def oof_probs(run):
    P = np.zeros((len(Y), 4), np.float32)
    out = []
    for seed in SEEDS:
        for fold, (_, va) in enumerate(FOLDS):
            P[va] = RES[(run, seed, fold)]["oof"]
        out.append(P[TRAIN_IDX].copy())
    return np.mean(out, 0)

def ds2_probs(run):
    return np.mean([RES[(run, s, f)]["ds2"] for s in SEEDS for f in range(N_FOLDS)], 0)

def decide(P, tau=None):
    if tau is None:
        return P.argmax(1)
    Q = P.copy(); Q[:, S] = -1
    pred = Q.argmax(1); pred[P[:, S] >= tau] = S
    return pred

YD1 = lab(Y[TRAIN_IDX])
OOF = {run: oof_probs(run) for run in RUNS}
TAU, sel, curves = {}, [], {}
for run in RUNS:
    curves[run] = np.array([summary(YD1, lab(decide(OOF[run], t)))["f1_S"] for t in TAU_GRID])
    TAU[run] = float(TAU_GRID[int(np.argmax(curves[run]))])
    for rule in RULES:
        tau = TAU[run] if rule == "tauS" else None
        pred = lab(decide(OOF[run], tau)); s = summary(YD1, pred)
        sel.append({"run": run, "rule": rule, "tau": tau, "DS1_S_F1": s["f1_S"], "DS1_V_F1": s["f1_V"], "DS1_macro_F1": s["macro_f1"],
                    "DS1_S_found": int(((YD1 == "S") & (pred == "S")).sum()), "DS1_S_false_alarms": int(((YD1 != "S") & (pred == "S")).sum())})
SEL = pd.DataFrame(sel)
v_base = SEL[(SEL["run"] == "base") & (SEL["rule"] == "argmax")]["DS1_V_F1"].iloc[0]
SEL["V_guard_ok"] = SEL["DS1_V_F1"] >= v_base - V_GUARD
ok = SEL[SEL["V_guard_ok"]]
best = ok["DS1_S_F1"].max()
CHOSEN = ok[ok["DS1_S_F1"] >= best - TIE].iloc[0]           # first = simplest (table order)
SEL["chosen"] = (SEL["run"] == CHOSEN["run"]) & (SEL["rule"] == CHOSEN["rule"])
SEL.to_csv(RUN_DIR / "26_ds1_selection.csv", index=False)
display(SEL.round(3))
CHOICE = {"run": CHOSEN["run"], "rule": CHOSEN["rule"], "tau": CHOSEN["tau"], "DS1_S_F1": float(CHOSEN["DS1_S_F1"]),
          "rule_text": f"max DS1 OOF S-F1, V-F1 >= base - {V_GUARD}, ties <= {TIE} -> simpler", "made_before_DS2": True}
json.dump(CHOICE, open(RUN_DIR / "26_choice_DS1.json", "w"), indent=2, default=float)
print("CHOSEN ON DS1:", CHOICE)

fig, ax = plt.subplots(figsize=(6, 3))
for run in RUNS:
    ax.plot(TAU_GRID, curves[run], label=f"{run} (τ={TAU[run]:.2f})")
ax.set_xlabel("τ (call S if P(S) ≥ τ)"); ax.set_ylabel("DS1 OOF S-F1"); ax.legend(fontsize=7, frameon=False); ax.grid(alpha=0.3)
plt.tight_layout(); fig.savefig(RUN_DIR / "26_ds1_tau_curves.png", dpi=200); plt.show()
""")

md(r"""
## 7. DS2 (test set, scored once)

`S_false_alarms` = non-S beats called S. The last columns are the false alarms on the five problem records.
""")
code(r"""
REC_T, YT = RECORD[TEST_IDX], lab(Y[TEST_IDX])
PENS = {run: ds2_probs(run) for run in RUNS}
PRED = {(run, rule): lab(decide(PENS[run], TAU[run] if rule == "tauS" else None)) for run in RUNS for rule in RULES}
COUNTS26 = {k: pt.counts_from_preds(pd.DataFrame({"record": REC_T, "label": YT, "pred": p})) for k, p in PRED.items()}
NO232 = np.array([r != "232" for r in pt.DS2])
rows = []
for (run, rule), C in COUNTS26.items():
    full, wo = pt.pooled(C), pt.pooled(C, NO232)
    fa = C[:, pt.CI_["S"], pt.FP]
    rows.append({"run": run, "rule": rule, "chosen_on_DS1": (run, rule) == (CHOICE["run"], CHOICE["rule"]),
                 "S_found": full["S_found"], "S_false_alarms": full["S_false_alarms"], "S_Se": full["S_Se"], "S_+P": full["S_+P"],
                 "S_F1": full["S_F1"], "S_F1_without_232": wo["S_F1"], "V_F1": full["V_F1"], "macro_F1": full["macro_F1"],
                 **{f"FA_{r}": int(fa[pt.DS2.index(r)]) for r in PROBLEM_RECORDS}})
DS2M = pd.DataFrame(rows)
def row_of(df, run, rule):
    return df[(df["run"] == run) & (df["rule"] == rule)].iloc[0]
DS2M.to_csv(RUN_DIR / "26_ds2_metrics.csv", index=False)
display(DS2M.round(3))

# check: `base` must reproduce notebook 23 cnn_rr_causal (argmax), when loaded from the same cache
f23 = REPO_ROOT / "results/2026-12-15_dl_ds1_ds2_23/23_ds2_metrics.csv"
if MODE == "full" and f23.exists():
    r23 = pd.read_csv(f23); r23 = r23[(r23["run"] == "cnn_rr_causal") & (r23["rule"] == "argmax") & (r23["variant"] == "seed ensemble")].iloc[0]
    b = row_of(DS2M, "base", "argmax")
    same = np.isclose(b["S_F1"], r23["S_F1"], atol=1e-6) and np.isclose(b["V_F1"], r23["V_F1"], atol=1e-6)
    print(("PASS" if same else "NOTE") + f": base S-F1 {b['S_F1']:.4f} vs notebook 23 {r23['S_F1']:.4f}"
          + ("" if same else " (base was retrained here, not loaded: small differences are expected)"))

# per-beat predictions, notebook 23 format: input of notebook 25
PRED_DS2 = pd.concat([pd.DataFrame({"method": f"nb26_{run}", "step": rule, "labels": "label", "record": REC_T,
                                    "sample": SAMPLE[TEST_IDX], "label": YT, "pred": p}) for (run, rule), p in PRED.items()], ignore_index=True)
PRED_DS2.to_parquet(RUN_DIR / "26_predictions_DS2.parquet", index=False)
print("saved", RUN_DIR / "26_predictions_DS2.parquet")
print("Confusion, chosen model:"); display(confusion(YT, PRED[(CHOICE["run"], CHOICE["rule"])]))
""")

md("### Figure: false S alarms per DS2 record, base vs chosen")
code(r"""
kb, kc = ("base", "argmax"), (CHOICE["run"], CHOICE["rule"])
fa_b, fa_c = COUNTS26[kb][:, S, pt.FP], COUNTS26[kc][:, S, pt.FP]
show = [i for i in np.argsort(-fa_b) if max(fa_b[i], fa_c[i]) >= 10]
x = np.arange(len(show))
fig, ax = plt.subplots(figsize=(max(5, 0.6 * len(show) + 2), 3.2))
ax.bar(x - 0.2, fa_b[show], 0.4, color="#9c9c9c", label=f"base argmax (total {fa_b.sum():,})")
ax.bar(x + 0.2, fa_c[show], 0.4, color="#257de0", label=f"chosen: {kc[0]} {kc[1]} (total {fa_c.sum():,})")
ax.set_xticks(x, [pt.DS2[i] for i in show]); ax.set_xlabel("DS2 record"); ax.set_ylabel("false S alarms")
ax.legend(fontsize=8, frameon=False); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); fig.savefig(RUN_DIR / "26_false_alarms_by_record.png", dpi=200); plt.show()
""")

md(r"""
## 8. Paired tests vs the notebook 25 baselines

Same tests as notebook 25 (`src/paired_tests.py`): Wilcoxon on per-record S-F1 (main p-value, each record one vote), paired record-bootstrap 95% CI of Δ pooled S-F1, permutation p, drop-one-record check, Holm within each family.

* **Main family**: chosen model vs base CNN, Saenz-Cogollo / Mondéjar / Zhang strict (notebook 24) and XGBoost (notebook 15).
* **Ablation family** (exploratory): every other run + rule vs base.
""")
code(r"""
RESULTS_BASES = [b for b in dict.fromkeys([cfg.DATA_DIR / "results", cfg.RESULTS_DIR]) if b.exists()]
def newest(pattern):
    hits = [p for b in RESULTS_BASES for p in b.glob(pattern) if not any(t in p.parent.name for t in ("_quick", "_smoke"))]
    return sorted(hits, key=lambda p: p.parent.name)[-1] if hits else None

BASELINES = {"Ours · CNN + causal RR (base)": COUNTS26[kb]}
f24 = newest("*_reproduce_strict_24*/24_predictions_DS2.parquet")
if f24 is not None:
    P24 = pd.read_parquet(f24); P24 = P24[(P24["labels"] == "label") & (P24["step"] == "strict")]
    for meth, name in [("Saenz", "Saenz-Cogollo 2020 · strict"), ("Mondejar", "Mondéjar 2019 · strict"), ("Zhang", "Zhang 2021 · strict")]:
        BASELINES[name] = pt.counts_from_preds(P24[P24["method"] == meth])
    print("notebook 24:", f24)
f15 = newest("*_ds1_ds2_15*/15_per_record_primary.csv")
if f15 is not None:
    BASELINES["Ours · XGBoost"] = pt.counts_from_nb15(pd.read_csv(f15)); print("notebook 15:", f15)

CHOSEN_NAME = f"Ours · CNN + {kc[0]} RR ({kc[1]})"
tester = pt.PairedTester(len(pt.DS2))
SUBSETS = {"full DS2": np.ones(len(pt.DS2), bool), "without 232": NO232}
rows = []
for sub, mask in SUBSETS.items():
    for name, C in BASELINES.items():
        if kc != kb or name != "Ours · CNN + causal RR (base)":
            rows += [{"family": "chosen vs baselines", "subset": sub, **r} for r in tester.test(COUNTS26[kc], C, mask, CHOSEN_NAME, name)]
    for k, C in COUNTS26.items():
        if k != kb:
            rows += [{"family": "ablation vs base", "subset": sub, **r} for r in tester.test(C, COUNTS26[kb], mask, f"{k[0]} ({k[1]})", "base (argmax)")]
TESTS = pt.add_holm(pd.DataFrame(rows))
TESTS.to_csv(RUN_DIR / "26_paired_tests.csv", index=False)

# self-check: a method against itself -> Δ = 0, p = 1
r0 = tester.test(COUNTS26[kb], COUNTS26[kb], SUBSETS["full DS2"])[0]
assert r0["delta"] == 0 and r0["p_wilcoxon"] == 1 and r0["p_perm"] == 1
cols = ["A", "B", "A_value", "B_value", "delta", "ci_low", "ci_high", "records_A_better", "records_B_better", "p_wilcoxon_holm", "rests_on_one_record"]
for fam in ("chosen vs baselines", "ablation vs base"):
    for sub in SUBSETS:
        print(f"\n=== {fam} | {sub} | S-F1 ===")
        display(TESTS[(TESTS["family"] == fam) & (TESTS["subset"] == sub) & (TESTS["metric"] == "S_F1")][cols].round(3))

POOL = pd.DataFrame([{"method": n, **{k: v for k, v in pt.pooled(C).items() if k in ("S_found", "S_false_alarms", "S_F1", "V_F1", "macro_F1")},
                      "S_F1_without_232": pt.pooled(C, NO232)["S_F1"]} for n, C in {CHOSEN_NAME: COUNTS26[kc], **BASELINES}.items()])
display(POOL.round(3))
""")

md("## 9. Summary (auto-generated) and save")
code(r"""
def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"
c, b = row_of(DS2M, *kc), row_of(DS2M, "base", "argmax")
L = [f"# Notebook 26 ({MODE}), {date.today().isoformat()}: fewer false S alarms", "",
     f"Chosen on DS1 only: **{kc[0]} / {kc[1]}**" + (f" (τ = {CHOICE['tau']:.2f})" if kc[1] == "tauS" else "") +
     f", DS1 OOF S-F1 {CHOICE['DS1_S_F1']:.3f}.", "",
     f"DS2: S-F1 {b['S_F1']:.3f} → {c['S_F1']:.3f}; false S alarms {b['S_false_alarms']:,} → {c['S_false_alarms']:,}; "
     f"S found {b['S_found']:,} → {c['S_found']:,} of 1,837; without 232 {b['S_F1_without_232']:.3f} → {c['S_F1_without_232']:.3f}; "
     f"V-F1 {b['V_F1']:.3f} → {c['V_F1']:.3f}.", "",
     "| Run | Rule | S found | False S alarms | S-F1 | without 232 | V-F1 | " + " | ".join(f"FA {r}" for r in PROBLEM_RECORDS) + " |",
     "|---|---|---|---|---|---|---|" + "---|" * len(PROBLEM_RECORDS)]
for _, r in DS2M.iterrows():
    L.append(f"| {r['run']}{' (chosen)' if r['chosen_on_DS1'] else ''} | {r['rule']} | {r['S_found']} | {r['S_false_alarms']} | {r['S_F1']:.3f} | "
             f"{r['S_F1_without_232']:.3f} | {r['V_F1']:.3f} | " + " | ".join(str(r[f'FA_{x}']) for x in PROBLEM_RECORDS) + " |")
L += ["", "## Chosen vs baselines: Δ pooled S-F1 [95% CI], records better (chosen/other), Wilcoxon p (Holm)", "",
      "| Baseline | full DS2 | records | p | without 232 | records | p |", "|---|---|---|---|---|---|---|"]
t = TESTS[(TESTS["family"] == "chosen vs baselines") & (TESTS["metric"] == "S_F1")]
for name, g in t.groupby("B", sort=False):
    f, w = g[g["subset"] == "full DS2"].iloc[0], g[g["subset"] == "without 232"].iloc[0]
    L.append(f"| {name} | {f['delta']:+.3f} [{f['ci_low']:+.2f}, {f['ci_high']:+.2f}] | {f['records_A_better']}/{f['records_B_better']} | "
             f"{fmt_p(f['p_wilcoxon_holm'])} | {w['delta']:+.3f} [{w['ci_low']:+.2f}, {w['ci_high']:+.2f}] | "
             f"{w['records_A_better']}/{w['records_B_better']} | {fmt_p(w['p_wilcoxon_holm'])} |")
TEXT = "\n".join(L)
(RUN_DIR / "SUMMARY.md").write_text(TEXT + "\n"); print(TEXT)
json.dump({"notebook": "26_reduce_s_false_alarms", "mode": MODE, "date": date.today().isoformat(), "runs": RUNS, "rr_groups": RUN_SPECS,
           "seeds": SEEDS, "tau_S_from_DS1_OOF": TAU, "choice": CHOICE, "nb25_method": f"nb26_{kc[0]}", "nb25_step": kc[1],
           "base_from_nb23_cache": all(cache_file("base", s, f).exists() for s in SEEDS for f in range(N_FOLDS))},
          open(RUN_DIR / "26_run_summary.json", "w"), indent=2, default=float)
print("\nsaved to", RUN_DIR)
""")

md(r"""
## 10. How to read the result

* **Main number** = the chosen row. It was picked on DS1 only, so it is a fair, deployable result. Other rows are ablations: do not pick the best DS2 row afterwards (that would be selecting on the test set).
* **Did it work?** Look at `S_false_alarms` (should fall clearly below base's) while `S_found` stays close. Then the Wilcoxon p vs base: below 0.05 means it wins on most records, not just one.
* **Record 232.** If the gain sits only in 232 (see "without 232"), say so; it is one patient.
* **Next step.** Add the result to notebook 25: it picks up `26_predictions_DS2.parquet` automatically.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []},
                  "accelerator": "GPU"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "26_reduce_s_false_alarms.ipynb"
nbf.write(nb, out)
print("wrote", out)
