"""Builds notebooks/25_per_record_significance.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 25 — Per-record results and paired significance tests (DS2)

**Question.** Notebook 24's 95% CIs are wide (S-F1 [0.07, 0.82]), because record 232 holds 1,382 of the 1,837 DS2 S beats. So is a difference between two methods (or between the original and the strict protocol) **real**, or could it be luck in which records were in DS2?

**What this notebook does** (no training, a few minutes on CPU):

1. **Per-record table**: S Se, +P, F1 and S false alarms for every method on each of the 22 DS2 records, plus V-F1, F-F1, macro-F1.
2. **Record influence**: pooled S-F1 after dropping each record in turn (how much of each score is record 232?).
3. **Paired tests** on the *same* DS2 records, for S-F1 (primary), V-F1 and macro-F1, on the full DS2 and without 232:
   * **Protocol effect**: original vs strict, for each reproduced method.
   * **Methods under the strict protocol**: every pair.

**Why these tests** (short):

| Test | Unit | Answers | Use it for |
|---|---|---|---|
| Paired **record bootstrap** | record | 95% CI of the difference in *pooled* F1 (the number in the tables) | effect size + CI |
| **Wilcoxon signed-rank** on per-record F1 | record | does one method win on *most* records? Each record counts once, so 232 cannot dominate | **main p-value** |
| Paired **permutation** of pooled F1 (swap the two methods' results within each record at random) | record | does the *pooled* difference survive if a few records had gone the other way? | robustness: almost never significant here, because swapping record 232 alone reverses most pooled differences |
| Drop-one-record check | record | does Δ keep its sign when any single record is removed? | flags results that rest on one record |
| ~~McNemar on beats~~ | beat | not used: beats from one patient are not independent, so p-values come out far too small | — |

**Multiple comparisons**: Holm correction within each family (one family = one comparison set × one metric × full / without 232).

**Inputs** (made by earlier notebooks; this one only reads them):

* `24_predictions_DS2.parquet` from notebook 24 (re-run it once if your results folder does not have this file: everything is cached on Drive, so it takes about 10–20 min).
* `23_predictions_DS2.parquet` from notebook 23 (same: cached, a few minutes).
* `15_per_record_primary.csv` from notebook 15 (already in the repo; the per-record counts are recovered exactly from it).
* `26_predictions_DS2.parquet` from notebook 26 (optional): our CNN with the false-alarm fix it chose on DS1. If found, it joins the strict-protocol tests.

de Chazal 2004 is shown in the tables but **left out of every test**: our reproduction failed (S Se 4.5% vs 75.9% reported), so it supports no claim.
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
    os.environ.setdefault("ECG_DATA_DIR", "/content/drive/MyDrive/mitbih_data")   # notebooks 23/24 save results here on Colab
    repo = Path("/content/mit-bih-ecg-class-imbalance")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    os.chdir(repo / "notebooks")

REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))
print("Repo:", REPO_ROOT, "| Colab:", IN_COLAB)
""")

md("""
## 1. Settings

Leave the file paths as `None` to use the newest full run found in `results/` (repo) or `<ECG_DATA_DIR>/results/` (Drive). Set a path to pin one run.
""")
code(r"""
# ===================== USER SETTINGS =====================
PRED24_FILE = None            # e.g. Path("/content/drive/MyDrive/mitbih_data/results/2026-12-17_reproduce_strict_24/24_predictions_DS2.parquet")
PRED23_FILE = None            # notebook 23 predictions (cnn_rr_causal is used)
PERREC15_FILE = None          # notebook 15 per-record table (XGBoost)
PRED26_FILE = None            # notebook 26 predictions (the run + rule it chose on DS1 is used); left out if not found
NB23_RUN, NB23_RULE = "cnn_rr_causal", "argmax"      # our deployable CNN (strict protocol)
N_BOOT = 10_000               # paired record bootstrap resamples
N_PERM = 20_000               # paired permutation (sign-flip) resamples
SEED = 20261217
ALLOW_NON_FULL = os.environ.get("NB25_ALLOW_NON_FULL", "0") == "1"   # True: also accept quick/smoke runs (code check only)
# =========================================================

import json, warnings
from datetime import date
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from src import config as cfg

try:
    display
except NameError:
    display = print
warnings.filterwarnings("ignore", category=RuntimeWarning)

CLASSES = cfg.CLASSES                               # N, S, V, F
CI_ = {c: i for i, c in enumerate(CLASSES)}
DS2 = [str(r) for r in cfg.DS2]
R = len(DS2)
TP, FP, FN = 0, 1, 2

RESULTS_BASES = [b for b in dict.fromkeys([cfg.DATA_DIR / "results", cfg.RESULTS_DIR]) if b.exists()]
RUN_DIR = (cfg.DATA_DIR / "results" if IN_COLAB else cfg.RESULTS_DIR) / f"{date.today().isoformat()}_significance_25"
RUN_DIR.mkdir(parents=True, exist_ok=True)
print("searching:", [str(b) for b in RESULTS_BASES], "| saving to:", RUN_DIR)

def newest(pattern):
    # newest matching file; quick/smoke runs only if ALLOW_NON_FULL
    hits = [p for b in RESULTS_BASES for p in b.glob(pattern)
            if ALLOW_NON_FULL or not any(t in p.parent.name for t in ("_quick", "_smoke"))]
    return sorted(hits, key=lambda p: p.parent.name)[-1] if hits else None
""")

md("""
## 2. Load predictions → per-record confusion counts

Everything below works on one array per method: for each DS2 record and class (N, S, V, F), the counts **TP, FP, FN** (one class vs the rest). Pooled F1 = 2·TP / (2·TP + FP + FN) after summing the records, exactly as in the papers' tables. A predicted class outside N/S/V/F (Saenz can say Q) is an FN for the true class and an FP for none.
""")
code(r"""
def counts_from_preds(df):
    # df: record, label, pred (one method) -> array (22 records, 4 classes, [TP, FP, FN])
    C = np.zeros((R, len(CLASSES), 3), np.int64)
    rec_i = df["record"].astype(str).map({r: i for i, r in enumerate(DS2)})
    assert rec_i.notna().all(), "predictions contain a record outside DS2"
    rec_i = rec_i.to_numpy(int); y = df["label"].astype(str).to_numpy(); p = df["pred"].astype(str).to_numpy()
    for c, k in CI_.items():
        yt, yp = y == c, p == c
        C[:, k, TP] = np.bincount(rec_i[yt & yp], minlength=R)
        C[:, k, FP] = np.bincount(rec_i[~yt & yp], minlength=R)
        C[:, k, FN] = np.bincount(rec_i[yt & ~yp], minlength=R)
    return C

def counts_from_nb15(per_rec):
    # recover TP from F1 = 2TP / (TP + n + FP)  ->  TP = F1 (n + FP) / (2 - F1); exact for integers
    pr = per_rec.assign(record=per_rec["record"].astype(str)).set_index("record").loc[DS2]
    C = np.zeros((R, len(CLASSES), 3), np.int64)
    for c, k in CI_.items():
        n, fp, f1 = pr[f"{c}_n"].to_numpy(float), pr[f"{c}_false_alarms"].to_numpy(float), pr[f"{c}_F1"].to_numpy(float)
        tp = np.where(n > 0, np.rint(np.nan_to_num(f1) * (n + fp) / (2 - np.nan_to_num(f1))), 0)
        C[:, k, TP], C[:, k, FP], C[:, k, FN] = tp, fp, n - tp
        back = np.where(n > 0, 2 * tp / np.maximum(tp + n + fp, 1), np.nan)
        assert np.allclose(back[n > 0], f1[n > 0], atol=1e-9), f"nb15 {c}: counts not recovered exactly"
    return C

COUNTS, SOURCE = {}, {}       # display name -> (22, 4, 3) array; display name -> where it came from

# ---- notebook 24: published methods, original and strict (AAMI labels for every row) ----
f24 = Path(PRED24_FILE) if PRED24_FILE else newest("*_reproduce_strict_24*/24_predictions_DS2.parquet")
assert f24 is not None and f24.exists(), ("24_predictions_DS2.parquet not found. Re-run notebook 24 once (cached on Drive) "
                                          "or set PRED24_FILE.")
P24 = pd.read_parquet(f24)
P24 = P24[P24["labels"] == "label"]
NAME24 = {"deChazal": "de Chazal 2004", "Mondejar": "Mondéjar 2019", "Saenz": "Saenz-Cogollo 2020", "Zhang": "Zhang 2021"}
for (meth, step), g in P24.groupby(["method", "step"], sort=False):
    if step in ("original", "strict"):
        name = f"{NAME24[meth]} · {step}"
        COUNTS[name], SOURCE[name] = counts_from_preds(g), f"nb24 {f24.parent.name}"
print("notebook 24:", f24)

# ---- notebook 23: our CNN + causal RR ----
f23 = Path(PRED23_FILE) if PRED23_FILE else newest("*_dl_ds1_ds2_23*/23_predictions_DS2.parquet")
if f23 is not None and f23.exists():
    P23 = pd.read_parquet(f23)
    g = P23[(P23["method"] == NB23_RUN) & (P23["step"] == NB23_RULE)]
    assert len(g), f"{NB23_RUN}/{NB23_RULE} not in {f23}"
    COUNTS["Ours · CNN + causal RR"], SOURCE["Ours · CNN + causal RR"] = counts_from_preds(g), f"nb23 {f23.parent.name}"
    print("notebook 23:", f23)
else:
    print("WARNING: 23_predictions_DS2.parquet not found -> our CNN is left out. Re-run notebook 23 once (cached).")

# ---- notebook 26: our CNN with the fix chosen on DS1 (fewer false S alarms) ----
f26 = Path(PRED26_FILE) if PRED26_FILE else newest("*_reduce_s_false_alarms_26*/26_predictions_DS2.parquet")
if f26 is not None and f26.exists():
    ch = json.load(open(f26.parent / "26_run_summary.json"))
    P26 = pd.read_parquet(f26)
    g = P26[(P26["method"] == ch["nb25_method"]) & (P26["step"] == ch["nb25_step"])]
    assert len(g), f"{ch['nb25_method']}/{ch['nb25_step']} not in {f26}"
    NAME26 = f"Ours · CNN + {ch['choice']['run']} RR ({ch['choice']['rule']})"
    if ch["choice"]["run"] != "base" or ch["choice"]["rule"] != "argmax":       # base argmax = notebook 23 row already
        COUNTS[NAME26], SOURCE[NAME26] = counts_from_preds(g), f"nb26 {f26.parent.name}"
    print("notebook 26:", f26, "->", ch["nb25_method"], ch["nb25_step"])
else:
    print("notebook 26 predictions not found -> left out (run notebook 26 to add them).")

# ---- notebook 15: our XGBoost ----
f15 = Path(PERREC15_FILE) if PERREC15_FILE else newest("*_ds1_ds2_15*/15_per_record_primary.csv")
if f15 is not None and f15.exists():
    COUNTS["Ours · XGBoost"], SOURCE["Ours · XGBoost"] = counts_from_nb15(pd.read_csv(f15)), f"nb15 {f15.parent.name}"
    print("notebook 15:", f15)
else:
    print("WARNING: 15_per_record_primary.csv not found -> XGBoost is left out.")

METHODS = list(COUNTS)
EXCLUDED = [m for m in METHODS if m.startswith("de Chazal")]          # failed reproduction: tables only
print("\nmethods:", METHODS, "\nleft out of tests:", EXCLUDED)
""")

md("""
## 3. Metrics from counts, and a check against the earlier notebooks

The pooled numbers recomputed here must equal the ones notebooks 24, 23 and 15 reported. If a check fails, the wrong file was loaded.
""")
code(r"""
def f1_from(S):
    # S: (..., 4, 3) summed counts -> F1 per class (NaN if the class has no true beats)
    tp, fp, fn = S[..., TP].astype(float), S[..., FP], S[..., FN]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)

def metrics_from(S):
    f = f1_from(S)
    return {"S_F1": f[..., 1], "V_F1": f[..., 2], "F_F1": f[..., 3], "N_F1": f[..., 0], "macro_F1": np.nanmean(f, -1)}

def pooled(C, mask=None):
    S = C[mask].sum(0) if mask is not None else C.sum(0)
    tp, fp, fn = S[:, TP].astype(float), S[:, FP], S[:, FN]
    out = {f"{c}_Se": 100 * tp[k] / (tp[k] + fn[k]) if tp[k] + fn[k] else np.nan for c, k in CI_.items()}
    out.update({f"{c}_+P": 100 * tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else np.nan for c, k in CI_.items()})
    out.update({k: float(v) for k, v in metrics_from(S).items()})
    return out

NO232 = np.array([r != "232" for r in DS2])
POOLED = pd.DataFrame([{"method": m, "source": SOURCE[m], "beats": int(COUNTS[m][:, :, [TP, FN]].sum()),
                        **{k: v for k, v in pooled(COUNTS[m]).items()},
                        **{f"no232_{k}": v for k, v in pooled(COUNTS[m], NO232).items()}} for m in METHODS])
show = ["method", "beats", "S_Se", "S_+P", "S_F1", "no232_S_F1", "V_F1", "F_F1", "macro_F1", "no232_macro_F1"]
display(POOLED[show].round(3))

# ---- checks against the source notebooks ----
checks = []
a24 = f24.parent / "24_all_steps.csv"
if a24.exists():
    A = pd.read_csv(a24); A = A[A["labels"] == "label"]
    for _, r in A[A["step"].isin(["original", "strict"])].iterrows():
        m = f"{NAME24[r['method']]} · {r['step']}"
        q = POOLED.set_index("method").loc[m]
        for k in ("S_F1", "V_F1", "macro_F1", "no232_S_F1"):
            checks.append((m, k, r[k], q[k]))
if f23 is not None and f23.exists() and (f23.parent / "23_ds2_metrics.csv").exists():
    D23 = pd.read_csv(f23.parent / "23_ds2_metrics.csv")
    q = POOLED.set_index("method").loc["Ours · CNN + causal RR"]
    for var, pre in (("seed ensemble", ""), ("without 232", "no232_")):
        r = D23[(D23["run"] == NB23_RUN) & (D23["rule"] == NB23_RULE) & (D23["variant"] == var)].iloc[0]
        for k in ("S_F1", "V_F1"):
            checks.append(("Ours · CNN + causal RR", pre + k, r[k], q[pre + k]))
if "Ours · XGBoost" in COUNTS and (f15.parent / "15_ds2_metrics.csv").exists():
    D15 = pd.read_csv(f15.parent / "15_ds2_metrics.csv")
    r = D15[(D15["model"] == "M3_XGB") & (D15["features"] == "raw")].iloc[0]
    q = POOLED.set_index("method").loc["Ours · XGBoost"]
    for k in ("S_F1", "V_F1", "F_F1", "macro_F1"):
        checks.append(("Ours · XGBoost", k, r[k], q[k]))
CHK = pd.DataFrame(checks, columns=["method", "metric", "reported", "recomputed"])
CHK["ok"] = np.isclose(CHK["reported"], CHK["recomputed"], atol=1e-6, equal_nan=True)
display(CHK.round(4))
assert CHK["ok"].all(), "Recomputed metrics differ from the source notebook: check which result files were loaded."
print(f"PASS: {len(CHK)} pooled numbers match the source notebooks.")
""")

md("""
## 4. Per-record table

One row per DS2 record (sorted by number of S beats). `S_FA` = S false alarms (non-S beats called S). Records with no S beats have no S-F1, but their false alarms still lower the pooled S +P, so they are listed too.
""")
code(r"""
nS = COUNTS[METHODS[0]][:, CI_["S"], [TP, FN]].sum(1)
for m in METHODS:                         # every method scores (nearly) the same beats
    d = np.abs(COUNTS[m][:, CI_["S"], [TP, FN]].sum(1) - nS)
    assert d.max() <= 5, f"{m}: S beat count per record differs from {METHODS[0]} by {d.max()}"

rows = []
for m in METHODS:
    C = COUNTS[m]
    f = f1_from(C)
    for i, r in enumerate(DS2):
        tp, fp, fn = C[i, CI_["S"]]
        rows.append({"record": r, "method": m, "beats": int(C[i, :, [TP, FN]].sum()),
                     "S_n": int(tp + fn), "S_TP": int(tp), "S_FA": int(fp),
                     "S_Se": 100 * tp / (tp + fn) if tp + fn else np.nan,
                     "S_+P": 100 * tp / (tp + fp) if tp + fp else np.nan,
                     "S_F1": f[i, 1], "V_n": int(C[i, 2, [TP, FN]].sum()), "V_F1": f[i, 2],
                     "F_n": int(C[i, 3, [TP, FN]].sum()), "F_F1": f[i, 3], "macro_F1": np.nanmean(f[i])})
PER_REC = pd.DataFrame(rows)
PER_REC.to_csv(RUN_DIR / "25_per_record_long.csv", index=False)

order = [DS2[i] for i in np.argsort(-nS, kind="stable")]
def wide(col):
    w = PER_REC.pivot(index="record", columns="method", values=col).loc[order, METHODS]
    w.insert(0, "S beats", [int(nS[DS2.index(r)]) for r in order])
    return w
W_SF1, W_FA = wide("S_F1"), wide("S_FA")
W_SF1.to_csv(RUN_DIR / "25_per_record_S_F1.csv"); W_FA.to_csv(RUN_DIR / "25_per_record_S_false_alarms.csv")
wide("V_F1").to_csv(RUN_DIR / "25_per_record_V_F1.csv"); wide("macro_F1").to_csv(RUN_DIR / "25_per_record_macro_F1.csv")
print("S-F1 per record (NaN = record has no S beats):"); display(W_SF1.round(2))
print("S false alarms per record:"); display(W_FA)
print(f"Records with any S beat: {(nS > 0).sum()} of {R}; with >= 10 S beats: {(nS >= 10).sum()}. "
      f"Record 232: {nS[DS2.index('232')]} of {nS.sum()} S beats ({100 * nS[DS2.index('232')] / nS.sum():.0f}%).")
""")

md("### Figure: per-record S-F1 (records with at least one S beat)")
code(r"""
W = W_SF1[W_SF1["S beats"] > 0]
M = W[METHODS].to_numpy(float)
fig, ax = plt.subplots(figsize=(1.0 * len(METHODS) + 2.5, 0.38 * len(W) + 1.8))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if np.isfinite(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.6 else "#191919")
ax.set_xticks(range(len(METHODS)), [m.replace(" · ", "\n") for m in METHODS], fontsize=7, rotation=0)
ax.set_yticks(range(len(W)), [f"{r}  (n={n})" for r, n in zip(W.index, W["S beats"])], fontsize=8)
ax.set_title("S-F1 per DS2 record (n = S beats); de Chazal: failed reproduction, not used in tests", fontsize=9)
fig.colorbar(im, ax=ax, fraction=0.03, label="S-F1")
plt.tight_layout(); fig.savefig(RUN_DIR / "25_per_record_S_F1.png", dpi=200); plt.show()
""")

md("""
## 5. Record influence: pooled S-F1 after dropping one record

Grey dots: S-F1 with one record (not 232) removed. Orange: 232 removed. Black bar: full DS2. If the orange dot sits far from the grey cloud, the method's headline S-F1 is mostly record 232.
""")
code(r"""
LORO = []
for m in METHODS:
    for i, r in enumerate(DS2):
        keep = np.arange(R) != i
        LORO.append({"method": m, "dropped": r, "S_F1": float(metrics_from(COUNTS[m][keep].sum(0))["S_F1"])})
LORO = pd.DataFrame(LORO)
LORO.to_csv(RUN_DIR / "25_leave_one_record_out_S_F1.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 0.45 * len(METHODS) + 1.2))
for j, m in enumerate(METHODS[::-1]):
    g = LORO[LORO["method"] == m]
    o = g[g["dropped"] != "232"]
    ax.scatter(o["S_F1"], np.full(len(o), j) + np.random.default_rng(j).uniform(-0.12, 0.12, len(o)), s=12, color="#9c9c9c", zorder=2)
    ax.scatter(g.loc[g["dropped"] == "232", "S_F1"], [j], s=60, color="#f47230", zorder=3, label="232 dropped" if j == 0 else None)
    ax.plot([POOLED.set_index("method").loc[m, "S_F1"]] * 2, [j - 0.3, j + 0.3], color="#191919", lw=2, zorder=4,
            label="full DS2" if j == 0 else None)
ax.set_yticks(range(len(METHODS)), METHODS[::-1], fontsize=8)
ax.set_xlim(0, 1); ax.set_xlabel("pooled S-F1"); ax.grid(axis="x", alpha=0.3)
ax.legend(loc="lower right", fontsize=8, frameon=False)
ax.set_title("Pooled S-F1 with one DS2 record removed (grey = any record but 232)", fontsize=9)
plt.tight_layout(); fig.savefig(RUN_DIR / "25_leave_one_record_out.png", dpi=200); plt.show()
""")

md(r"""
## 6. Paired tests

For methods A and B on the same records, Δ = metric(A) − metric(B), pooled over the records.

* **Bootstrap 95% CI of Δ**: draw 22 records with replacement, the *same* draw for A and B, recompute both pooled metrics. A resample with no beats of the class (possible without 232) is skipped and counted.
* **Permutation p** (two-sided): under "no difference", A's and B's results on a record are interchangeable. Swap them at random per record, recompute Δ; p = share of swaps with |Δ| ≥ observed (+1 smoothing).
* **Wilcoxon signed-rank** (main test) on per-record values, records where both are defined (for S-F1: the 16 records with S beats). Records where both methods score the same (often both 0 or both 1) are dropped, as usual. The p-value is exact (all sign patterns) for ≤ 16 records, otherwise from 200,000 random sign patterns; so it is right even for very few records, where the usual normal approximation is not. Limitation: per-record S-F1 ignores S false alarms in the 6 records without S beats; those still count in the pooled numbers and the bootstrap.
* **Holm** adjusts the Wilcoxon and permutation p-values within each family.

The bootstrap and the permutation test score the pooled metric (big records weigh more); Wilcoxon gives each record one vote.

* **`rests_on_one_record`** = True if removing a single record makes Δ zero or flips its sign (`delta_min_drop1`, `delta_max_drop1` give the range). Such a Δ cannot be claimed as a method difference, only as "a difference on record X".
* **If the bootstrap CI excludes 0 but the permutation p is large**, the pooled Δ is carried by record 232: giving 232's result to the other method reverses it. Report it that way ("the pooled difference comes from record 232"), and use Wilcoxon for "which method is better on most records".
""")
code(r"""
METRICS = ["S_F1", "V_F1", "macro_F1"]
SUBSETS = {"full DS2": np.ones(R, bool), "without 232": NO232}
rng_master = np.random.default_rng(SEED)
RES_IDX = rng_master.integers(0, R, (N_BOOT, R))                       # shared by every comparison
WB = np.stack([np.bincount(row, minlength=R) for row in RES_IDX]).astype(float)   # (N_BOOT, R) record weights
FLIPS = rng_master.random((N_PERM, R)) < 0.5

def signed_rank_p(d, n_mc=200_000, seed=SEED):
    # two-sided Wilcoxon signed-rank p (zeros already removed; tied |d| get average ranks).
    # Exact over all 2^n sign patterns when n <= 16, else Monte Carlo. No scipy-version dependence.
    d = np.asarray(d, float); n = len(d)
    if n == 0:
        return 1.0
    rk = stats.rankdata(np.abs(d)); t_obs = abs(np.sum(np.sign(d) * rk))
    if n <= 16:
        signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = 1 - 2 * (np.random.default_rng(seed).random((n_mc, n)) < 0.5)
    return float(np.mean(np.abs(signs @ rk) >= t_obs - 1e-9))

def paired_test(a, b, mask):
    A, B = COUNTS[a][mask].reshape(mask.sum(), -1).astype(float), COUNTS[b][mask].reshape(mask.sum(), -1).astype(float)
    obs_a, obs_b = metrics_from(A.sum(0).reshape(4, 3)), metrics_from(B.sum(0).reshape(4, 3))
    w = WB[:, mask]
    boot_a, boot_b = metrics_from((w @ A).reshape(-1, 4, 3)), metrics_from((w @ B).reshape(-1, 4, 3))
    fl = FLIPS[:, mask].astype(float)
    D = B - A
    perm_a, perm_b = metrics_from((A.sum(0) + fl @ D).reshape(-1, 4, 3)), metrics_from((B.sum(0) - fl @ D).reshape(-1, 4, 3))
    drop_a, drop_b = metrics_from((A.sum(0) - A).reshape(-1, 4, 3)), metrics_from((B.sum(0) - B).reshape(-1, 4, 3))   # drop one record
    fa, fb = f1_from(COUNTS[a][mask]), f1_from(COUNTS[b][mask])
    rec_a = {"S_F1": fa[:, 1], "V_F1": fa[:, 2], "macro_F1": np.nanmean(fa, 1)}
    rec_b = {"S_F1": fb[:, 1], "V_F1": fb[:, 2], "macro_F1": np.nanmean(fb, 1)}
    out = []
    for k in METRICS:
        delta = float(obs_a[k] - obs_b[k])
        bd = boot_a[k] - boot_b[k]; ok = np.isfinite(bd)
        pd_ = perm_a[k] - perm_b[k]; pd_ = pd_[np.isfinite(pd_)]
        p_perm = (1 + np.sum(np.abs(pd_) >= abs(delta) - 1e-12)) / (1 + len(pd_))
        x, y = rec_a[k], rec_b[k]; both = np.isfinite(x) & np.isfinite(y); nz = both & ~np.isclose(x, y)
        p_w = signed_rank_p(x[nz] - y[nz])
        out.append({"A": a, "B": b, "metric": k, "A_value": float(obs_a[k]), "B_value": float(obs_b[k]), "delta": delta,
                    "ci_low": float(np.percentile(bd[ok], 2.5)), "ci_high": float(np.percentile(bd[ok], 97.5)),
                    "boot_skipped": int((~ok).sum()), "p_perm": float(p_perm),
                    "delta_min_drop1": float(np.nanmin(drop_a[k] - drop_b[k])), "delta_max_drop1": float(np.nanmax(drop_a[k] - drop_b[k])),
                    "rests_on_one_record": bool(np.nanmin(np.sign(drop_a[k] - drop_b[k]) * np.sign(delta)) <= 0) if delta != 0 else True,
                    "records_A_better": int((x[both] > y[both] + 1e-12).sum()), "records_B_better": int((y[both] > x[both] + 1e-12).sum()),
                    "records_tied": int((both & ~nz).sum()), "p_wilcoxon": p_w})
    return out

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m); out[o] = adj
    return out

# ---- the two families ----
pairs_protocol = [(f"{n} · strict", f"{n} · original") for n in ("Mondéjar 2019", "Saenz-Cogollo 2020", "Zhang 2021")
                  if f"{n} · strict" in COUNTS and f"{n} · original" in COUNTS]
STRICT = [m for m in METHODS if m.endswith("· strict") and m not in EXCLUDED] + [m for m in METHODS if m.startswith("Ours")]
pairs_methods = [(STRICT[i], STRICT[j]) for i in range(len(STRICT)) for j in range(i + 1, len(STRICT))]
FAMILIES = {"protocol (strict − original)": pairs_protocol, "methods under strict protocol": pairs_methods}
print("protocol pairs:", len(pairs_protocol), "| method pairs:", len(pairs_methods), "| strict set:", STRICT)

rows = []
for fam, pairs in FAMILIES.items():
    for sub, mask in SUBSETS.items():
        for a, b in pairs:
            for r in paired_test(a, b, mask):
                rows.append({"family": fam, "subset": sub, **r})
TESTS = pd.DataFrame(rows)
for _, idx in TESTS.groupby(["family", "subset", "metric"]).groups.items():
    TESTS.loc[idx, "p_perm_holm"] = holm(TESTS.loc[idx, "p_perm"])
    TESTS.loc[idx, "p_wilcoxon_holm"] = holm(TESTS.loc[idx, "p_wilcoxon"])
TESTS["significant (Wilcoxon, Holm, 0.05)"] = TESTS["p_wilcoxon_holm"] < 0.05
TESTS.to_csv(RUN_DIR / "25_paired_tests.csv", index=False)

cols = ["A", "B", "A_value", "B_value", "delta", "ci_low", "ci_high", "records_A_better", "records_B_better",
        "p_wilcoxon", "p_wilcoxon_holm", "p_perm_holm", "rests_on_one_record"]
for fam in FAMILIES:
    for sub in SUBSETS:
        print(f"\n=== {fam} | {sub} | S-F1 ===")
        display(TESTS[(TESTS["family"] == fam) & (TESTS["subset"] == sub) & (TESTS["metric"] == "S_F1")][cols].round(3))
print("All metrics (S_F1, V_F1, macro_F1) are in 25_paired_tests.csv")
""")

md("""
### Self-check of the tests

Two checks that guard against coding errors:

* A method compared with itself must give Δ = 0, CI [0, 0], p = 1.
* Two methods that differ **only on record 232** must not be called significant: swapping that one record reverses Δ, so the permutation p must be about 1. This is the "one record decides everything" case the test is meant to catch.
""")
code(r"""
m0 = STRICT[0]
for r in paired_test(m0, m0, np.ones(R, bool)):
    assert r["delta"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["p_perm"] == 1 and r["p_wilcoxon"] == 1, r
# all the difference in one record: a swap of that record alone reverses Δ, so the test must not call it significant
COUNTS["_tmp"] = COUNTS[m0].copy(); COUNTS["_tmp"][DS2.index("232"), CI_["S"]] = [0, 0, nS[DS2.index("232")]]
r = paired_test(m0, "_tmp", np.ones(R, bool))[0]
assert r["delta"] > 0 and r["p_perm"] > 0.4 and r["p_wilcoxon"] > 0.4, r
del COUNTS["_tmp"]
print(f"PASS: identical methods -> p = 1; a one-record difference -> not significant (p_wilcoxon {r['p_wilcoxon']:.3f}, p_perm {r['p_perm']:.3f})")
""")

md("### Figure: Δ S-F1 with 95% CI (bootstrap), full DS2 vs without 232")
code(r"""
T = TESTS[TESTS["metric"] == "S_F1"].copy()
T["label"] = T["A"] + "  −  " + T["B"]
labels = list(dict.fromkeys(T["label"]))
fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(labels) + 1.4), sharey=True)
y = np.arange(len(labels))[::-1]
for ax, sub, color in [(axes[0], "full DS2", "#257de0"), (axes[1], "without 232", "#f47230")]:
    t = T[T["subset"] == sub].set_index("label").loc[labels]
    ax.hlines(y, t["ci_low"], t["ci_high"], color=color, lw=2)
    sig = t["significant (Wilcoxon, Holm, 0.05)"].to_numpy()
    ax.scatter(t["delta"][sig], y[sig], s=50, color=color, zorder=3, label="significant (Wilcoxon, Holm)")
    ax.scatter(t["delta"][~sig], y[~sig], s=50, facecolor="white", edgecolor=color, zorder=3, label="not significant")
    ax.axvline(0, color="#666666", lw=1)
    ax.set_title(f"Δ S-F1, {sub}", fontsize=10); ax.set_xlabel("Δ S-F1 (A − B)"); ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
n_prot = len(pairs_protocol)
for ax in axes:
    if 0 < n_prot < len(labels):
        ax.axhline(y[n_prot - 1] - 0.5, color="#9c9c9c", lw=0.8, ls="--")
axes[0].set_yticks(y, labels, fontsize=7)
plt.tight_layout(); fig.savefig(RUN_DIR / "25_delta_S_F1_forest.png", dpi=200); plt.show()
""")

md("""
## 7. Summary in words (auto-generated) and save

The text below is written from the numbers, so it is safe to paste into the paper draft as a starting point. Check it against the tables.
""")
code(r"""
def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"

lines = [f"# Notebook 25, {date.today().isoformat()}: per-record results and paired tests (DS2)", "",
         f"Sources: {sorted(set(SOURCE.values()))}. Bootstrap {N_BOOT:,} record resamples, permutation {N_PERM:,} sign flips, seed {SEED}.",
         f"Record 232 holds {nS[DS2.index('232')]} of {nS.sum()} DS2 S beats; {int((nS > 0).sum())} of 22 records have any S beat.", "",
         "## Pooled S-F1", "", "| Method | S-F1 | without 232 | V-F1 | macro-F1 |", "|---|---|---|---|---|"]
for _, r in POOLED.iterrows():
    lines.append(f"| {r['method']}{' (failed reproduction, not tested)' if r['method'] in EXCLUDED else ''} | {r['S_F1']:.3f} | "
                 f"{r['no232_S_F1']:.3f} | {r['V_F1']:.3f} | {r['macro_F1']:.3f} |")
for fam in FAMILIES:
    lines += ["", f"## {fam}: Δ pooled S-F1 (A − B) [95% bootstrap CI]; Wilcoxon p on per-record S-F1 (Holm); pooled-F1 permutation p (Holm)", "",
              "| A − B | full DS2 | records A/B better | Wilcoxon p | perm. p | without 232 | Wilcoxon p | perm. p | rests on one record (full / no 232) |",
              "|---|---|---|---|---|---|---|---|---|"]
    t = TESTS[(TESTS["family"] == fam) & (TESTS["metric"] == "S_F1")]
    for (a, b), g in t.groupby(["A", "B"], sort=False):
        f, w = g[g["subset"] == "full DS2"].iloc[0], g[g["subset"] == "without 232"].iloc[0]
        lines.append(f"| {a} − {b} | {f['delta']:+.3f} [{f['ci_low']:+.2f}, {f['ci_high']:+.2f}] | "
                     f"{f['records_A_better']}/{f['records_B_better']} | {fmt_p(f['p_wilcoxon_holm'])} | {fmt_p(f['p_perm_holm'])} | "
                     f"{w['delta']:+.3f} [{w['ci_low']:+.2f}, {w['ci_high']:+.2f}] | {fmt_p(w['p_wilcoxon_holm'])} | {fmt_p(w['p_perm_holm'])} | "
                     f"{'yes' if f['rests_on_one_record'] else 'no'} / {'yes' if w['rests_on_one_record'] else 'no'} |")
n_sig = TESTS[(TESTS["metric"] == "S_F1")].groupby(["family", "subset"])["significant (Wilcoxon, Holm, 0.05)"].agg(["sum", "count"])
lines += ["", "## Significant S-F1 differences (Wilcoxon on per-record S-F1, Holm, α = 0.05)", ""]
lines += [f"* {fam}, {sub}: {int(r['sum'])} of {int(r['count'])}" for (fam, sub), r in n_sig.iterrows()]
TEXT = "\n".join(lines)
(RUN_DIR / "SUMMARY.md").write_text(TEXT + "\n")
print(TEXT)

json.dump({"notebook": "25_per_record_significance", "date": date.today().isoformat(), "sources": SOURCE,
           "n_boot": N_BOOT, "n_perm": N_PERM, "seed": SEED, "methods": METHODS, "excluded_from_tests": EXCLUDED,
           "nb23_run": [NB23_RUN, NB23_RULE]}, open(RUN_DIR / "25_run_summary.json", "w"), indent=2)
print("\nsaved to", RUN_DIR)
""")

md(r"""
## 8. How to write this up (draft Methods paragraph)

> *Statistical analysis.* Because beats from one recording are not independent, all inference treats the DS2 record as the unit. For each pair of methods we report the difference in pooled F1 (summed per-record confusion counts, as in the published tables) with a 95% confidence interval from a paired bootstrap over the 22 DS2 records (10,000 resamples, the same resample for both methods). Differences were tested with the two-sided Wilcoxon signed-rank test on per-record F1, which gives every record equal weight. To check whether a pooled difference depends on a few records, we also report a paired permutation test of the pooled F1 (20,000 random swaps of the two methods' results within records) and whether the difference keeps its sign when any single record is removed. p-values were adjusted with the Holm method within each family of comparisons (protocol effect; methods under the strict protocol), separately for each metric and for DS2 with and without record 232, which contains 75% of DS2 S beats. The de Chazal et al. re-implementation did not reproduce the published result and was excluded from all tests.

**Reading the result honestly.** With 22 records and one record holding 75% of S beats, a *non*-significant difference is not evidence that two methods are equal: the test has little power. Say "not distinguishable on DS2" rather than "equivalent".
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "25_per_record_significance.ipynb"
nbf.write(nb, out)
print("wrote", out)
