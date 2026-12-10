"""Builds notebooks/22_loso_tables_figures.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))
HERE = Path(__file__).resolve().parent

md(r"""
# 22 — Manuscript Table 2, Table 4 and Figures 5–7 from the notebook 06 run

**Why.** The v1 preprint tables came from a pre-fix run. This notebook rebuilds them from the corrected LOSO run (`run_6d7cdf0a9f`). **No training**, so it runs in under a minute.

**Input.** The notebook 06 run folder with the 172 `.npz` files (43 folds × 4 models), plus the labels (from 06's `predictions_primary.pkl`, or from the v6 feature table).

**Output** (small, goes in `results/<date>_loso_tables_22/`; commit or send this folder):
* `22_check_vs_06.csv`: pooled macro-F1 recomputed here vs `results/2026-11-27_baseline_loso_v6/pooled_metrics.csv` (must match).
* `22_table2_pooled.csv`: accuracy, balanced accuracy, macro-F1, **weighted-F1** (three-seed ensemble and each seed).
* `22_table4_subject_level.csv`: per-subject balanced accuracy and macro-F1, mean and SD over the 43 subjects.
* `22_per_subject.csv`: the per-subject values behind Table 4 and Figure 6.
* `22_confusion_counts.csv`: 4×4 confusion counts per model (ensemble).
* `22_fig5_pooled.png`, `22_fig6_subject_macro_f1.png`, `22_fig7_confusion.png` (+ `.pdf`).

**Definitions (same as v1).** Subject-level balanced accuracy = mean recall over the classes present in that subject. Subject-level macro-F1 = mean F1 over all four classes, with 0 for an undefined F1. A second column gives macro-F1 over the classes present (the notebook 13 convention).
""")

md("## 1. Settings")
code(r"""
from pathlib import Path

# ===================== USER SETTINGS =====================
RESULTS_06_DIR = None     # None = search. Or e.g. Path("artifacts/baseline_loso_v6_fixed/run_6d7cdf0a9f")
FEATURE_FILE = None       # Only needed if 06's predictions_primary.pkl is missing. None = search (as notebook 14)
# =========================================================

import json
from datetime import date

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    display
except NameError:
    display = print

CLASS_NAMES = ["N", "S", "V", "F"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASS_NAMES)}
MODELS = ["M1_RF", "M2_LogReg", "M3_XGB", "M4_XGB_morph"]
LABELS = {"M1_RF": "Random Forest", "M2_LogReg": "Logistic regression", "M3_XGB": "XGBoost", "M4_XGB_morph": "XGBoost (morphology)"}
COLORS = {"M1_RF": "#257de0", "M2_LogReg": "#f47230", "M3_XGB": "#00b894", "M4_XGB_morph": "#f2a600"}   # fixed categorical order
SEEDS = [42, 123, 2026]
N_EXPECTED = 100693

REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir() and (p / "results").is_dir()), Path.cwd())
POOLED_06 = REPO_ROOT / "results" / "2026-11-27_baseline_loso_v6" / "pooled_metrics.csv"

def n_npz(folder, model):
    return len(list(Path(folder).glob(f"{model}_fold*_subject_*.npz")))

def find_results_06():
    if RESULTS_06_DIR is not None:
        return Path(RESULTS_06_DIR)
    cands = []
    for base in dict.fromkeys([Path.cwd(), REPO_ROOT, Path.cwd().parent, REPO_ROOT.parent]):
        cands += sorted(base.glob("**/baseline_loso_v6_fixed/run_*"))
        cands += sorted(base.glob("*/run_*"))
    ok = [c for c in dict.fromkeys(cands) if c.is_dir() and all(n_npz(c, m) == 43 for m in MODELS)]
    ok.sort(key=lambda c: (c.name != "run_6d7cdf0a9f", str(c)))
    return ok[0] if ok else None

RESULTS_06 = find_results_06()
if RESULTS_06 is None or not all(n_npz(RESULTS_06, m) == 43 for m in MODELS):
    raise FileNotFoundError("Notebook 06 run folder with 43 .npz files per model not found. "
                            "Set RESULTS_06_DIR, e.g. Path('artifacts/baseline_loso_v6_fixed/run_6d7cdf0a9f').")
if RESULTS_06.name != "run_6d7cdf0a9f":
    print(f"WARNING: run folder is {RESULTS_06.name}, not run_6d7cdf0a9f. The check in section 3 decides whether it matches the paper.")
OUT_DIR = REPO_ROOT / "results" / f"{date.today().isoformat()}_loso_tables_22"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Notebook 06 run folder:", RESULTS_06.resolve())
print("Output folder:", OUT_DIR.resolve())
""")

md("## 2. Labels and predictions")
code(r"""
def load_metadata():
    pkl = RESULTS_06 / "predictions_primary.pkl"
    if pkl.exists():
        t = pd.read_pickle(pkl).drop_duplicates("row").sort_values("row")
        assert len(t) == N_EXPECTED and (t["row"].to_numpy() == np.arange(N_EXPECTED)).all()
        return t.rename(columns={"y_true": "label"})[["subject_id", "label"]].reset_index(drop=True), pkl
    src = Path(FEATURE_FILE) if FEATURE_FILE is not None else None
    if src is None:
        for base in [Path.cwd(), REPO_ROOT, REPO_ROOT / "data"]:
            for cand in [base / "artifacts/v6", base / "v6/mitdb_features_v6.pkl", base / "mitdb_cache_v6/mitdb_features_v6.pkl"]:
                if cand.exists():
                    src = cand; break
            if src is not None:
                break
    if src is None:
        raise FileNotFoundError("No predictions_primary.pkl in the 06 folder and no feature table found. Set FEATURE_FILE.")
    if src.is_dir():
        man = json.load(open(next(src / n for n in ("manifest_v6.json", "manifest.json") if (src / n).exists()), encoding="utf-8"))
        key = next(k for k in ("model_metadata_v6", "meta") if k in man["files"])
        p = Path(man["files"][key]["path"])
        p = next((c for c in [p, src / p.name, src.parent / p, Path.cwd() / p] if c.exists()), p)
        meta = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_pickle(p)
    else:
        meta = pd.read_pickle(src)["metadata"]
    return meta[["subject_id", "label"]].reset_index(drop=True), src

metadata, META_SRC = load_metadata()
print("Labels from:", Path(META_SRC).resolve())
assert len(metadata) == N_EXPECTED
assert metadata["label"].value_counts().to_dict() == {"N": 90102, "V": 7008, "S": 2781, "F": 802}
Y = metadata["label"].map(CLASS_INDEX).to_numpy().astype(np.int8)
GROUPS = metadata["subject_id"].astype(str).to_numpy()

# PRED[model]["ens"] / PRED[model][seed] = predicted class index for every beat
PRED, CONFIG_IDS = {}, set()
for m in MODELS:
    ens = np.full(N_EXPECTED, -1, np.int8)
    seeds = {s: np.full(N_EXPECTED, -1, np.int8) for s in SEEDS}
    for f in sorted(RESULTS_06.glob(f"{m}_fold*_subject_*.npz")):
        d = np.load(f, allow_pickle=False)
        rows = d["test_rows"]
        params = json.loads(str(d["params_json"]))
        CONFIG_IDS.add(params["config_id"])
        assert (ens[rows] == -1).all(), f"beat predicted twice: {f.name}"
        assert set(GROUPS[rows]) == {params["test_subject"]}, f"rows of {f.name} are not its test subject"
        ens[rows] = d["pred_ens"]
        for i, s in enumerate(d["seeds"].tolist()):
            seeds[s][rows] = d["pred_seed"][i]
    assert (ens >= 0).all() and all((v >= 0).all() for v in seeds.values()), f"{m}: not every beat predicted"
    PRED[m] = {"ens": ens, **seeds}
print("Config ids in the npz files:", CONFIG_IDS)
print("Every beat predicted exactly once for", MODELS)
""")

md("## 3. Pooled metrics (Table 2) and the check against notebook 06")
code(r"""
def scores(y, p, labels=range(4)):
    cm = np.bincount(y * 4 + p, minlength=16).reshape(4, 4)
    tp, sup, prd = np.diag(cm), cm.sum(1), cm.sum(0)
    rec = np.divide(tp, sup, out=np.full(4, np.nan), where=sup > 0)
    f1 = np.divide(2 * tp, sup + prd, out=np.zeros(4), where=(sup + prd) > 0)
    present = sup > 0
    return {"accuracy": tp.sum() / cm.sum(),
            "balanced_accuracy": np.nanmean(rec[present]),
            "macro_f1": f1.mean(),
            "macro_f1_present": f1[present].mean(),
            "weighted_f1": (f1 * sup).sum() / sup.sum(),
            **{f"{c}_f1": f1[i] for i, c in enumerate(CLASS_NAMES)}}, cm

rows, CM = [], {}
for m in MODELS:
    for v in ["ens"] + SEEDS:
        s, cm = scores(Y, PRED[m][v])
        rows.append({"model": m, "variant": "strategy (seed average)" if v == "ens" else f"seed {v}", **s})
        if v == "ens":
            CM[m] = cm
table2 = pd.DataFrame(rows)

# notebook 06 writes pooled_metrics.csv into its run folder; the repo keeps a copy under results/
ref_path = next((p for p in [RESULTS_06 / "pooled_metrics.csv", POOLED_06] if p.exists()), None)
assert ref_path is not None, f"pooled_metrics.csv not found in {RESULTS_06} or {POOLED_06}"
print("Checking against:", ref_path.resolve())
ref = pd.read_csv(ref_path)
chk = table2.merge(ref[["model", "variant", "accuracy", "balanced_accuracy", "macro_f1"]], on=["model", "variant"], suffixes=("", "_06"))
for c in ["accuracy", "balanced_accuracy", "macro_f1"]:
    chk[f"diff_{c}"] = (chk[c] - chk[f"{c}_06"]).abs()
chk.to_csv(OUT_DIR / "22_check_vs_06.csv", index=False)
max_diff = chk[[c for c in chk if c.startswith("diff_")]].to_numpy().max()
print(f"Max |difference| vs notebook 06 pooled_metrics.csv: {max_diff:.2e} over {len(chk)} rows")
assert len(chk) == 16 and max_diff < 1e-6, "Does NOT match notebook 06. Stop: this is not the run in the paper."
print("CHECK PASSED: these are the paper's predictions.")

table2.to_csv(OUT_DIR / "22_table2_pooled.csv", index=False)
display(table2.round(4))
""")

md("## 4. Subject-level metrics (Table 4)")
code(r"""
per = []
for m in MODELS:
    for v in ["ens"] + SEEDS:
        for subj in sorted(np.unique(GROUPS)):
            idx = GROUPS == subj
            s, _ = scores(Y[idx], PRED[m][v][idx])
            per.append({"model": m, "variant": "ensemble" if v == "ens" else f"seed {v}", "subject": subj, "n_beats": int(idx.sum()),
                        "balanced_accuracy": s["balanced_accuracy"], "macro_f1": s["macro_f1"], "macro_f1_present": s["macro_f1_present"]})
per = pd.DataFrame(per)
per.to_csv(OUT_DIR / "22_per_subject.csv", index=False)

table4 = (per.groupby(["model", "variant"], sort=False)[["balanced_accuracy", "macro_f1", "macro_f1_present"]]
             .agg(["mean", "std"]).round(4))
table4.columns = [f"{a}_{b}" for a, b in table4.columns]
table4 = table4.reset_index()
table4.to_csv(OUT_DIR / "22_table4_subject_level.csv", index=False)
display(table4)
""")

md("## 5. Confusion counts")
code(r"""
cm_rows = []
for m in MODELS:
    for i, t in enumerate(CLASS_NAMES):
        cm_rows.append({"model": m, "true": t, **{f"pred_{p}": int(CM[m][i, j]) for j, p in enumerate(CLASS_NAMES)}})
pd.DataFrame(cm_rows).to_csv(OUT_DIR / "22_confusion_counts.csv", index=False)
display(pd.DataFrame(cm_rows))
""")

md(r"""
## 6. Figures 5–7

* **Fig 5**: pooled accuracy, balanced accuracy, macro-F1 and weighted-F1 per model (bar = three-seed ensemble, whisker = range over the three seeds).
* **Fig 6**: per-subject macro-F1 (ensemble), one dot per subject, box = quartiles.
* **Fig 7**: row-normalised confusion matrices (ensemble), counts in brackets.
""")
code(r"""
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})

def save(fig, name):
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.show()

# Figure 5
metrics = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1")]
fig, ax = plt.subplots(figsize=(8, 3.6))
w = 0.2
for k, m in enumerate(MODELS):
    t = table2[table2.model == m]
    e = t[t.variant.str.startswith("strategy")].iloc[0]
    sd = t[t.variant.str.startswith("seed")]
    x = np.arange(len(metrics)) + (k - 1.5) * w
    vals = np.array([e[c] for c, _ in metrics])
    lo = vals - np.array([sd[c].min() for c, _ in metrics])
    hi = np.array([sd[c].max() for c, _ in metrics]) - vals
    ax.bar(x, vals, w * 0.9, color=COLORS[m], label=LABELS[m], edgecolor="white", linewidth=1)
    ax.errorbar(x, vals, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="none", ecolor="#333333", elinewidth=1, capsize=2)
ax.set_xticks(np.arange(len(metrics)), [l for _, l in metrics])
ax.set_ylim(0, 1); ax.set_ylabel("Score (pooled over 100,693 beats)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=9)
save(fig, "22_fig5_pooled")

# Figure 6
e = per[per.variant == "ensemble"]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
data = [e[e.model == m]["macro_f1"].to_numpy() for m in MODELS]
ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": "#333333"}, boxprops={"color": "#888888"},
           whiskerprops={"color": "#888888"}, capprops={"color": "#888888"})
rng = np.random.default_rng(0)
for k, (m, d) in enumerate(zip(MODELS, data), start=1):
    ax.scatter(k + rng.uniform(-0.15, 0.15, len(d)), d, s=16, color=COLORS[m], edgecolor="white", linewidth=0.5, zorder=3)
ax.set_xticks(range(1, len(MODELS) + 1), [LABELS[m] for m in MODELS])
ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1 per held-out subject")
ax.grid(axis="x", visible=False)
save(fig, "22_fig6_subject_macro_f1")

# Figure 7
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, m in zip(axes, MODELS):
    cm = CM[m]
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]:,})", ha="center", va="center", fontsize=7.5,
                    color="white" if norm[i, j] > 0.6 else "#222222")
    ax.set_xticks(range(4), CLASS_NAMES); ax.set_yticks(range(4), CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_title(LABELS[m], fontsize=10)
    ax.grid(False)
axes[0].set_ylabel("True")
save(fig, "22_fig7_confusion")
""")

md("## 7. Run record")
code(r"""
json.dump({"notebook": "22_loso_tables_figures", "results_06": str(RESULTS_06.resolve()), "config_ids": sorted(CONFIG_IDS),
           "labels_from": str(Path(META_SRC).resolve()), "check_max_diff_vs_06": float(max_diff)},
          open(OUT_DIR / "22_run_summary.json", "w"), indent=1)
print("Done. Send or commit this folder:", OUT_DIR.resolve())
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
out = HERE.parent / "notebooks" / "22_loso_tables_figures.ipynb"
nbf.write(nb, out)
print("Wrote", out)
