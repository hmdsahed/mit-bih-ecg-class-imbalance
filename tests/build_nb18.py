"""Builds notebooks/18_published_comparison.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))
HERE = Path(__file__).resolve().parent

md(r"""
# 18 — Our DS2 results in the metrics published papers use

**Why.** Published DS1→DS2 papers report S and V sensitivity (Se) and positive predictivity (+P), sometimes the j index or jκ, almost never macro-F1. This notebook converts our notebook 15 results into those metrics and puts them next to the checked literature values in `docs/lit_comparison_ds2.csv` (sources and caveats: `docs/LIT_COMPARISON_DS2.md`).

**What it does.** No training. It reads notebook 15's saved files, so it runs in seconds.

1. Defines the metrics, then **checks them** by reproducing numbers printed in two papers (de Chazal 2006 Table III from its Table V confusion matrix; Mar 2011's κ = 0.754 for de Chazal 2006).
2. Computes our S/V Se, +P, F1, j, κ, jκ for the DS2 benchmark (both V +P conventions).
3. Adds our adaptation rows (k = 25–200) next to de Chazal 2006's patient-adapted rows.
4. Saves the merged tables to `results/<date>_published_comparison_18/`.

**Definitions.**
* Se = TP / (TP + FN), +P = TP / (TP + FP), gross (every beat counts once). Q beats excluded (as in our pipeline).
* j = Se_S + +P_S + Se_V + +P_V (fractions, max 4). κ = Cohen's kappa on the 4×4 N/S/V/F confusion matrix. jκ = κ/2 + j/8 (Mar et al. 2011).
* **V +P, two conventions.** *Plain*: every non-V beat called V is a false positive. *AAMI EC57*: F (and Q) beats called V are not counted as false positives. De Chazal 2006 uses AAMI; check which one a paper uses before comparing.
""")

md("## 1. Settings")
code(r"""
from pathlib import Path
import sys, json
from datetime import date

import numpy as np
import pandas as pd

try:
    display
except NameError:
    display = print

# ===================== USER SETTINGS =====================
RUN_15 = None      # None = newest results/*_ds1_ds2_15 folder. Or e.g. Path("results/2026-12-08_ds1_ds2_15")
# =========================================================

REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir() and (p / "results").is_dir()), Path.cwd())
if RUN_15 is None:
    runs = sorted((REPO_ROOT / "results").glob("*_ds1_ds2_15"))
    assert runs, "No notebook 15 results folder found under results/. Run notebook 15 first."
    RUN_15 = runs[-1]
RUN_15 = (REPO_ROOT / RUN_15) if not Path(RUN_15).is_absolute() else Path(RUN_15)
LIT_CSV = REPO_ROOT / "docs" / "lit_comparison_ds2.csv"
for f in ["15_confusion_primary.csv", "15_ds2_metrics.csv", "15_adaptation_ds2.csv"]:
    assert (RUN_15 / f).exists(), f"Missing {RUN_15 / f}"
assert LIT_CSV.exists(), f"Missing {LIT_CSV}"
OUT_DIR = REPO_ROOT / "results" / f"{date.today().isoformat()}_published_comparison_18"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = ["N", "S", "V", "F"]
print("Repo root:", REPO_ROOT.resolve())
print("Notebook 15 run:", RUN_15.resolve())
""")

md("## 2. Metrics from a confusion matrix")
code(r"""
def kappa(cm):
    cm = np.asarray(cm, float)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe)

def published_metrics(cm, classes=CLASSES):
    # cm: rows = true, columns = predicted, in the order of `classes`.
    # Q (if present): true-Q beats are dropped; a beat called Q still counts as missed for its true class (as in de Chazal 2006).
    cm = pd.DataFrame(np.asarray(cm, float), index=classes, columns=classes)
    keep = [c for c in classes if c != "Q"]
    rows = cm.loc[keep]                  # true classes N, S, V, F; all predicted columns
    out = {}
    for c in ["N", "S", "V", "F"]:
        tp = rows.loc[c, c]
        se = tp / rows.loc[c].sum() if rows.loc[c].sum() else np.nan
        pp = tp / rows[c].sum() if rows[c].sum() else np.nan
        out[f"{c}_Se"], out[f"{c}_+P"] = 100 * se, 100 * pp
        out[f"{c}_F1"] = 100 * 2 * se * pp / (se + pp) if (se + pp) > 0 else 0.0
    # AAMI EC57 rule for V: F beats called V are not false positives
    out["V_+P_AAMI"] = 100 * rows.loc["V", "V"] / rows.loc[["N", "S", "V"], "V"].sum()
    out["V_F1_AAMI"] = 2 * out["V_Se"] * out["V_+P_AAMI"] / (out["V_Se"] + out["V_+P_AAMI"])
    cm = rows[keep]                      # 4x4 for kappa and accuracy
    out["j"] = (out["S_Se"] + out["S_+P"] + out["V_Se"] + out["V_+P"]) / 100
    out["kappa"] = kappa(cm.values)
    out["jkappa"] = out["kappa"] / 2 + out["j"] / 8
    out["acc"] = 100 * np.trace(cm.values) / cm.values.sum()
    out["macro_F1"] = np.mean([out[f"{c}_F1"] for c in ["N", "S", "V", "F"]]) / 100
    out["beats"] = int(cm.values.sum())
    return out
""")

md(r"""
## 3. Check the metric code against published numbers

If any of these fail, the metric code is wrong: stop and fix it before using section 4.

* **de Chazal & Reilly 2006**, Table V (500 adaptation beats, DS2). Table III prints S Se 87.7, S +P 47.0, V Se 94.3, V +P 96.2.
* **Mar et al. 2011**, Table IV, recomputes κ = 0.754 for the same matrix.
* **Mar et al. 2011**, Table VIII (MLP C_SFFS): κ 0.599, j 2.794 → jκ 0.649.
""")
code(r"""
# rows = reference, columns = algorithm, order N S V F Q (de Chazal & Reilly 2006, Table V)
DC06_T5 = [[32432, 1360,   66, 483, 53],
           [  136, 1264,   31,  10,  0],
           [   45,   65, 2433,  32,  4],
           [   24,    3,   49, 216,  0],
           [    4,    0,    1,   0,  0]]
m = published_metrics(DC06_T5, classes=["N", "S", "V", "F", "Q"])
checks = pd.DataFrame([
    ("S Se",            m["S_Se"],      87.7),
    ("S +P",            m["S_+P"],      47.0),
    ("V Se",            m["V_Se"],      94.3),
    ("V +P (AAMI rule)", m["V_+P_AAMI"], 96.2),
    ("kappa (4x4)",     m["kappa"],     0.754),
    ("Mar jkappa",      0.599 / 2 + 2.794 / 8, 0.649),
], columns=["quantity", "ours", "published"])
checks["ok"] = [abs(a - b) <= (0.05 if b > 1 else 0.0006) for a, b in zip(checks["ours"], checks["published"])]  # published values are rounded
display(checks.round(4))
print(f"Plain V +P for the same matrix: {m['V_+P']:.1f} (so de Chazal 2006 uses the AAMI rule)")
assert checks["ok"].all(), "Metric code does not reproduce the published numbers."
print("PASS: metric code reproduces de Chazal 2006 and Mar 2011.")
""")

md("## 4. Our DS2 benchmark (notebook 15, M3_XGB raw, seed ensemble)")
code(r"""
CM = pd.read_csv(RUN_15 / "15_confusion_primary.csv", index_col=0).reindex(index=CLASSES, columns=CLASSES)
display(CM)
OURS = published_metrics(CM.values)

# cross-check against the metrics notebook 15 saved
saved = pd.read_csv(RUN_15 / "15_ds2_metrics.csv")
srow = saved[(saved["model"] == "M3_XGB") & (saved["features"] == "raw") & (saved["variant"] == "seed average")].iloc[0]
for c in ["S", "V"]:
    for k in ["Se", "+P"]:
        assert abs(OURS[f"{c}_{k}"] - 100 * srow[f"{c}_{k}"]) < 0.1, f"{c} {k} differs from 15_ds2_metrics.csv"
print("PASS: matches 15_ds2_metrics.csv (M3_XGB raw, seed average).")

show = ["S_Se", "S_+P", "S_F1", "V_Se", "V_+P", "V_+P_AAMI", "V_F1", "F_Se", "F_+P", "j", "kappa", "jkappa", "acc", "macro_F1", "beats"]
display(pd.Series({k: OURS[k] for k in show}).round(3).to_frame("ours, DS2"))
""")

md(r"""
## 5. Our adaptation rows (notebook 15, k labeled beats per DS2 record)

Notebook 15 saved Se and +P for each k but not the confusion matrices, so κ and the AAMI V +P cannot be recomputed here. V +P below is the **plain** convention. To get the AAMI version, save `pd.crosstab(YA, pred)` for each k in notebook 15's adaptation loop and pass it to `published_metrics`.

Test beats: each DS2 record after its first 210 beats (200-beat window + 10-beat gap), the same for every k. De Chazal 2006 instead scores everything after the first N beats.
""")
code(r"""
A = pd.read_csv(RUN_15 / "15_adaptation_ds2.csv")
rows = []
for _, r in A.iterrows():
    d = {"id": f"ours_adapt_{r['features']}_k{int(r['k'])}", "group": "ours (patient-adapted)" if r["k"] > 0 else "ours (k = 0, same test beats)",
         "paper": "This work, notebook 15", "year": 2026,
         "method": f"M3_XGB, {r['features']} features" + (f", first {int(r['k'])} labeled beats x20" if r["k"] > 0 else ""),
         "test_set": f"DS2 minus first 210 beats/record ({int(r['beats']):,} beats)", "test_patient_labels": int(r["k"])}
    for c in ["S", "V"]:
        for k in ["Se", "+P", "F1"]:
            d[f"{c}_{k}"] = 100 * r[f"{c}_{k}"]
    d["j"] = r["S_Se"] + r["S_+P"] + r["V_Se"] + r["V_+P"]
    d["acc"] = 100 * r["accuracy"]
    rows.append(d)
ADAPT = pd.DataFrame(rows)
display(ADAPT[["method", "test_patient_labels", "S_Se", "S_+P", "S_F1", "V_Se", "V_+P", "V_F1", "j"]].round({"S_Se": 1, "S_+P": 1, "S_F1": 1, "V_Se": 1, "V_+P": 1, "V_F1": 1, "j": 3}))
""")

md("## 6. Side by side with the published values")
code(r"""
LIT = pd.read_csv(LIT_CSV)
ours_bench = {"id": "ours_ds2", "group": "inter-patient", "paper": "This work, notebook 15", "year": 2026,
              "method": "M3_XGB, 38 features, tuned V threshold (3-seed ensemble)", "test_set": f"DS2 ({OURS['beats']:,} beats)",
              "test_patient_labels": 0, "S_Se": OURS["S_Se"], "S_+P": OURS["S_+P"], "S_F1": OURS["S_F1"],
              "V_Se": OURS["V_Se"], "V_+P": OURS["V_+P"], "V_F1": OURS["V_F1"], "j": OURS["j"], "kappa": OURS["kappa"],
              "jkappa": OURS["jkappa"], "acc": OURS["acc"], "verified": "computed here", "numbers_from": f"{RUN_15.name}/15_confusion_primary.csv"}
cols = ["paper", "year", "method", "test_set", "test_patient_labels", "S_Se", "S_+P", "S_F1", "V_Se", "V_+P", "V_F1", "j", "jkappa", "verified"]
rnd = lambda df: df[cols].round({c: 1 for c in ["S_Se", "S_+P", "S_F1", "V_Se", "V_+P", "V_F1"]}).round({"j": 3, "jkappa": 3})

TAB_A = pd.concat([LIT[LIT["group"] == "inter-patient"], pd.DataFrame([ours_bench])], ignore_index=True)
TAB_B = pd.concat([LIT[LIT["group"] == "patient-adapted"], ADAPT.assign(verified="computed here")], ignore_index=True)

print("A. Inter-patient DS1 -> DS2, no test-patient labels")
display(rnd(TAB_A))
print("B. Patient-adapted (uses labeled beats from each test record). Kiranyaz 2016 is NOT on DS2.")
display(rnd(TAB_B))

pub = LIT[(LIT["group"] == "inter-patient") & LIT["S_F1"].notna()]
print(f"Published inter-patient S-F1: median {pub['S_F1'].median():.1f}, range {pub['S_F1'].min():.1f}-{pub['S_F1'].max():.1f} (n = {len(pub)}). Ours: {OURS['S_F1']:.1f}.")
""")

md("## 7. Save")
code(r"""
TAB_A.to_csv(OUT_DIR / "18_table_inter_patient.csv", index=False)
TAB_B.to_csv(OUT_DIR / "18_table_patient_adapted.csv", index=False)
checks.to_csv(OUT_DIR / "18_metric_checks.csv", index=False)
fmt = lambda df: rnd(df).fillna("").to_markdown(index=False)
try:
    text = "## A. Inter-patient DS1 -> DS2\n\n" + fmt(TAB_A) + "\n\n## B. Patient-adapted\n\n" + fmt(TAB_B) + "\n"
except ImportError:  # to_markdown needs the 'tabulate' package
    text = "A. Inter-patient\n" + rnd(TAB_A).to_string(index=False) + "\n\nB. Patient-adapted\n" + rnd(TAB_B).to_string(index=False) + "\n"
(OUT_DIR / "18_tables.md").write_text(text)
summary = {"notebook": "18_published_comparison", "run_15": RUN_15.name, "lit_csv": str(LIT_CSV.relative_to(REPO_ROOT)),
           "ours_ds2": {k: OURS[k] for k in show}, "metric_checks_passed": bool(checks["ok"].all())}
json.dump(summary, open(OUT_DIR / "18_run_summary.json", "w"), indent=2, default=float)
print("Saved to:", OUT_DIR.resolve())
print("\nEXPERIMENT_LOG line to paste:")
k200 = ADAPT[ADAPT["test_patient_labels"] == ADAPT["test_patient_labels"].max()].iloc[0]
print(f"| {date.today().isoformat()} | 18 published-metric comparison (no training) | DS2 M3_XGB: S Se/+P {OURS['S_Se']:.1f}/{OURS['S_+P']:.1f}, V {OURS['V_Se']:.1f}/{OURS['V_+P']:.1f} "
      f"(AAMI {OURS['V_+P_AAMI']:.1f}), j {OURS['j']:.3f}, jκ {OURS['jkappa']:.3f}. Published inter-patient S-F1 median {pub['S_F1'].median():.1f}. "
      f"k = {int(k200['test_patient_labels'])}: S {k200['S_Se']:.1f}/{k200['S_+P']:.1f} vs de Chazal 2006 (200 beats) 87.1/50.6. See `{OUT_DIR.relative_to(REPO_ROOT)}/` | Lit review table |")
""")

md(r"""
## How to read this

* **Table A** is the fair benchmark comparison: no labels from the test patient. Compare per class (S and V Se / +P), not macro-F1, which none of these papers report.
* **Table B** compares like with like for patient adaptation. De Chazal 2006 is the right reference: same split, same label budgets (10–500 beats). Kiranyaz 2016 uses a different test set, so cite it, but do not rank against it.
* **Before citing any number**, check the `verified` column: `secondary`, `abstract-only` and `preprint` rows still need the original PDF.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = HERE.parents[0] / "notebooks" / "18_published_comparison.ipynb"
nbf.write(nb, out)
print("Wrote", out)
