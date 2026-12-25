"""Builds notebooks/29_referee_checks.ipynb (without outputs): python tests/build_nb29.py [out.ipynb]"""
import json,sys
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n").splitlines(True)})

md("""
# 29 — Referee checks before submission (DS2 and INCART)

No training here: under a minute on a CPU. Every table is saved in `results/2026-12-25_referee_29/`.

| Section | Referee's question |
|---|---|
| 2 | Do the results hold without record 202 (same person as 201, which is in DS1)? |
| 3 | What about false S alarms, also in the 6 records without S beats? |
| 4 | Raw p-values, and the conclusion if XGBoost is left out of the Holm family |
| 5 | The permutation test: what it says, and why it disagrees with Wilcoxon |
| 6 | Figure 5 with the pooled and the per-record estimate in separate panels |
| 7 | Threshold-free S score (PR-AUC): lost ranking or only a shifted threshold? |
| 8 | How much do results change between seeds, folds and machines? |
| 9 | INCART with 12 saved CNN models |
| 10 | Where do the XGBoost settings come from? |

**Inputs.** `24_predictions_DS2.parquet` (notebook 24), `15_per_record_primary.csv` (notebook 15), and two files made for this notebook: `29_scores_DS2.parquet` (S score of every beat, by `python -m src.repro.scores`) and `29_cnn_INCART.parquet` (the CNN on INCART, by notebook 27's own code).

These analyses were planned **after** the main results were known. Report them as sensitivity analyses.
""")
md("## 1. Setup and check against the paper")
code("""
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/hmdsahed/mit-bih-ecg-class-imbalance.git"
if IN_COLAB:
    repo = Path("/content/mit-bih-ecg-class-imbalance")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(repo)], check=True)
    os.chdir(repo / "notebooks")
REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from src import config as cfg
from src import paired_tests as T

pd.set_option("display.width", 200, "display.max_columns", 40)
RES = REPO_ROOT / "results"
OUT = RES / "2026-12-25_referee_29"
N_BOOT, N_PERM, SEED = 10_000, 20_000, 20261217          # as notebook 25
DS2 = T.DS2
R = len(DS2)
S = 1                                                     # index of class S in N, S, V, F
HOURS = 650_000 / 360 / 3600                              # length of one record

def keep(*dropped):
    return np.array([r not in dropped for r in DS2])
""")
code("""
P24 = pd.read_parquet(RES / "2026-12-15_reproduce_strict_24" / "24_predictions_DS2.parquet")
P24 = P24[P24["labels"] == "label"]
SC = pd.read_parquet(OUT / "29_scores_DS2.parquet")
SC["label"] = SC["label"].astype(str)

def counts(col):
    d = SC[SC[f"pred_{col}"].notna()]
    return T.counts_from_preds(pd.DataFrame({"record": d["record"], "label": d["label"], "pred": d[f"pred_{col}"].astype(str)}))

NAME = {"Mondejar": "Mondéjar", "Saenz": "Saenz", "Zhang": "Zhang"}
COUNTS = {}
for m, n in NAME.items():
    for step in ("original", "strict"):
        COUNTS[f"{n} {step}"] = T.counts_from_preds(P24[(P24["method"] == m) & (P24["step"] == step)])
COUNTS["CNN"] = counts("CNN")
COUNTS["XGBoost"] = T.counts_from_nb15(pd.read_csv(RES / "2026-12-08_ds1_ds2_15" / "15_per_record_primary.csv"))
METHODS = list(COUNTS)

# S-F1 on full DS2 and without 232, as printed in the paper (table 3)
PAPER = {"Mondéjar original": (0.619, 0.289), "Mondéjar strict": (0.551, 0.189), "Saenz original": (0.730, 0.318), "Saenz strict": (0.642, 0.204),
         "Zhang original": (0.729, 0.351), "Zhang strict": (0.633, 0.083), "CNN": (0.510, 0.248), "XGBoost": (0.204, 0.294)}
for m, (a, b) in PAPER.items():
    got = T.pooled(COUNTS[m])["S_F1"], T.pooled(COUNTS[m], keep("232"))["S_F1"]
    assert np.allclose(got, (a, b), atol=0.0006), (m, got)
print("PASS: all 8 methods give the S-F1 values printed in the paper.")

total = len(SC)
print(f"\\nDS2 beats: {total:,}", SC["label"].value_counts().to_dict())
for m, c in COUNTS.items():
    n = int(c[:, :, [T.TP, T.FN]].sum())
    if n < total:
        print(f"  {m}: {total - n} beats have no prediction and were left out of its scores")
""")
md("""
## 2. Without record 202

Records 201 (in DS1) and 202 (in DS2) are the same person. Record 202 holds 55 S beats.
""")
code("""
SETS = {"full": keep(), "no 202": keep("202"), "no 232": keep("232"), "no 202, 232": keep("202", "232")}
rows = []
for m in METHODS:
    for s, mask in SETS.items():
        p = T.pooled(COUNTS[m], mask)
        rows.append({"method": m, "set": s, **{k: p[k] for k in ("S_Se", "S_+P", "S_F1", "V_F1", "macro_F1")}})
POOLED = pd.DataFrame(rows)
POOLED.to_csv(OUT / "29_pooled_with_without_202.csv", index=False)
display(POOLED.pivot(index="method", columns="set", values="S_F1").loc[METHODS, list(SETS)].round(3))
display(POOLED[POOLED["set"] == "no 202"].set_index("method").drop(columns="set").round(3))
""")
code("""
PROTOCOL = [(f"{n} strict", f"{n} original") for n in NAME.values()]
STRICT = ["Mondéjar strict", "Saenz strict", "Zhang strict", "CNN", "XGBoost"]
PAIRS = [(a, b) for i, a in enumerate(STRICT) for b in STRICT[i + 1:]]
PAIRS6 = [p for p in PAIRS if "XGBoost" not in p]
tester = T.PairedTester(R, N_BOOT, N_PERM, SEED)

rows = []
for fam, pairs in (("protocol", PROTOCOL), ("methods", PAIRS)):
    for s, mask in SETS.items():
        for a, b in pairs:
            rows.append({"family": fam, "set": s, **tester.test(COUNTS[a], COUNTS[b], mask, a, b)[0]})
TESTS = pd.DataFrame(rows)
groups = TESTS.groupby(["family", "set"]).groups
for p in ("p_wilcoxon", "p_perm"):
    for idx in groups.values():
        TESTS.loc[idx, p + "_holm"] = T.holm(TESTS.loc[idx, p])
    no_xgb = TESTS["B"] != "XGBoost"                       # the alternative family: 6 pairs instead of 10
    for idx in TESTS[no_xgb].groupby(["family", "set"]).groups.values():
        TESTS.loc[idx, p + "_holm_noXGB"] = T.holm(TESTS.loc[idx, p])
TESTS["records"] = TESTS["records_A_better"].astype(str) + "/" + TESTS["records_B_better"].astype(str)
TESTS.to_csv(OUT / "29_tests_S_F1.csv", index=False)

def table(fam, sets, cols):
    t = TESTS[(TESTS["family"] == fam) & TESTS["set"].isin(sets)]
    display(t[["set", "A", "B", "delta", "ci_low", "ci_high", "records", *cols]].round(3).style.hide(axis="index").format(precision=3))

print("Protocol effect (strict minus original), with and without 202")
table("protocol", list(SETS), ["p_wilcoxon", "p_wilcoxon_holm"])
""")
md("""
## 3. False S alarms on all 22 records

Per-record S-F1 needs S beats, so 6 of the 22 records never enter the main test. Here every record counts.

* **False S alarms per hour**: beats wrongly called S (every record is 30 min long).
* **S errors per 1,000 beats**: false alarms + missed S beats. This also punishes a method that is quiet only because it misses S beats.

Test: Wilcoxon signed-rank over the 22 records, Holm within each family (as in the paper).
""")
code("""
nS = COUNTS["CNN"][:, S, [T.TP, T.FN]].sum(1)
no_S = nS == 0
FA = pd.DataFrame({m: COUNTS[m][:, S, T.FP] / HOURS for m in METHODS}, index=DS2)
ERR = pd.DataFrame({m: 1000 * COUNTS[m][:, S, [T.FP, T.FN]].sum(1) / COUNTS[m][:, :, [T.TP, T.FN]].sum((1, 2)) for m in METHODS}, index=DS2)
FA.insert(0, "S beats", nS)
FA.to_csv(OUT / "29_false_S_alarms_per_hour.csv")
X = FA[METHODS]
SUMMARY = pd.DataFrame({"median, 22 records": X.median(), "mean, 22 records": X.mean(), "highest record": X.max(),
                        "median, 6 records without S": X[no_S].median(), "mean, 6 records without S": X[no_S].mean(),
                        "share of false alarms in those 6 (%)": 100 * X[no_S].sum() / X.sum(), "S errors per 1,000 (median)": ERR.median()})
print("False S alarms per hour")
display(SUMMARY.round(1))
SUMMARY.to_csv(OUT / "29_false_S_alarms_summary.csv")

def record_test(tab, pairs, mask, label, **info):
    out = []
    for a, b in pairs:
        d = (tab[a] - tab[b]).to_numpy(float)[mask]
        d = d[np.isfinite(d)]
        nz = d[~np.isclose(d, 0)]
        out.append({**info, "A": a, "B": b, f"median {label}, A": np.nanmedian(tab[a][mask]), f"median {label}, B": np.nanmedian(tab[b][mask]),
                    "A lower/higher": f"{(nz < 0).sum()}/{(nz > 0).sum()}", "p": T.signed_rank_p(nz)})
    out = pd.DataFrame(out)
    out["p_holm"] = T.holm(out["p"])
    return out

FA_TESTS = []
for label, tab in (("false S alarms/h", FA), ("S errors/1000", ERR)):
    for fam, pairs in (("protocol", PROTOCOL), ("methods, 6 pairs", PAIRS6), ("methods, 10 pairs", PAIRS)):
        for s in ("full", "no 232"):
            t = record_test(tab, pairs, SETS[s], "value", measure=label, family=fam, set=s)
            FA_TESTS.append(t)
FA_TESTS = pd.concat(FA_TESTS, ignore_index=True)
FA_TESTS.to_csv(OUT / "29_tests_false_alarms.csv", index=False)
show = FA_TESTS[(FA_TESTS["set"] == "full") & (FA_TESTS["family"] != "methods, 10 pairs")]
display(show.style.hide(axis="index").format(precision=4))
""")
md("""
## 4. Raw p-values, and Holm without XGBoost

`holm` = the paper's family (10 pairs, with XGBoost). `holm_noXGB` = the 6 pairs of table 5. The 10-pair family was already in the first version of notebook 25 (commit `2630f9b`, 17 Dec), before its results were saved (19 Dec), but the pooled scores of all methods were known by then.
""")
code("""
P_COLS = ["p_wilcoxon", "p_wilcoxon_holm", "p_wilcoxon_holm_noXGB"]
table("methods", ["full", "no 232"], P_COLS)
print("Significant at 0.05 after Holm:")
for s in SETS:
    t = TESTS[(TESTS["family"] == "methods") & (TESTS["set"] == s)]
    for c in P_COLS[1:]:
        print(f"  {s:12s} {c:22s}", [f"{a} vs {b}" for a, b in t.loc[t[c] < 0.05, ["A", "B"]].to_numpy()])
""")
md("""
## 5. The permutation test on pooled S-F1

The two tests ask different questions. **Wilcoxon**: does one method win on most records with S beats (one vote per record)? **Permutation**: is the *pooled* difference larger than what we get by swapping the two methods' results record by record? Here records with many beats weigh more, and false alarms in records without S beats count.

The second table shows where each pooled drop comes from: `false alarms only` keeps the original's hits and uses only the strict version's false alarms; `without 222` also drops the largest record left after 232.
""")
code("""
table("protocol", ["full", "no 232"], ["p_wilcoxon", "p_wilcoxon_holm", "p_perm", "p_perm_holm"])
table("methods", ["full", "no 232"], ["p_wilcoxon_holm", "p_perm", "p_perm_holm"])

def s_f1(tp, fp, n):
    return 2 * tp / (tp + fp + n)

rows, m232 = [], keep("232")
for n in NAME.values():
    st, og = COUNTS[f"{n} strict"][:, S], COUNTS[f"{n} original"][:, S]
    d = lambda mask: T.pooled(COUNTS[f"{n} strict"], mask)["S_F1"] - T.pooled(COUNTS[f"{n} original"], mask)["S_F1"]
    N = nS[m232].sum()
    base = s_f1(og[m232, T.TP].sum(), og[m232, T.FP].sum(), N)
    df = st[m232, T.FP] - og[m232, T.FP]
    rows.append({"method": n, "drop without 232": d(m232), "false alarms only": s_f1(og[m232, T.TP].sum(), st[m232, T.FP].sum(), N) - base,
                 "hits only": s_f1(st[m232, T.TP].sum(), og[m232, T.FP].sum(), N) - base, "without 222": d(keep("232", "222")),
                 "false alarms, original": int(og[m232, T.FP].sum()), "strict": int(st[m232, T.FP].sum()),
                 "records with more / fewer false alarms": f"{(df > 0).sum()}/{(df < 0).sum()}",
                 "S beats lost in 222": int(og[DS2.index('222'), T.TP] - st[DS2.index('222'), T.TP])})
WHY = pd.DataFrame(rows)
WHY.to_csv(OUT / "29_why_tests_disagree.csv", index=False)
display(WHY.round(3))
""")
md("""
## 6. Figure 5, two estimates in two panels

Left: difference in **pooled** S-F1 with its bootstrap CI (no significance shown). Right: the typical **per-record** difference (Hodges–Lehmann estimate, 95% CI from the exact signed-rank distribution), which is what the Wilcoxon test is about. Filled = significant after Holm over the 10-pair family, as in the paper.
""")
code("""
def hodges_lehmann(d):
    # median of all pairwise averages; CI from the exact signed-rank distribution
    d = np.asarray(d, float)
    n = len(d)
    i, j = np.triu_indices(n)
    w = np.sort((d[i] + d[j]) / 2)
    pmf = np.array([1.0])
    for r in range(1, n + 1):
        nxt = np.zeros(len(pmf) + r)
        nxt[:len(pmf)] += pmf / 2
        nxt[r:] += pmf / 2
        pmf = nxt
    k = int(np.searchsorted(np.cumsum(pmf), 0.025, side="right"))       # P(W <= k-1) <= 0.025
    return np.median(w), w[max(k - 1, 0)], w[len(w) - max(k, 1)]

REC_F1 = {m: T.f1_from(COUNTS[m])[:, S] for m in METHODS}
rows = []
for r in TESTS[TESTS["set"].isin(["full", "no 232"]) & (TESTS["B"] != "XGBoost")].itertuples():
    d = (REC_F1[r.A] - REC_F1[r.B])[SETS[r.set]]
    hl, lo, hi = hodges_lehmann(d[np.isfinite(d)])
    rows.append({"family": r.family, "set": r.set, "A": r.A, "B": r.B, "pooled": r.delta, "pooled_lo": r.ci_low, "pooled_hi": r.ci_high,
                 "per_record": hl, "rec_lo": lo, "rec_hi": hi, "records": r.records, "p_holm": r.p_wilcoxon_holm})
FIG5 = pd.DataFrame(rows)
FIG5.to_csv(OUT / "29_fig5_data.csv", index=False)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
order = PROTOCOL + PAIRS6
fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.9), sharey=True)
for ax, (c, lo, hi), title in ((axes[0], ("pooled", "pooled_lo", "pooled_hi"), "Pooled S-F1\\n(large records dominate)"),
                               (axes[1], ("per_record", "rec_lo", "rec_hi"), "Per-record S-F1\\n(each record counts once)")):
    for s, col, mk, dy in (("full", "#1f6fd1", "o", 0.17), ("no 232", "#e8692a", "D", -0.17)):
        t = FIG5[FIG5["set"] == s].set_index(["A", "B"]).loc[order]
        y = np.arange(len(order))[::-1] + dy
        ax.hlines(y, t[lo], t[hi], color=col, lw=1.8)
        filled = (t["p_holm"] < 0.05).to_numpy() if c == "per_record" else np.zeros(len(t), bool)
        for f in (True, False):
            ax.scatter(t[c][filled == f], y[filled == f], s=36, marker=mk, facecolor=col if f else "white", edgecolor=col, lw=1.5, zorder=3)
    ax.axvline(0, color="0.35", lw=0.9)
    ax.axhline(len(PAIRS6) - 0.5, color="0.6", lw=0.7, ls="--")
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("difference in S-F1 (A − B)")
    ax.grid(axis="x", color="0.9", lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(np.arange(len(order))[::-1], [f"{a} − {b}" for a, b in order], fontsize=8.5)
H = lambda **k: plt.Line2D([], [], ls="", markersize=6, markeredgewidth=1.5, **k)
fig.legend(handles=[H(marker="o", markerfacecolor="white", markeredgecolor="#1f6fd1", label="full DS2"),
                    H(marker="D", markerfacecolor="white", markeredgecolor="#e8692a", label="without record 232"),
                    H(marker="o", markerfacecolor="0.25", markeredgecolor="0.25", label="filled: significant (Wilcoxon, Holm)")],
           loc="lower center", ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "29_fig5_two_estimates.pdf")
fig.savefig(OUT / "29_fig5_two_estimates.png", dpi=300)
plt.show()
display(FIG5.round(3))
""")
md("""
## 7. Threshold-free S score (PR-AUC)

PR-AUC (average precision) ranks beats by their S score and needs no threshold. If F1 falls but PR-AUC holds, only the threshold moved. If PR-AUC falls too, the model ranks S beats worse.

* `best F1` = the highest pooled S-F1 any single threshold could give. It is chosen **on DS2**, so it is only a diagnosis, never a result to report as performance.
* Saenz-Cogollo has 40 trees, so its score has few distinct values and its PR-AUC is coarse.
* The Zhang scores come from a new CPU training with notebook 24's code and seeds, because the first run did not save scores. The cell says how closely it matches.
* XGBoost was refitted; its scores differ very slightly from notebook 15.
""")
code("""
SCORE = {"Mondéjar original": "Mondejar_original", "Mondéjar strict": "Mondejar_strict", "Saenz original": "Saenz_original", "Saenz strict": "Saenz_strict",
         "Zhang original": "Zhang_original", "Zhang strict": "Zhang_strict", "CNN": "CNN", "XGBoost": "XGB"}
REC_I = SC["record"].astype(str).map({r: i for i, r in enumerate(DS2)}).to_numpy()
IS_S = (SC["label"] == "S").to_numpy()

for m, c in SCORE.items():
    a, b = T.pooled(counts(c))["S_F1"], T.pooled(COUNTS[m])["S_F1"]
    print(f"{m:18s} S-F1 of the scored model {a:.3f} | paper {b:.3f}")

def pr_auc(score, rec, y, W):
    # average precision for each row of record weights W (ties share one threshold); also the best F1
    ok = np.isfinite(score)
    o = np.argsort(-score[ok], kind="stable")
    s, r, t = score[ok][o], rec[ok][o], y[ok][o]
    end = np.r_[s[1:] != s[:-1], True]
    ap, best = np.empty(len(W)), np.empty(len(W))
    for k, w in enumerate(W):
        wb = w[r]
        tp, n = np.cumsum(wb * t)[end], np.cumsum(wb)[end]
        P = tp[-1]
        if P == 0:
            ap[k] = best[k] = np.nan
            continue
        ap[k] = np.sum(np.diff(np.r_[0, tp]) / P * tp / np.maximum(n, 1e-12))
        best[k] = np.max(2 * tp / (P + n))
    return ap, best

from sklearn.metrics import average_precision_score
x = SC["pS_Saenz_strict"].to_numpy(float)
assert np.isclose(pr_auc(x, REC_I, IS_S, np.ones((1, R)))[0][0], average_precision_score(IS_S, x)), "PR-AUC code differs from sklearn"

N_BOOT_AP = 1000
WB = tester.WB[:N_BOOT_AP]
rows, REC_AP, BOOT = [], {}, {}
for m, c in SCORE.items():
    x = SC[f"pS_{c}"].to_numpy(float)
    REC_AP[m] = pr_auc(x, REC_I, IS_S, np.eye(R))[0]
    row = {"method": m}
    for s in ("full", "no 232"):
        w = SETS[s].astype(float)
        ap, best = pr_auc(x, REC_I, IS_S, w[None])
        BOOT[m, s] = pr_auc(x, REC_I, IS_S, WB * w)[0]
        lo, hi = np.nanpercentile(BOOT[m, s], [2.5, 97.5])
        row.update({f"PR-AUC, {s}": ap[0], f"95% CI, {s}": f"[{lo:.2f}, {hi:.2f}]", f"S-F1, {s}": T.pooled(counts(c), SETS[s])["S_F1"], f"best F1, {s}": best[0]})
    row["median per-record PR-AUC (16)"] = np.nanmedian(REC_AP[m])
    row["median, records with 20+ S (8)"] = np.nanmedian(REC_AP[m][nS >= 20])
    rows.append(row)
AP = pd.DataFrame(rows)
AP.to_csv(OUT / "29_pr_auc.csv", index=False)
REC_AP = pd.DataFrame(REC_AP, index=DS2)
REC_AP.insert(0, "S beats", nS)
REC_AP.to_csv(OUT / "29_pr_auc_per_record.csv")
print(f"Chance level (share of S beats): {IS_S.mean():.3f} full, {IS_S[SC['record'] != '232'].mean():.3f} without 232; {int((nS >= 20).sum())} records have 20+ S beats")
display(AP.round(3))
display(REC_AP[nS > 0].sort_values("S beats", ascending=False).round(2))
""")
code("""
AP_TESTS = []
for fam, pairs in (("protocol", PROTOCOL), ("methods, 6 pairs", PAIRS6), ("methods, 10 pairs", PAIRS)):
    for s in ("full", "no 232"):
        t = record_test(REC_AP, pairs, SETS[s] & (nS > 0), "PR-AUC", family=fam, set=s)
        d = [BOOT[a, s] - BOOT[b, s] for a, b in pairs]
        ap = AP.set_index("method")[f"PR-AUC, {s}"]
        t.insert(4, "pooled difference", [ap[a] - ap[b] for a, b in pairs])
        t.insert(5, "95% CI", ["[{:+.2f}, {:+.2f}]".format(*np.nanpercentile(x, [2.5, 97.5])) for x in d])
        AP_TESTS.append(t)
AP_TESTS = pd.concat(AP_TESTS, ignore_index=True)
AP_TESTS.to_csv(OUT / "29_tests_pr_auc.csv", index=False)
display(AP_TESTS[AP_TESTS["family"] != "methods, 10 pairs"].style.hide(axis="index").format(precision=3))
""")
md("""
## 8. Spread over seeds, folds and machines (DS2)

* **Zhang**: notebook 24 was run twice with the same code and seeds, once on a CPU (the paper's numbers) and once on Colab.
* **CNN**: notebook 23 (the paper's 0.51) has 3 seeds × 4 folds = 12 models. Section 9 adds the retraining used for INCART.
""")
code("""
def both(col):
    c = counts(col)
    return T.pooled(c)["S_F1"], T.pooled(c, keep("232"))["S_F1"]

rows = []
for step in ("original", "strict"):
    for run, tag in (("CPU retraining", ""), ("Colab", "_colab")):
        rows.append({"model": f"Zhang {step}", "run": run, "part": "3-seed ensemble", **dict(zip(("S_F1", "S_F1_no232"), both(f"Zhang_{step}{tag}")))})
        rows += [{"model": f"Zhang {step}", "run": run, "part": f"seed {s}", **dict(zip(("S_F1", "S_F1_no232"), both(f"Zhang_{step}{tag}_s{s}")))} for s in (42, 123, 2026)]
rows.append({"model": "CNN", "run": "notebook 23", "part": "12-model ensemble", **dict(zip(("S_F1", "S_F1_no232"), both("CNN")))})
for s in (42, 123, 2026):
    rows.append({"model": "CNN", "run": "notebook 23", "part": f"seed {s} (4 folds)", **dict(zip(("S_F1", "S_F1_no232"), both(f"CNN_s{s}")))})
    rows += [{"model": "CNN", "run": "notebook 23", "part": f"seed {s} fold {k}", **dict(zip(("S_F1", "S_F1_no232"), both(f"CNN_s{s}_f{k}")))} for k in range(4)]
SPREAD = pd.DataFrame(rows)
SPREAD.to_csv(OUT / "29_seed_spread_DS2.csv", index=False)
display(SPREAD.round(3))
one = SPREAD[SPREAD["part"].str.contains("fold ")]
print(f"12 single CNN models: S-F1 {one['S_F1'].min():.2f} to {one['S_F1'].max():.2f}, mean {one['S_F1'].mean():.2f}, SD {one['S_F1'].std():.2f}; "
      f"without 232 {one['S_F1_no232'].min():.2f} to {one['S_F1_no232'].max():.2f}")
""")
code("""
# The paper's two significant findings, repeated with the Colab run of Zhang
ZC, ZO = counts("Zhang_strict_colab"), counts("Zhang_original_colab")
ALT = {**COUNTS, "Zhang strict": ZC, "Zhang original": ZO}
rows = []
for s in ("full", "no 232"):
    for fam, pairs in (("protocol", PROTOCOL), ("methods, 10 pairs", PAIRS), ("methods, 6 pairs", PAIRS6)):
        for run, C in (("paper", COUNTS), ("Colab", ALT)):
            t = pd.DataFrame([{"family": fam, "set": s, "run": run, **tester.test(C[a], C[b], SETS[s], a, b)[0]} for a, b in pairs])
            t["p_holm"] = T.holm(t["p_wilcoxon"])
            rows.append(t[(t["A"] == "Zhang strict") | (t["B"] == "Zhang strict")])
RERUN = pd.concat(rows, ignore_index=True)
RERUN["records"] = RERUN["records_A_better"].astype(str) + "/" + RERUN["records_B_better"].astype(str)
RERUN.to_csv(OUT / "29_zhang_rerun_tests.csv", index=False)
display(RERUN[["family", "set", "A", "B", "run", "A_value", "B_value", "delta", "ci_low", "ci_high", "records", "p_wilcoxon", "p_holm"]].style.hide(axis="index").format(precision=3))
""")
md("""
## 9. INCART with 12 saved CNN models

The weights of the paper's DS2 models (S-F1 0.51) were never saved: notebook 23 kept only their predictions. The 12 models of notebook 27 were saved only on a cloud machine that is gone. So the 12 models were trained once more with notebook 27's code, and this time the weights are kept (project files, `referee_29/cnn_weights/`). Below: this training against notebook 27's, and the spread over the 12 models.
""")
code("""
INC = pd.read_parquet(OUT / "29_cnn_INCART.parquet")
D2 = pd.read_parquet(OUT / "29_cnn_retrained_DS2.parquet")
P27 = pd.read_parquet(RES / "2026-12-18_incart_strict_27" / "27_predictions_INCART.parquet")
old = P27[P27["method"] == "Ours"].merge(INC[["record", "sample", "pred_ens"]], on=["record", "sample"])
print(f"INCART predictions equal to notebook 27's: {(old['pred'].astype(str) == old['pred_ens'].astype(str)).mean():.2%} of {len(old):,} beats")

def sf1(d, col):
    p, y = d[col].astype(str) == "S", d["label"].astype(str) == "S"
    return 2 * (p & y).sum() / (p.sum() + y.sum())

parts = {"12-model ensemble": "pred_ens", **{f"seed {s} (4 folds)": f"pred_s{s}" for s in (42, 123, 2026)},
         **{f"seed {s} fold {k}": f"pred_s{s}_f{k}" for s in (42, 123, 2026) for k in range(4)}}
rows = [{"part": n, "DS2": sf1(D2, c), "DS2 without 232": sf1(D2[D2["record"] != "232"], c),
         "INCART": sf1(INC, c), "INCART without P15": sf1(INC[INC["patient"] != "P15"], c)} for n, c in parts.items()]
INC_T = pd.DataFrame(rows).set_index("part")
INC_T.to_csv(OUT / "29_incart_cnn_spread.csv")
display(INC_T.round(3))
one = INC_T[INC_T.index.str.contains(" fold ")]
print("12 single models:")
display(one.agg(["min", "max", "mean", "std"]).round(3))

# 95% CI of the ensemble by resampling the 32 patients
pats = sorted(INC["patient"].unique())
g = INC.assign(p=INC["pred_ens"].astype(str) == "S", y=INC["label"].astype(str) == "S")
g["tp"] = g["p"] & g["y"]
M = g.groupby("patient")[["tp", "p", "y"]].sum().loc[pats].to_numpy(float)
rng = np.random.default_rng(20261218)
b = M[rng.integers(0, len(pats), (N_BOOT, len(pats)))].sum(1)
lo, hi = np.percentile(2 * b[:, 0] / (b[:, 1] + b[:, 2]), [2.5, 97.5])
print(f"INCART S-F1, 12-model ensemble: {INC_T.loc['12-model ensemble', 'INCART']:.3f} [{lo:.2f}, {hi:.2f}]")
""")
md("""
## 10. Where do the XGBoost settings come from?

**From the earlier study over all 43 subjects, which includes the DS2 patients.** The repository shows it:

1. The 38 features and the hyperparameters (300 trees, depth 4, learning rate 0.05, ...) are those of notebook 06, the leave-one-subject-out study (run 27 Nov). Notebook 15 copies them ("notebook 06 settings (copied; must stay identical)") and applied them to DS1→DS2 on 8 Dec.
2. The model type was explored before that in `archive/02` on random subject splits of all patients.
3. The *fit* itself is clean: DS2 labels were not used for training, the temperature or the V threshold.

So "settings fixed before DS2 was used" is not accurate, and rule 1 of the strict protocol (DS1 only for every choice) is not met.

**Our CNN has a smaller version of the same problem.** Its "no absolute RR" and "divide by the mean RR" inputs come from notebook 20, which reports designing those features in exploratory DS1→DS2 runs. Choosing the causal version over the whole-record version was done on DS1.
""")
md("""
## 11. What to take from this

* **Holds:** the results without record 202, and the conclusion with or without XGBoost in the Holm family.
* **Weaker:** everything about Zhang. A second run with the same code and seeds removes the pooled drop and the Zhang vs CNN significance.
* **New:** false S alarms separate the methods, although per-record S-F1 mostly does not.
* **To reword:** XGBoost settings were not chosen on DS1 only.

The full list is in `SUMMARY.md` in the results folder.
""")
json.dump({"cells":[{**c,"id":f"c{i:02d}"} for i,c in enumerate(cells)],"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5},open(sys.argv[1] if len(sys.argv) > 1 else "notebooks/29_referee_checks.ipynb","w"),indent=1,ensure_ascii=False)
