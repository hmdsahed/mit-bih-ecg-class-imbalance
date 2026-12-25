"""Builds notebooks/30_small_records_power_f_class.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 30 — Small records, detectable difference, and class F (DS2)

No training: about one minute on a CPU. Tables are saved in `results/2026-12-25_small_records_power_f_30/`.

| Section | Question |
|---|---|
| 2 | Do the per-record S-F1 tests change if only records with at least 20 or 30 S beats count? |
| 3 | What is the smallest per-record S-F1 difference DS2 can detect with 80% power? |
| 4 | How does class F look with and without record 213? |

**Inputs:** the same saved predictions as notebook 29 (`24_predictions_DS2.parquet`, `15_per_record_primary.csv`, `29_scores_DS2.parquet`).

These analyses were planned **after** the main results were known. Report them as sensitivity analyses.
""")
md("## 1. Setup and check against the paper")
code("""
import os, sys, subprocess
from pathlib import Path

if "google.colab" in sys.modules:
    repo = Path("/content/mit-bih-ecg-class-imbalance")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/hmdsahed/mit-bih-ecg-class-imbalance.git", str(repo)], check=True)
    os.chdir(repo / "notebooks")
REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from IPython.display import display
from src import paired_tests as T

pd.set_option("display.width", 200, "display.max_columns", 40)
RES = REPO_ROOT / "results"
OUT = RES / "2026-12-25_small_records_power_f_30"
OUT.mkdir(exist_ok=True)
N_BOOT, SEED = 10_000, 20261217                            # as notebook 25
DS2, R = T.DS2, len(T.DS2)
S, F = 1, 3                                                # class index in N, S, V, F

P24 = pd.read_parquet(RES / "2026-12-15_reproduce_strict_24" / "24_predictions_DS2.parquet")
P24 = P24[P24["labels"] == "label"]
SC = pd.read_parquet(RES / "2026-12-25_referee_29" / "29_scores_DS2.parquet")

def from_scores(col):
    d = SC[SC[f"pred_{col}"].notna()]
    return T.counts_from_preds(pd.DataFrame({"record": d["record"], "label": d["label"], "pred": d[f"pred_{col}"]}))

NAME = {"Mondejar": "Mondéjar", "Saenz": "Saenz", "Zhang": "Zhang"}
COUNTS = {f"{n} {step}": T.counts_from_preds(P24[(P24["method"] == m) & (P24["step"] == step)])
          for m, n in NAME.items() for step in ("original", "strict")}
COUNTS["CNN"] = from_scores("CNN")
COUNTS["XGBoost"] = T.counts_from_nb15(pd.read_csv(RES / "2026-12-08_ds1_ds2_15" / "15_per_record_primary.csv"))
METHODS = list(COUNTS)

PAPER = {"Mondéjar original": 0.619, "Mondéjar strict": 0.551, "Saenz original": 0.730, "Saenz strict": 0.642,
         "Zhang original": 0.729, "Zhang strict": 0.633, "CNN": 0.510, "XGBoost": 0.204}
for m, v in PAPER.items():
    assert abs(T.pooled(COUNTS[m])["S_F1"] - v) < 0.0006, m
print("PASS: all 8 methods give the pooled S-F1 printed in the paper.")

nS = COUNTS["Mondéjar strict"][:, S, [T.TP, T.FN]].sum(1)
REC_F1 = pd.DataFrame({m: T.f1_from(COUNTS[m])[:, S] for m in METHODS}, index=DS2)
PROTOCOL = [(f"{n} strict", f"{n} original") for n in NAME.values()]
STRICT = ["Mondéjar strict", "Saenz strict", "Zhang strict", "CNN", "XGBoost"]
PAIRS = [(a, b) for i, a in enumerate(STRICT) for b in STRICT[i + 1:]]
""")
md("""
## 2. Tests on records with enough S beats

With 1 to 7 S beats, one beat can move a record's S-F1 a lot. Here only records with at least 20 or 30 S beats count.

The Wilcoxon test has a floor: with *n* records that all agree, the smallest two-sided p is 2 / 2ⁿ. After Holm this floor is multiplied by the number of comparisons. If the floor is above 0.05, **the test cannot be significant whatever the data say**.
""")
code("""
no232 = np.array([r != "232" for r in DS2])
SETS = {}
for cut in (1, 20, 30):
    SETS[f"{cut}+ S beats"] = nS >= cut
    SETS[f"{cut}+ S beats, no 232"] = (nS >= cut) & no232

rows = []
for s, mask in SETS.items():
    n = int(mask.sum())
    p = 2 / 2 ** n
    rows.append({"records used": s, "n": n, "S beats": int(nS[mask].sum()), "records": ", ".join(np.array(DS2)[mask]) if n < 10 else "all with S beats",
                 "smallest p": p, "Holm, 3 protocol tests": min(1, 3 * p), "Holm, 6 pairs": min(1, 6 * p), "Holm, 10 pairs": min(1, 10 * p)})
FLOOR = pd.DataFrame(rows)
FLOOR.to_csv(OUT / "30_smallest_possible_p.csv", index=False)
display(FLOOR.style.hide(axis="index").format(precision=4))

print("Per-record S-F1, records with 20+ S beats")
t = REC_F1[nS >= 20].copy()
t.insert(0, "S beats", nS[nS >= 20])
t.to_csv(OUT / "30_per_record_S_F1_20plus.csv")
display(t.sort_values("S beats", ascending=False).round(2))
""")
code("""
def hodges_lehmann(d):
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return np.median((d[i] + d[j]) / 2)

def run_tests(C, pairs, mask, **info):
    f = {m: T.f1_from(C[m])[mask, S] for m in {x for p in pairs for x in p}}
    out = []
    for a, b in pairs:
        d = f[a] - f[b]
        assert np.isfinite(d).all()
        nz = d[~np.isclose(d, 0)]
        out.append({**info, "A": a, "B": b, "median A": np.median(f[a]), "median B": np.median(f[b]), "typical difference (HL)": hodges_lehmann(d),
                    "A better/worse/same": f"{(nz > 0).sum()}/{(nz < 0).sum()}/{len(d) - len(nz)}", "p": T.signed_rank_p(nz)})
    out = pd.DataFrame(out)
    out["p_holm"] = T.holm(out["p"])
    no_x = (out["B"] != "XGBoost").to_numpy()
    out["p_holm_noXGB"] = np.nan
    out.loc[no_x, "p_holm_noXGB"] = T.holm(out.loc[no_x, "p"])
    return out

TESTS = pd.concat([run_tests(COUNTS, pairs, mask, family=fam, records=s)
                   for fam, pairs in (("protocol", PROTOCOL), ("methods", PAIRS)) for s, mask in SETS.items()], ignore_index=True)
TESTS.to_csv(OUT / "30_tests_by_S_count.csv", index=False)

# the rows with all S records must equal notebook 29
old = pd.read_csv(RES / "2026-12-25_referee_29" / "29_tests_S_F1.csv")
for new_set, old_set in (("1+ S beats", "full"), ("1+ S beats, no 232", "no 232")):
    x = TESTS[TESTS["records"] == new_set].merge(old[old["set"] == old_set], on=["family", "A", "B"])
    assert len(x) == 13 and np.allclose(x["p"], x["p_wilcoxon"]) and np.allclose(x["p_holm"], x["p_wilcoxon_holm"])
print("PASS: with all S records the p-values equal notebook 29.")

for fam in ("protocol", "methods"):
    print(fam)
    display(TESTS[TESTS["family"] == fam].drop(columns="family").style.hide(axis="index").format(precision=3))
print("Significant after Holm:")
for (fam, s), t in TESTS.groupby(["family", "records"], sort=False):
    for c in ("p_holm", "p_holm_noXGB") if fam == "methods" else ("p_holm",):
        print(f"  {fam:9s} {s:24s} {c:13s}", [f"{a} vs {b}" for a, b in t.loc[t[c] < 0.05, ["A", "B"]].to_numpy()])
""")
md("""
Notebook 29 showed that Zhang changes between training runs, so its two important comparisons are repeated with the Colab run.
""")
code("""
ALT = {**COUNTS, "Zhang strict": from_scores("Zhang_strict_colab"), "Zhang original": from_scores("Zhang_original_colab")}
rows = []
for run, C in (("paper", COUNTS), ("Colab", ALT)):
    for s, mask in SETS.items():
        for fam, pairs in (("protocol", PROTOCOL), ("methods", PAIRS)):
            t = run_tests(C, pairs, mask, run=run, records=s)
            rows.append(t[(t["A"] == "Zhang strict") & t["B"].isin(["Zhang original", "CNN"])])
RERUN = pd.concat(rows, ignore_index=True)
RERUN.to_csv(OUT / "30_zhang_two_runs.csv", index=False)
display(RERUN.sort_values(["B", "run"], ascending=False, kind="stable").style.hide(axis="index").format(precision=3))
""")
md("""
## 3. Smallest difference DS2 can detect (80% power)

**How.** For each comparison we take the real spread of the per-record S-F1 differences, add a true difference δ, draw new sets of records, and run the same Wilcoxon test. The answer is the δ that is found in 80% of 20,000 simulated studies.

**Assumptions**
1. δ is the same in every record, and records are independent.
2. The spread around δ is the one seen in DS2, made symmetric (random signs). `normal` replaces it by a normal distribution with the same SD.
3. Two-sided α = 0.05 for one test, or 0.05 / m for the first step of Holm with m tests. The second is the strictest case.
4. The spread itself is estimated from few records. `range` repeats the normal version at the ends of the 95% CI of the SD.

This does not use the observed difference as the true one ("post-hoc power" does, and it only repeats the p-value).
""")
code("""
N_SIM = 20_000
rng = np.random.default_rng(20261225)

def critical(n, alpha):
    # smallest |T+ - T-| that the exact test rejects; None if no result can reach alpha
    pmf = np.array([1.0])
    for r in range(1, n + 1):
        nxt = np.zeros(len(pmf) + r)
        nxt[:len(pmf)] += pmf / 2
        nxt[r:] += pmf / 2
        pmf = nxt
    t = np.abs(2 * np.arange(len(pmf)) - n * (n + 1) // 2)
    good = [v for v in np.unique(t) if pmf[t >= v].sum() <= alpha + 1e-12]
    return min(good) if good else None

def power(noise, delta, crit):
    d = noise + delta
    rk = np.argsort(np.argsort(np.abs(d), axis=1), axis=1) + 1
    return np.mean(np.abs((np.sign(d) * rk).sum(1)) >= crit)

def smallest_delta(noise, alpha, target=0.80):
    crit = critical(noise.shape[1], alpha)
    if crit is None:
        return np.nan
    lo, hi = 0.0, 1.0
    if power(noise, hi, crit) < target:
        return np.inf
    for _ in range(11):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if power(noise, mid, crit) >= target else (mid, hi)
    return hi

# checks: the exact test keeps its level, and the critical value agrees with the test used in the paper
z = rng.normal(size=(N_SIM, 16))
print("false positives at alpha 0.05 with delta = 0:", round(power(z, 0, critical(16, 0.05)), 3))
for x in rng.normal(0.5, 1, (20, 12)):
    t = abs((np.sign(x) * stats.rankdata(np.abs(x))).sum())
    assert (t >= critical(12, 0.05)) == (T.signed_rank_p(x) <= 0.05)
print("PASS: same decisions as the paper's test.")
""")
code("""
def noise_like(d, n):
    e = d - hodges_lehmann(d)
    x = rng.choice(e, (N_SIM, n)) * rng.choice([-1, 1], (N_SIM, n))
    return x + rng.normal(0, 1e-7, x.shape)                 # breaks ties

rows = []
for fam, pairs, m in (("protocol", PROTOCOL, 3), ("methods", PAIRS, 10)):
    for s in ("1+ S beats", "1+ S beats, no 232", "20+ S beats", "30+ S beats"):
        mask = SETS[s]
        n = int(mask.sum())
        z = rng.normal(size=(N_SIM, n))
        k = {a: smallest_delta(z / 4, a) * 4 for a in (0.05, 0.05 / m)}      # detectable delta in SD units
        for a, b in pairs:
            d = (REC_F1[a] - REC_F1[b]).to_numpy()[mask]
            sd = d.std(ddof=1)
            sd_lo, sd_hi = sd * np.sqrt((n - 1) / stats.chi2.ppf([0.975, 0.025], n - 1))
            e = noise_like(d, n)
            rows.append({"family": fam, "records": s, "n": n, "A": a, "B": b, "SD of differences": sd, "observed (HL)": hodges_lehmann(d),
                         "detectable, one test": smallest_delta(e, 0.05), "detectable, Holm": smallest_delta(e, 0.05 / m),
                         "normal, one test": k[0.05] * sd, "normal, Holm": k[0.05 / m] * sd,
                         "range low, one test": k[0.05] * sd_lo, "range high, one test": k[0.05] * sd_hi,
                         "records needed for 0.10, one test": int(np.ceil((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) ** 2 * (sd / 0.10) ** 2 / (3 / np.pi)))})
MDD = pd.DataFrame(rows)
MDD.to_csv(OUT / "30_detectable_difference.csv", index=False)
print("inf = above 1.0; nan = impossible at this size (see the floor in section 2)")
for fam in ("protocol", "methods"):
    print(fam)
    display(MDD[MDD["family"] == fam].drop(columns="family").style.hide(axis="index").format(precision=2))
print("Median over comparisons")
display(MDD.groupby(["family", "records"], sort=False)[["detectable, one test", "detectable, Holm", "normal, one test", "normal, Holm"]].agg(["min", "median", "max"]).round(2).T)
""")
md("""
## 4. Class F with and without record 213

Record 213 holds almost all F beats of DS2. `F false alarms` are beats wrongly called F. The CI resamples the 22 records.

Without 213 only 26 F beats in 6 records are left. A CI of [0.00, 0.00] there does not mean certainty: resampling cannot create hits that were never seen.
""")
code("""
nF = COUNTS["Mondéjar strict"][:, F, [T.TP, T.FN]].sum(1)
print("F beats per record:", {r: int(n) for r, n in sorted(zip(DS2, nF), key=lambda x: -x[1]) if n}, f"| 213 holds {nF[DS2.index('213')] / nF.sum():.1%} of {nF.sum()}")

no213 = np.array([r != "213" for r in DS2])
WB = np.stack([np.bincount(x, minlength=R) for x in np.random.default_rng(SEED).integers(0, R, (N_BOOT, R))]).astype(float)

def ci(C, mask):
    b = (WB[:, mask] @ C[mask, F].astype(float))
    ok = b[:, T.TP] + b[:, T.FN] > 0
    f = 2 * b[ok, T.TP] / (2 * b[ok, T.TP] + b[ok, T.FP] + b[ok, T.FN])
    return "[{:.2f}, {:.2f}]".format(*np.percentile(f, [2.5, 97.5]))

rows = []
for m in METHODS:
    for s, mask in (("full", np.ones(R, bool)), ("no 213", no213)):
        c, p = COUNTS[m][mask, F].sum(0), T.pooled(COUNTS[m], mask)
        rows.append({"method": m, "set": s, "F found": f"{c[T.TP]}/{c[T.TP] + c[T.FN]}", "F false alarms": int(c[T.FP]), "F Se (%)": p["F_Se"], "F +P (%)": p["F_+P"],
                     "F-F1": p["F_F1"], "95% CI": ci(COUNTS[m], mask), "macro-F1": p["macro_F1"], "macro-F1 without class F": np.mean([p["N_F1"], p["S_F1"], p["V_F1"]])})
FT = pd.DataFrame(rows)
FT.to_csv(OUT / "30_F_with_without_213.csv", index=False)
display(FT.style.hide(axis="index").format(precision=3, na_rep="none called F"))
""")
code("""
# What are the F beats called instead? (XGBoost: refitted model of notebook 29)
COL = {"Mondéjar original": "Mondejar_original", "Mondéjar strict": "Mondejar_strict", "Saenz original": "Saenz_original", "Saenz strict": "Saenz_strict",
       "Zhang original": "Zhang_original", "Zhang strict": "Zhang_strict", "CNN": "CNN", "XGBoost": "XGB"}
f = SC[SC["label"].astype(str) == "F"]
rows = [{"method": m, "F beats from": g, **{f"called {k}": int((x[f"pred_{c}"].astype(str) == k).sum()) for k in "NSVF"}}
        for m, c in COL.items() for g, x in (("213", f[f["record"].astype(str) == "213"]), ("other records", f[f["record"].astype(str) != "213"]))]
CALLED = pd.DataFrame(rows)
CALLED.to_csv(OUT / "30_F_called_as.csv", index=False)
display(CALLED.style.hide(axis="index"))
""")
md("""
## 5. What to take from this

* **20+ S beats (8 records):** only Zhang's protocol drop stays significant. At 30+ (6 records) no result can be significant after Holm.
* **Detectable difference:** 0.11 to 0.23 for a protocol effect and 0.14 to 0.30 between methods (one test, all 16 records). "Not significant" does not mean "equal".
* **Class F:** without record 213 no method finds more than 1 of the 26 F beats.

What the paper should say is in `SUMMARY.md` in the results folder.
""")

nb = nbf.v4.new_notebook(cells=cells)
for i, c in enumerate(nb.cells):
    c["id"] = f"c{i:02d}"
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "30_small_records_power_f_class.ipynb"
nbf.write(nb, out)
print("wrote", out)
