"""Builds notebooks/44_other_splits.ipynb. python tests/build_nb44.py"""
from pathlib import Path

import nbformat as nbf

nb, C = nbf.v4.new_notebook(), []
md, code = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip())), lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 44. Would another DS1/DS2 split crown another method?

DS1/DS2 is one of many possible ways to cut the 44 MIT-BIH records into 22 + 22. Here the four exact reproductions are
**retrained on 25 other random, patient-disjoint cuts**, each used in both directions (50 runs). Nothing else changes.

Exploratory, added late. Plan: `docs/PLAN_44_other_splits.md`, committed before any new split was run.

This notebook only analyses the saved counts and runs in about a minute. The training (about 2 hours on 4 CPU cores) is:
```
python -m src.other_splits OUT features
python -m src.other_splits OUT run Wang          # then Mondejar, Saenz, Alforja, Rule
```
""")
code("""
import sys, json
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results" / "2026-12-29_other_splits_44"
M = ["Wang", "Mondejar", "Saenz", "Alforja"]
NAME = {"Wang": "Wang 2020", "Mondejar": "Mondéjar-Guerra 2019", "Saenz": "Saenz-Cogollo 2020", "Alforja": "Alforja & Aban 2026", "Rule": "RR rule"}
D = pd.read_csv(RES / "44_counts.csv", dtype={"record": str})
P = json.load(open(RES / "44_partitions.json"))["A"]
new, ds2 = D[D.run >= 0], D[D.run == -1]
assert len(P) == 25 and new.groupby("method").run.nunique().eq(50).all()
assert new.groupby(["method", "run"]).record.nunique().eq(22).all()
assert new.groupby(["method", "record"]).size().eq(25).all()              # every record is tested 25 times by every method
assert new.groupby(["run", "record"]).beats.nunique().eq(1).all()         # all methods score the same beats
def f1(t): return 2 * t.TP / (2 * t.TP + t.FP + t.FN)
def table(d):
    pooled = f1(d.groupby(["run", "method"])[["TP", "FP", "FN"]].sum()).unstack()
    s = d[d.TP + d.FN > 0]
    per = s.assign(F=f1(s)).groupby(["run", "method"]).F.mean().unstack()
    return {"pooled": pooled, "per record": per}
T, T0 = table(new), table(ds2)
has232 = new[new.record == "232"].run.unique()
print("runs with record 232 in the test half:", len(has232))
""")
md("## 0. Check: DS1 to DS2 gives the known strict results")
code("""
seed = pd.read_csv(ROOT / "results/2026-12-28_seed_test_43/43_joint_table.csv")
display(pd.DataFrame({k: v.loc[-1] for k, v in T0.items()}).loc[M + ["Rule"]].rename(NAME).round(3))
display(seed[seed.set == "DS2"][["method", "pooled S-F1", "per-record S-F1"]].round(3))
""")
md("## 1. Who wins? (primary 1)")
code("""
rng = np.random.default_rng(44)
def winners(t, runs=None):
    t = t.loc[runs if runs is not None else t.index, M]
    w = t.idxmax(axis=1)
    out = pd.DataFrame({"first, %": 100 * w.value_counts(normalize=True).reindex(M, fill_value=0)})
    part = np.array([r // 2 for r in w.index]); ids = np.unique(part)
    B = [w.iloc[np.concatenate([np.flatnonzero(part == p) for p in rng.choice(ids, len(ids))])].value_counts(normalize=True).reindex(M, fill_value=0) for _ in range(2000)]
    lo, hi = np.percentile(100 * np.array(B), [2.5, 97.5], axis=0)
    out["low"], out["high"] = lo, hi
    return out
rows = []
no232 = [r for r in T["pooled"].index if r not in has232]
for score, t in T.items():
    for lab, runs in (("all 50", None), ("232 tested", list(has232)), ("232 in training", no232)):
        rows.append(winners(t, runs).assign(score=score, runs=lab))
W = pd.concat(rows).rename(NAME).reset_index(names="method")
W.to_csv(RES / "44_winners.csv", index=False)
display(W.pivot(index="method", columns=["score", "runs"], values="first, %").loc[[NAME[m] for m in M]].round(0))
top = W[(W.score == "pooled") & (W.runs == "all 50")]["first, %"].max()
print(f"Pooled: most frequent winner first in {top:.0f}% of runs ->", "the split decides the winner" if top < 80 else "one method wins in 80% or more of the runs")
""")
md("## 2. How far does one unchanged method move? (primary 2)")
code("""
rows = []
for score, t in T.items():
    for lab, runs in (("all 50", t.index), ("232 tested", has232), ("232 in training", no232)):
        for m in M + ["Rule"]:
            v = t.loc[runs, m]
            rows.append(dict(score=score, runs=lab, method=NAME[m], DS2=T0[score].loc[-1, m], mean=v.mean(), sd=v.std(), low=v.quantile(.025), high=v.quantile(.975), min=v.min(), max=v.max()))
R = pd.DataFrame(rows); R.to_csv(RES / "44_spread.csv", index=False)
display(R.round(2))
print("published range: 0.20 to 0.84")
""")
md("## 3. Do two splits agree on the order? (secondary 4)")
code("""
def agreement(t, runs=None):
    t = t.loc[runs if runs is not None else t.index, M]
    x = [(stats.kendalltau(t.loc[a], t.loc[b])[0]) for a, b in combinations(t.index, 2) if a // 2 != b // 2]
    return np.mean(x)
flip = lambda t, runs: np.mean([2 * p * (1 - p) for a, b in combinations(M, 2) for p in [(t.loc[runs, a] > t.loc[runs, b]).mean()]])
A = pd.DataFrame([dict(score=s, runs=l, **{"mean Kendall tau": agreement(t, r), "two splits disagree on a pair, %": 100 * flip(t, r)})
                  for s, t in T.items() for l, r in (("all 50", t.index), ("232 tested", has232), ("232 in training", no232))])
A.to_csv(RES / "44_order_agreement.csv", index=False); display(A.round(2))
""")
md("## 4. How many published differences are smaller than the effect of the split? (secondary 5)")
code("""
pub = {"de Chazal 2004": 51.1, "Llamedo 2011": 51.8, "Mar 2011": 47.8, "Lin 2014": 45.5, "Zhang 2014": 49.5, "Garcia 2017": 57.1, "Mondejar 2019": 60.7,
       "Sellami 2019": 44.4, "Niu 2020": 76.6, "Saenz 2020": 73.1, "Wang 2020": 74.3, "Zhang 2021": 84.4, "Alforja 2026": 19.9}
gap = np.array([abs(a - b) / 100 for a, b in combinations(pub.values(), 2)])
t = T["pooled"]
sd = pd.Series({f"{NAME[a]} - {NAME[b]}": (t[a] - t[b]).std() for a, b in combinations(M, 2)}).sort_values()
G = pd.DataFrame([dict(which=w, sd=s, limit=1.96 * s, pairs=int((gap < 1.96 * s).sum()), of=len(gap)) for w, s in (("median pair", sd.median()), ("smallest", sd.min()), ("largest", sd.max()))])
G.to_csv(RES / "44_published_gaps.csv", index=False)
display(sd.round(3).rename("SD of the difference over splits")); display(G.round(3))
""")
md("## 5. Repeated grouped cross-validation: 32 records with S beats instead of 16 (secondary 6)")
code("""
s = new[new.TP + new.FN > 0]
Y = s.assign(F=f1(s)).groupby(["record", "method"]).F.mean().unstack()
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate(np.array(p)[o] * (len(p) - np.arange(len(p))))); return q
def pairs(Y):
    r = []
    for a, b in combinations(M, 2):
        d = Y[a] - Y[b]; h = stats.t.ppf(.975, len(d) - 1) * d.sem()
        r.append(dict(pair=f"{NAME[a]} - {NAME[b]}", records=len(d), diff=d.mean(), low=d.mean() - h, high=d.mean() + h, p_t=stats.ttest_rel(Y[a], Y[b]).pvalue, p_w=stats.wilcoxon(d[d != 0]).pvalue))
    r = pd.DataFrame(r); r["Holm t"], r["Holm Wilcoxon"] = holm(r.p_t), holm(r.p_w); return r
d2 = ds2[ds2.TP + ds2.FN > 0]
Y2 = d2.assign(F=f1(d2)).pivot(index="record", columns="method", values="F")
CV = pd.concat([pairs(Y).assign(test="cross-validation, 32 records"), pairs(Y2).assign(test="DS1 to DS2, 16 records, one seed")])
CV.to_csv(RES / "44_cross_validation_pairs.csv", index=False)
display(Y[M + ["Rule"]].mean().rename(NAME).round(3).rename("mean per-record S-F1, 32 records")); display(CV.round(3))
""")

md("""
## 6. Checks added after seeing the results (not in the plan)

1. **Saenz-Cogollo falls to about 0.10.** Is that the split, or our rule of ranking its 3 features again on every training half?
   `src/other_splits_saenz.py` repeats its 50 runs with the DS1 features kept, and with 6 features (the published number).
2. Do the primary results hold with the best of these variants, or without this method?
3. How much of the spread is only the training seed?
4. Published gaps, using only the 25 runs with record 232 in the test half, as in DS2.
""")
code("""
v = pd.read_csv(RES / "44_saenz_variants.csv", dtype={"record": str})
vp = f1(v.groupby(["run", "variant"])[["TP", "FP", "FN"]].sum()).unstack()
vs = v[v.TP + v.FN > 0]; vr = vs.assign(F=f1(vs)).groupby(["run", "variant"]).F.mean().unstack()
display(pd.concat({"pooled DS2": vp.loc[-1], "pooled, 50 runs": vp.loc[0:].mean(), "SD": vp.loc[0:].std(), "per record, 50 runs": vr.loc[0:].mean()}, axis=1).round(2))
rows = []
for lab, repl in [("as planned", None)] + [("Saenz: " + c, c) for c in vp.columns if c != "ranked again, k = 3"] + [("without Saenz-Cogollo", "drop")]:
    for sc, t, alt in (("pooled", T["pooled"], vp), ("per record", T["per record"], vr)):
        t = t[M].copy()
        if repl == "drop": t = t.drop(columns="Saenz")
        elif repl: t["Saenz"] = alt.loc[0:, repl]
        x = [stats.kendalltau(t.loc[a], t.loc[b])[0] for a, b in combinations(t.index, 2) if a // 2 != b // 2]
        sdd = [(t[a] - t[b]).std() for a, b in combinations(t.columns, 2)]
        k = [(t[a] - t[b])[np.isin(t.index, has232)].std() for a, b in combinations(t.columns, 2)]
        row = dict(version=lab, score=sc, **{NAME[m] + ", first %": 100 * (t.idxmax(axis=1) == m).mean() for m in t.columns}, tau=np.mean(x))
        if sc == "pooled":
            row.update({"gaps below split effect, of 78": int((gap < 1.96 * np.median(sdd)).sum()), "limit": 1.96 * np.median(sdd),
                        "same, 232 tested": int((gap < 1.96 * np.median(k)).sum()), "limit, 232 tested": 1.96 * np.median(k), "same, smallest pair": int((gap < 1.96 * np.min(k)).sum())})
        rows.append(row)
V = pd.DataFrame(rows); V.to_csv(RES / "44_checks.csv", index=False); display(V.round(2))
sd20 = pd.read_csv(RES / "44_seed_sd_DS2.csv"); display(sd20.round(3))
q = pd.DataFrame({NAME[m]: {"standard split": T0["pooled"].loc[-1, m], "share of the 25 runs with 232 tested that score lower, %": 100 * (T["pooled"].loc[has232, m] < T0["pooled"].loc[-1, m]).mean()} for m in M}).T
display(q.round(2))
Z = Y[M].copy()
for c in ("features of DS1, k = 3", "features of DS1, k = 6", "ranked again, k = 6"):
    Z["Saenz"] = vs[(vs.run >= 0) & (vs.variant == c)].assign(F=lambda d: f1(d)).groupby("record").F.mean()
    r = pairs(Z).assign(test="cross-validation, Saenz: " + c); CV = pd.concat([CV, r])
CV.to_csv(RES / "44_cross_validation_pairs.csv", index=False)
print("pairs separated of 6 (Holm):"); display(CV.groupby("test", sort=False)[["Holm t", "Holm Wilcoxon"]].agg(lambda p: int((p < .05).sum())))
""")
md("## Figure")
code("""
col = {"Wang": "#0072B2", "Mondejar": "#D55E00", "Saenz": "#009E73", "Alforja": "#CC79A7"}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
g = np.random.default_rng(0)
for i, m in enumerate(M):
    v = T["pooled"][m]; y = i + g.uniform(-.22, .22, len(v)); k = np.isin(v.index, has232)
    ax[0].scatter(v[k], y[k], s=18, color=col[m], lw=0, alpha=.75, label="232 in the test half" if i == 0 else None)
    ax[0].scatter(v[~k], y[~k], s=18, facecolors="none", edgecolors=col[m], label="232 in the training half" if i == 0 else None)
    ax[0].plot([T0["pooled"].loc[-1, m]] * 2, [i - .38, i + .38], color="k", lw=2, label="standard DS1 to DS2" if i == 0 else None)
v = vp.loc[0:, "features of DS1, k = 3"]; y = 4 + g.uniform(-.22, .22, len(v)); k = np.isin(v.index, has232)
ax[0].scatter(v[k], y[k], s=18, color=".5", lw=0, alpha=.75); ax[0].scatter(v[~k], y[~k], s=18, facecolors="none", edgecolors=".5")
ax[0].plot([vp.loc[-1, "features of DS1, k = 3"]] * 2, [3.62, 4.38], color="k", lw=2)
ax[0].set_yticks(range(5), [NAME[m] for m in M] + ["Saenz, DS1 features kept (check)"]); ax[0].invert_yaxis(); ax[0].set_xlim(0, 1); ax[0].set_xlabel("pooled S-F1, one dot per split"); ax[0].set_title("(a) The same methods on 50 splits", loc="left", fontsize=10)
ax[0].legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.42), ncol=3)
x = W[W.runs == "all 50"].pivot(index="method", columns="score", values="first, %").loc[[NAME[m] for m in M]]
for j, (sc, hatch) in enumerate((("pooled", None), ("per record", "///"))):
    ax[1].barh(np.arange(4) + (j - .5) * .36, x[sc], .34, color=[col[m] for m in M], alpha=1 if j == 0 else .45, hatch=hatch, edgecolor="white")
    for i, v in enumerate(x[sc]): ax[1].text(v + 1, i + (j - .5) * .36, f"{v:.0f}%", va="center", fontsize=8)
ax[1].set_yticks(range(4), []); ax[1].set_ylim(4.5, -.5); ax[1].set_xlim(0, 100); ax[1].set_xlabel("% of splits in which the method is first"); ax[1].set_title("(b) Winner: pooled solid, per record hatched", loc="left", fontsize=10)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(RES / "44_other_splits.pdf"); fig.savefig(RES / "44_other_splits.png", dpi=200, bbox_inches="tight"); plt.show()
""")
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "44_other_splits.ipynb")
