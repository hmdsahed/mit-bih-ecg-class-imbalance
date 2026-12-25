"""Builds notebooks/32_second_referee_checks.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 32 — Checks for the second referee report (DS2, INCART, SVDB)

Uses saved predictions; no neural network is trained. About 6 minutes on a 4-core CPU. Tables: `results/2026-12-25_referee2_32/`.

| Section | Referee's point |
|---|---|
| 2 | Is the F1 on record 232 (and INCART P15) better than calling every beat S? |
| 3 | Which RR window does strict Saenz-Cogollo use, and who uses the next RR interval? |
| 4 | One primary analysis, one comparison family |
| 5 | A mixed-effects model, with the records that have no S beats |
| 6 | Which conclusions survive without the Zhang model? |
| 7 | SVDB: is it the number of records or the spread of S beats? |
| 8 | Leads, number of beats, SVDB alignment |

All of this was planned **after** the results were known: exploratory, except where section 4 says otherwise.
""")
md("## 1. Setup and check against the paper")
code("""
import os, sys, subprocess, warnings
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
from src import config as cfg, glmm
from src import paired_tests as T

pd.set_option("display.width", 200, "display.max_columns", 40)
RES = REPO_ROOT / "results"
OUT = RES / "2026-12-25_referee2_32"
OUT.mkdir(exist_ok=True)
DS2, S = T.DS2, 1
TP, FP, FN = T.TP, T.FP, T.FN
SEED = 20261225

def show(t, p=3):
    display(t.style.hide(axis="index").format(precision=p, na_rep="-"))

def counts(d, pred, records):
    d = d[d[pred].notna()]
    return T.counts_from_preds(pd.DataFrame({"record": d["record"], "label": d["label"], "pred": d[pred]}), records)

P24 = pd.read_parquet(RES / "2026-12-15_reproduce_strict_24" / "24_predictions_DS2.parquet").query("labels == 'label'")
SC = pd.read_parquet(RES / "2026-12-25_referee_29" / "29_scores_DS2.parquet")
P31 = pd.read_parquet(RES / "2026-12-25_svdb_strict_31" / "31_predictions.parquet")
P27 = pd.read_parquet(RES / "2026-12-18_incart_strict_27" / "27_predictions_INCART.parquet")

# DS2: (records, class, [TP, FP, FN]). Two CNNs exist: notebook 23 (paper's DS2 tables) and notebook 27 (paper's INCART and SVDB)
DS = {f"{n} {step}": counts(P24[(P24["method"] == m) & (P24["step"] == step)], "pred", DS2)
      for m, n in (("Mondejar", "Mondéjar"), ("Saenz", "Saenz"), ("Zhang", "Zhang")) for step in ("original", "strict")}
DS["CNN (nb23)"] = counts(SC, "pred_CNN", DS2)
DS["CNN (nb27)"] = counts(P31[P31["db"] == "DS2"], "pred_CNN", DS2)
DS["XGBoost"] = T.counts_from_nb15(pd.read_csv(RES / "2026-12-08_ds1_ds2_15" / "15_per_record_primary.csv"))

SVP = P31[P31["db"] == "SVDB"]
SV_REC = sorted(SVP["record"].astype(str).unique())
KEY = {"Mondejar": "Mondéjar strict", "Saenz": "Saenz strict", "Zhang": "Zhang strict", "CNN": "CNN (nb27)"}
SV = {n: counts(SVP, f"pred_{k}", SV_REC) for k, n in KEY.items()}
IN_REC = sorted(P27["record"].astype(str).unique())
INC = {n: counts(P27[P27["method"] == k], "pred", IN_REC) for k, n in (("Mondejar", "Mondéjar strict"), ("Saenz", "Saenz strict"), ("Zhang", "Zhang strict"), ("Ours", "CNN (nb27)"))}

PAPER = {"Mondéjar original": .619, "Mondéjar strict": .551, "Saenz original": .730, "Saenz strict": .642, "Zhang original": .729,
         "Zhang strict": .633, "CNN (nb23)": .510, "CNN (nb27)": .469, "XGBoost": .204}
for m, v in PAPER.items():
    assert abs(T.pooled(DS[m])["S_F1"] - v) < 0.0006, m
for m, v in {"Mondéjar strict": .45, "CNN (nb27)": .33, "Saenz strict": .21, "Zhang strict": .15}.items():
    assert abs(T.pooled(SV[m])["S_F1"] - v) < 0.006, m
print("PASS: pooled S-F1 on DS2 and SVDB equals notebooks 24, 27 and 31.")
""")
md("""
## 2. Record 232 against "call every beat S"

Record 232 has 1,382 S beats and 398 N beats, so calling every beat S already gives a high F1. `specificity` = share of the non-S beats **not** called S. `balanced accuracy` = mean of Se and specificity (0.5 for the all-S rule).
""")
code("""
def s_table(C, idx, **info):
    rows = []
    for m, c in C.items():
        c = c[idx].sum(0)
        tp, fp, fn = c[S]
        neg = int(c[:, [TP, FN]].sum() - tp - fn)
        rows.append({"method": m, "S found": tp, "S beats": tp + fn, "non-S called S": fp, "non-S beats": neg, "Se": tp / (tp + fn),
                     "+P": tp / (tp + fp) if tp + fp else np.nan, "specificity": 1 - fp / neg, "F1": 2 * tp / (2 * tp + fp + fn)})
    n, neg = rows[0]["S beats"], rows[0]["non-S beats"]
    rows.append({"method": "every beat S", "S found": n, "S beats": n, "non-S called S": neg, "non-S beats": neg, "Se": 1, "+P": n / (n + neg), "specificity": 0, "F1": 2 * n / (2 * n + neg)})
    t = pd.DataFrame(rows)
    t["balanced accuracy"] = (t["Se"] + t["specificity"]) / 2
    t["F1 minus all-S"] = t["F1"] - t["F1"].iloc[-1]
    return t.assign(**info)

i232 = [DS2.index("232")]
T232 = s_table(DS, i232, set="DS2 record 232")
print("Record 232"); show(T232.drop(columns="set"))

pat = P27.drop_duplicates("record").set_index("record")["patient"]
ip15 = [i for i, r in enumerate(IN_REC) if pat[r] == "P15"]
T15 = s_table(INC, ip15, set="INCART P15")
print("INCART patient P15 (records", ", ".join(IN_REC[i] for i in ip15) + ")"); show(T15.drop(columns="set"))
pd.concat([T232, T15]).to_csv(OUT / "32_record_232_and_P15.csv", index=False)
""")
code("""
# What would the pooled score be if the method's answers in that record were replaced by "every beat S"?
def replaced(C, idx):
    rows = []
    for m, c in C.items():
        rest = np.delete(c, idx, 0).sum(0)[S]
        own = c[idx].sum(0)
        n, tot = own[S, TP] + own[S, FN], own[:, [TP, FN]].sum()
        f = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn)
        rows.append({"method": m, "pooled S-F1": f(*c.sum(0)[S]), "with all-S answers there": f(rest[TP] + n, rest[FP] + tot - n, rest[FN]), "without it": f(*rest)})
    return pd.DataFrame(rows)

R1, R2 = replaced(DS, i232), replaced(INC, ip15)
print("DS2, record 232"); show(R1)
print("INCART, P15"); show(R2)
pd.concat([R1.assign(set="DS2 record 232"), R2.assign(set="INCART P15")]).to_csv(OUT / "32_replaced_by_all_S.csv", index=False)
""")
md("""
## 3. RR windows and the next RR interval (from the code)

| Method | Average RR, original | Average RR, strict | Next RR interval used? |
|---|---|---|---|
| Mondéjar-Guerra 2019 | whole recording | last 5 min (each of the 4 RR features is divided by its own mean) | yes, both versions |
| Saenz-Cogollo 2020 | last 32 beats | **last 32 beats (unchanged)** | original: yes (`RR+1/RR0` is its 4th feature); **strict: no** |
| Zhang 2021 re-implementation | whole recording | last 5 min | no (but the beat window ends 0.28 s after the R peak) |
| CNN | - | last 5 min | yes |
| XGBoost | - | median of the previous 10 beats | yes |

* Code: `src/repro/saenz.py` (`Buf(32)`), `src/repro/mondejar.py` (`rr_matrix`), `src/repro/zhang.py` (`rr_inputs`), `src/strict_models.py` (`cnn_record`), `src/features.py`.
* Saenz-Cogollo: only **one** protocol factor changed, the number of features (6 to 3). Features, window, labels, forest and seed are the same. But the 3 dropped features include the only one that looks ahead.
* Its 32-beat buffer also runs on from one record to the next (as in the authors' code), so the first beats of a record are normalised partly with another patient's beats.

The next cell checks which dropped feature matters. It fits the same forest on DS1 with other feature sets and scores DS2, so it is a diagnosis, not a new result to report as performance.
""")
code("""
cache, f_csv = cfg.DATA_DIR / "cache_nb24" / "saenz_features.parquet", OUT / "32_saenz_features.csv"
if cache.exists():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import mutual_info_classif
    D = pd.read_parquet(cache)
    feats = [c for c in D.columns if c not in ("record", "sample", "symbol", "their_label")]
    rec, y = D["record"].astype(str).to_numpy(), D["their_label"].to_numpy()
    tr, te = np.isin(rec, [str(r) for r in cfg.DS1]), np.isin(rec, DS2)
    nsv = tr & np.isin(y, ["N", "S", "V"])
    mi = mutual_info_classif(D.loc[nsv, feats].to_numpy(), pd.Series(y[nsv]).map({"N": 0, "S": 1, "V": 2}).to_numpy(), random_state=42)
    rank = [str(x) for x in np.array(feats)[np.argsort(mi)[-1:0:-1]]]
    print("feature order on DS1:", rank[:6])
    sets = {f"top {k}": rank[:k] for k in range(1, 7)}
    sets["top 6 without RR+1/RR0"] = [x for x in rank[:6] if x != "RR+1/RR0"]
    sets["top 3 plus RR+1/RR0"] = rank[:3] + ["RR+1/RR0"]
    lab = pd.Series(np.where(np.isin(y, ["N", "S", "V", "F"]), y, None))
    rows = []
    for name, cols in sets.items():
        p = RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=-1).fit(D.loc[tr, cols].to_numpy(), y[tr]).predict(D.loc[te, cols].to_numpy())
        q = SC[["record", "sample", "label"]].astype({"record": str}).merge(pd.DataFrame({"record": rec[te], "sample": D["sample"].to_numpy()[te], "pred": p}), on=["record", "sample"])
        c = counts(q, "pred", DS2)
        k = np.array([r != "232" for r in DS2])
        rows.append({"features": name, "list": ", ".join(cols), "S-F1": T.pooled(c)["S_F1"], "S-F1 without 232": T.pooled(c, k)["S_F1"], "S found": T.pooled(c)["S_found"], "false S alarms": T.pooled(c)["S_false_alarms"]})
    SF = pd.DataFrame(rows)
    assert np.allclose(SF.set_index("features").loc[["top 6", "top 3"], "S-F1"], [.7296, .6422], atol=5e-4)
    SF.to_csv(f_csv, index=False)
SF = pd.read_csv(f_csv)
show(SF)
""")
md("""
## 4. One primary analysis, one comparison family

**Proposal for the paper.** It is the plan that was committed for SVDB before any model was run there (notebook 31), now used on DS2 too:

* **Primary:** per-record S-F1, all records with S beats, Wilcoxon signed-rank test, **6 pairs of the 4 strict models**, Holm over 6, α = 0.05.
* **Protocol effect:** same test, 3 pairs (strict minus original), its own Holm family.
* XGBoost is left out: its features were chosen on data that included the DS2 patients.
* Everything else is **exploratory**: without 232 or 202, 20+ S beats, permutation test, PR-AUC, false alarms, V-F1, macro-F1, mixed model.

On DS2 this choice was made after seeing the results, so only the SVDB test was truly fixed in advance.
""")
code("""
M4 = lambda cnn: ["Mondéjar strict", "Saenz strict", "Zhang strict", cnn]
pairs_of = lambda ms: [(a, b) for i, a in enumerate(ms) for b in ms[i + 1:]]
PROT = [(f"{n} strict", f"{n} original") for n in ("Mondéjar", "Saenz", "Zhang")]

def hl(d):
    i, j = np.triu_indices(len(d))
    return np.median((d[i] + d[j]) / 2)

def wilcoxon_table(C, pairs, mask=None, **info):
    rows = []
    for a, b in pairs:
        fa, fb = T.f1_from(C[a])[:, S], T.f1_from(C[b])[:, S]
        ok = np.isfinite(fa) & np.isfinite(fb) & (True if mask is None else mask)
        d = (fa - fb)[ok]
        nz = d[~np.isclose(d, 0)]
        rows.append({**info, "A": a, "B": b, "records": int(ok.sum()), "typical difference": hl(d), "A better/worse": f"{(nz > 0).sum()}/{(nz < 0).sum()}", "p": T.signed_rank_p(nz)})
    t = pd.DataFrame(rows)
    t["p_holm"] = T.holm(t["p"])
    return t

no232 = np.array([r != "232" for r in DS2])
PRIM = pd.concat([wilcoxon_table(DS, PROT, set="DS2", family="protocol (3)"),
                  wilcoxon_table(DS, pairs_of(M4("CNN (nb23)")), set="DS2", family="methods (6), CNN of nb23"),
                  wilcoxon_table(DS, pairs_of(M4("CNN (nb27)")), set="DS2", family="methods (6), CNN of nb27"),
                  wilcoxon_table(SV, pairs_of(M4("CNN (nb27)")), set="SVDB", family="methods (6), CNN of nb27")], ignore_index=True)
old = pd.read_csv(RES / "2026-12-25_svdb_strict_31" / "31_primary_tests.csv")
print("notebook 31, number of rows and significant pairs:", len(old), "| here SVDB:", int((PRIM.loc[PRIM["set"] == "SVDB", "p_holm"] < .05).sum()), "DS2 (nb27 CNN):", int((PRIM.loc[(PRIM["set"] == "DS2") & PRIM["family"].str.contains("nb27"), "p_holm"] < .05).sum()))
PRIM["significant"] = PRIM["p_holm"] < 0.05
PRIM.to_csv(OUT / "32_primary_analysis.csv", index=False)
show(PRIM)
""")
md("""
**V-F1 and macro-F1 (exploratory).** Same test and same 6 pairs, Holm over 6 within each metric and record set. As in notebook 25: a record counts for V-F1 if it has V beats; its macro-F1 is the mean F1 over the classes it contains, so all 22 records count.
""")
code("""
tester = T.PairedTester(len(DS2), 10_000, 20_000, 20261217)             # as notebooks 25 and 29
rows = []
for cnn in ("CNN (nb23)", "CNN (nb27)"):
    for s, m in (("DS2", np.ones(22, bool)), ("DS2 without 232", no232)):
        for a, b in pairs_of(M4(cnn)):
            for r in tester.test(DS[a], DS[b], m, a, b):
                rows.append({"family": f"methods (6), {cnn}", "set": s, "metric": r["metric"], "A": a, "B": b, "pooled A": r["A_value"], "pooled B": r["B_value"], "pooled difference": r["delta"],
                             "ci_low": r["ci_low"], "ci_high": r["ci_high"], "A better/worse/same": f"{r['records_A_better']}/{r['records_B_better']}/{r['records_tied']}", "p": r["p_wilcoxon"]})
VM = pd.DataFrame(rows)
VM["p_holm"] = VM.groupby(["family", "set", "metric"])["p"].transform(lambda x: T.holm(x))
s1 = VM[(VM["metric"] == "S_F1") & (VM["set"] == "DS2")]
assert np.allclose(s1["p_holm"], PRIM[(PRIM["set"] == "DS2") & PRIM["family"].str.startswith("methods")]["p_holm"]), "S-F1 must equal the primary table"
VM = VM[VM["metric"] != "S_F1"]
VM.to_csv(OUT / "32_V_and_macro_F1.csv", index=False)
show(VM)
""")
code("""
# Smallest per-record difference found with 80% power, for this family of 6 (method of notebook 30)
N_SIM, rng = 20_000, np.random.default_rng(SEED)

def critical(n, alpha):
    pmf = np.array([1.0])
    for r in range(1, n + 1):
        nxt = np.zeros(len(pmf) + r); nxt[:len(pmf)] += pmf / 2; nxt[r:] += pmf / 2; pmf = nxt
    t = np.abs(2 * np.arange(len(pmf)) - n * (n + 1) // 2)
    return min(v for v in np.unique(t) if pmf[t >= v].sum() <= alpha + 1e-12)

def detectable(d, alpha):
    n, e = len(d), d - hl(d)
    x = rng.choice(e, (N_SIM, n)) * rng.choice([-1, 1], (N_SIM, n)) + rng.normal(0, 1e-7, (N_SIM, n))
    crit, lo, hi = critical(n, alpha), 0.0, 1.0
    for _ in range(11):
        mid = (lo + hi) / 2
        y = x + mid
        rk = np.argsort(np.argsort(np.abs(y), 1), 1) + 1
        lo, hi = (lo, mid) if np.mean(np.abs((np.sign(y) * rk).sum(1)) >= crit) >= 0.8 else (mid, hi)
    return hi

rows = []
for name, C, cnn in (("DS2, CNN of nb23", DS, "CNN (nb23)"), ("DS2, CNN of nb27", DS, "CNN (nb27)"), ("SVDB", SV, "CNN (nb27)")):
    for a, b in pairs_of(M4(cnn)):
        d = T.f1_from(C[a])[:, S] - T.f1_from(C[b])[:, S]
        d = d[np.isfinite(d)]
        rows.append({"set": name, "A": a, "B": b, "records": len(d), "SD of differences": d.std(ddof=1), "one test": detectable(d, .05), "Holm, first step (6 pairs)": detectable(d, .05 / 6)})
MDD = pd.DataFrame(rows)
MDD.to_csv(OUT / "32_detectable_difference.csv", index=False)
display(MDD.groupby("set", sort=False)[["SD of differences", "one test", "Holm, first step (6 pairs)"]].agg(["min", "max"]).round(2))
""")
md("""
## 5. Mixed-effects model

Per-record S-F1 gives a record with 1 S beat the same vote as one with 1,382, and it cannot use records without S beats. The mixed model (`src/glmm.py`) handles both. Two outcomes, each a logistic model with a random effect for every record and method:

* **detection:** of the S beats in a record, how many are called S? (16 records on DS2, 73 on SVDB)
* **false alarms:** of the non-S beats in a record, how many are called S? (**all** records: 22 and 78)

`OR` = odds ratio A / B: above 1 for detection means A finds more S beats; above 1 for false alarms means A raises more. `rate` = the value in a typical record. Holm within each outcome.

With so few records the model's p-value is only approximate, so the second cell repeats it by swapping the two methods at random within records. A difference counts when both agree.
""")
code("""
from joblib import Parallel, delayed

def outcome(C, m, which):
    c = C[m]
    nS, n = c[:, S, [TP, FN]].sum(1), c[:, :, [TP, FN]].sum((1, 2))
    return (c[:, S, TP], nS) if which == "detection" else (c[:, S, FP], n - nS)

def glmm_table(C, pairs, mask=None, **info):
    mask = slice(None) if mask is None else mask
    out = []
    for w in ("detection", "false alarms"):
        jobs = []
        for a, b in pairs:
            (ka, na), (kb, nb) = outcome(C, a, w), outcome(C, b, w)
            n = np.maximum(na, nb)                               # a few edge beats have no Zhang or CNN prediction
            jobs.append((ka[mask], kb[mask], n[mask]))
        r = Parallel(n_jobs=4)(delayed(glmm.paired_test)(*j) for j in jobs)
        t = pd.DataFrame([{**info, "outcome": w, "A": a, "B": b, **x} for (a, b), x in zip(pairs, r)])
        t["p_holm"] = T.holm(t["p"])
        out.append(t)
    return pd.concat(out, ignore_index=True)

GL = pd.concat([glmm_table(DS, PROT, set="DS2", family="protocol"), glmm_table(DS, PROT, no232, set="DS2 without 232", family="protocol"),
                glmm_table(DS, pairs_of(M4("CNN (nb23)")), set="DS2", family="methods, CNN of nb23"),
                glmm_table(DS, pairs_of(M4("CNN (nb27)")), set="DS2", family="methods, CNN of nb27"),
                glmm_table(DS, pairs_of(M4("CNN (nb23)")), no232, set="DS2 without 232", family="methods, CNN of nb23"),
                glmm_table(SV, pairs_of(M4("CNN (nb27)")), set="SVDB", family="methods, CNN of nb27")], ignore_index=True)
GL.to_csv(OUT / "32_mixed_model.csv", index=False)
show(GL[["set", "family", "outcome", "A", "B", "records", "rate_A", "rate_B", "or", "or_lo", "or_hi", "p", "p_holm"]])
""")
code("""
# Is the p-value honest with so few records? Second p-value from swapping the two methods at random within records
def swapped(C, a, b, w, seed):
    (ka, na), (kb, nb) = outcome(C, a, w), outcome(C, b, w)
    f = np.random.default_rng(seed).random(len(ka)) < 0.5
    return glmm.paired_test(np.where(f, kb, ka), np.where(f, ka, kb), np.maximum(na, nb))["p"]

N_SWAP, rows = 499, []
for fam, pairs in (("protocol", PROT), ("methods, CNN of nb23", pairs_of(M4("CNN (nb23)")))):
    for w in ("detection", "false alarms"):
        for a, b in pairs:
            q = np.array(Parallel(n_jobs=4)(delayed(swapped)(DS, a, b, w, s) for s in range(N_SWAP)))
            real = GL[(GL["set"] == "DS2") & (GL["family"] == fam) & (GL["A"] == a) & (GL["B"] == b) & (GL["outcome"] == w)].iloc[0]
            rows.append({"family": fam, "outcome": w, "A": a, "B": b, "p, model": real["p"], "p, swaps": (1 + np.sum(q <= real["p"] + 1e-12)) / (1 + N_SWAP),
                         "Holm, model": real["p_holm"], "share of swapped p < 0.05": np.mean(q < .05)})
CAL = pd.DataFrame(rows)
CAL["Holm, swaps"] = CAL.groupby(["family", "outcome"])["p, swaps"].transform(lambda x: T.holm(x))
CAL.to_csv(OUT / "32_mixed_model_check.csv", index=False)
show(CAL)
""")
md("""
## 6. What is left without the Zhang model?

The same analyses with Mondéjar-Guerra, Saenz-Cogollo and the CNN only: 3 pairs, Holm over 3; the protocol effect has 2 pairs.
""")
code("""
M3 = lambda cnn: ["Mondéjar strict", "Saenz strict", cnn]
P2 = PROT[:2]
wx = pd.concat([wilcoxon_table(DS, P2, set="DS2", family="protocol"), wilcoxon_table(DS, P2, no232, set="DS2 without 232", family="protocol"),
                wilcoxon_table(DS, pairs_of(M3("CNN (nb23)")), set="DS2", family="methods"), wilcoxon_table(DS, pairs_of(M3("CNN (nb27)")), set="DS2", family="methods"),
                wilcoxon_table(DS, pairs_of(M3("CNN (nb23)")), no232, set="DS2 without 232", family="methods"), wilcoxon_table(DS, pairs_of(M3("CNN (nb27)")), no232, set="DS2 without 232", family="methods"),
                wilcoxon_table(SV, pairs_of(M3("CNN (nb27)")), set="SVDB", family="methods")], ignore_index=True)
print("Per-record S-F1 (Wilcoxon)"); show(wx)

# permutation test on pooled S-F1 and false S alarms, protocol effect
tester = T.PairedTester(len(DS2), 10_000, 20_000, 20261217)             # as notebooks 25 and 29
rows = []
for s, m in (("DS2", np.ones(22, bool)), ("DS2 without 232", no232)):
    for a, b in P2:
        r = tester.test(DS[a], DS[b], m, a, b)[0]
        d = (DS[a][:, S, FP] - DS[b][:, S, FP])[m].astype(float)
        rows.append({"set": s, "A": a, "B": b, "pooled drop": r["delta"], "CI": f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]", "p permutation": r["p_perm"], "false alarms more/fewer": f"{(d > 0).sum()}/{(d < 0).sum()}", "p false alarms": T.signed_rank_p(d[d != 0])})
pr = pd.DataFrame(rows)
for c in ("p permutation", "p false alarms"):
    pr[c + ", Holm"] = pr.groupby("set")[c].transform(lambda x: T.holm(x))
print("Protocol effect, other tests"); show(pr)
rows = []
for s, C, cnn in (("DS2", DS, "CNN (nb23)"), ("DS2", DS, "CNN (nb27)"), ("SVDB", SV, "CNN (nb27)")):
    t = pd.DataFrame([{"set": s, "A": a, "B": b, "p": T.signed_rank_p((lambda d: d[d != 0])((C[a][:, S, FP] - C[b][:, S, FP]).astype(float)))} for a, b in pairs_of(M3(cnn))])
    rows.append(t.assign(p_holm=T.holm(t["p"])))
fa = pd.concat(rows)
print("False S alarms between methods (Wilcoxon, all records)"); show(fa)
wx.to_csv(OUT / "32_without_zhang_S_F1.csv", index=False); pr.to_csv(OUT / "32_without_zhang_protocol.csv", index=False); fa.to_csv(OUT / "32_without_zhang_false_alarms.csv", index=False)
""")
md("""
## 7. SVDB: number of records or spread of S beats?

SVDB has both more records with S beats (73 against 16) and a flatter spread (largest record 15% against 75%). We change one at a time:

* **number of records:** draw 16, 30 or 50 of the 73 records, or use all.
* **one dominant record:** in the same draw, pick one record with 20+ S beats and count its beats *w* times, so that it holds 75% of the S beats, as record 232 does.

Copying a record's beats does not change its own S-F1. So the per-record test **cannot** react to concentration; only the pooled score can. That is why it is a clean test of the two factors.

Notebook 31 reported 0.7 pairs for sets of 16. It used a normal approximation of the p-value, which is too strict for 16 records. The exact test used here (the one of the DS2 analysis) finds 0.9.

A second check uses only real sets, no copying: among random sets of 16, those where one record holds at least 50% of the S beats against those where none holds more than 25%.
""")
code("""
NAMES = M4("CNN (nb27)")
PR6 = pairs_of(NAMES)
hasS = SV[NAMES[0]][:, S, [TP, FN]].sum(1) > 0
A = np.stack([SV[m][hasS][:, S].astype(float) for m in NAMES])            # method, record, [TP, FP, FN]; the 73 records with S beats
nS = A[0][:, [TP, FN]].sum(1)
REC = 2 * A[..., TP] / (2 * A[..., TP] + A[..., FP] + A[..., FN])
ia, ib = np.array([NAMES.index(a) for a, _ in PR6]), np.array([NAMES.index(b) for _, b in PR6])

_null = {}
def rank_p(d):
    d = d[~np.isclose(d, 0)]
    n = len(d)
    if n == 0:
        return 1.0
    if n not in _null:
        pmf = np.array([1.0])
        for r in range(1, n + 1):
            nxt = np.zeros(len(pmf) + r); nxt[:len(pmf)] += pmf / 2; nxt[r:] += pmf / 2; pmf = nxt
        t = np.abs(2 * np.arange(len(pmf)) - n * (n + 1) // 2)
        _null[n] = np.array([pmf[t >= v].sum() for v in range(n * (n + 1) // 2 + 1)])
    return _null[n][int(np.ceil(abs((np.sign(d) * stats.rankdata(np.abs(d))).sum()) - 1e-9))]

def pooled_f1(C):                                                          # (..., records, 3) -> F1 after summing records
    t = C.sum(-2)
    return 2 * t[..., TP] / (2 * t[..., TP] + t[..., FP] + t[..., FN])

full_order = np.argsort(-pooled_f1(A))
print("order on all of SVDB:", [NAMES[i] for i in full_order])

def one_set(idx, w, g, n_perm=500):
    C = A[:, idx] * w[None, :, None]
    f = pooled_f1(C)
    loo = 1 - np.eye(len(idx))
    drop = np.abs(2 * (loo @ C[..., TP].T) / (loo @ (2 * C[..., TP] + C[..., FP] + C[..., FN]).T) - f).max()
    pw = T.holm([rank_p(REC[a, idx] - REC[b, idx]) for a, b in zip(ia, ib)])
    flip = (g.random((n_perm, len(idx))) < 0.5).astype(float)
    pp = []
    for a, b in zip(ia, ib):
        D = C[b] - C[a]
        x, y = C[a].sum(0) + flip @ D, C[b].sum(0) - flip @ D
        z = 2 * x[:, TP] / (2 * x[:, TP] + x[:, FP] + x[:, FN]) - 2 * y[:, TP] / (2 * y[:, TP] + y[:, FP] + y[:, FN])
        pp.append((1 + np.sum(np.abs(z) >= abs(f[a] - f[b]) - 1e-12)) / (1 + n_perm))
    o = np.argsort(-f)
    return {"pairs found, per-record test": (pw < .05).sum(), "pairs found, pooled permutation test": (T.holm(pp) < .05).sum(),
            "right method first": o[0] == full_order[0], "whole order right": np.array_equal(o, full_order), "largest change from one record": drop}

def experiment(n, dominant, reps, seed):
    g, h, out = np.random.default_rng(seed), np.random.default_rng(seed + 1), []        # g draws the sets: same sets with and without a dominant record
    for _ in range(reps if n < len(nS) or dominant else 1):
        idx = g.choice(len(nS), n, replace=False)
        w = np.ones(n)
        if dominant:
            big = np.flatnonzero(nS[idx] >= 20)
            j = h.choice(big)
            w[j] = max(1, 3 * (nS[idx].sum() - nS[idx][j]) / nS[idx][j])       # share of 75%
        out.append(one_set(idx, w, h))
    return pd.DataFrame(out).mean()

REPS = 1000
jobs = [(n, d) for n in (16, 30, 50, 73) for d in (False, True)]
res = Parallel(n_jobs=4)(delayed(experiment)(n, d, REPS, SEED + n) for n, d in jobs)       # same draws of records with and without a dominant one
F2 = pd.DataFrame([{"records": n, "S beats": "one record holds 75%" if d else "as in SVDB", **r} for (n, d), r in zip(jobs, res)])
F2.to_csv(OUT / "32_svdb_records_vs_concentration.csv", index=False)
show(F2, 2)
""")
code("""
# Real sets of 16 records: dominated (largest share >= 50%) against spread (<= 25%)
g = np.random.default_rng(SEED)
got = {"one record holds 50% or more": [], "no record above 25%": []}
draws = 0
while min(map(len, got.values())) < 1000 and draws < 300_000:
    draws += 1
    idx = g.choice(len(nS), 16, replace=False)
    top = nS[idx].max() / nS[idx].sum()
    k = "one record holds 50% or more" if top >= .5 else "no record above 25%" if top <= .25 else None
    if k and len(got[k]) < 1000:
        got[k].append(idx)
rows = []
for k, sets in got.items():
    r = pd.DataFrame(Parallel(n_jobs=4)(delayed(one_set)(idx, np.ones(16), np.random.default_rng(i)) for i, idx in enumerate(sets))).mean()
    lead = pd.Series([np.flatnonzero(hasS)[idx[nS[idx].argmax()]] for idx in sets]).map(lambda i: SV_REC[i]).value_counts(normalize=True)
    rows.append({"16 real records": k, "sets": len(sets), "median S beats per set": np.median([nS[i].sum() for i in sets]), "most frequent largest record": f"{lead.index[0]} ({lead.iloc[0]:.0%})", **r})
REAL = pd.DataFrame(rows)
REAL.to_csv(OUT / "32_svdb_real_sets_of_16.csv", index=False)
show(REAL, 2)

# DS2 beside SVDB sets of the same size
r = pd.Series([(T.holm([rank_p(REC[a, i] - REC[b, i]) for a, b in zip(ia, ib)]) < .05).sum() for i in (g.choice(len(nS), 16, replace=False) for _ in range(3000))])
print("SVDB, 3,000 random sets of 16: share of sets with 0, 1, 2, 3+ pairs found:", [round(float(x), 2) for x in (np.mean(r == 0), np.mean(r == 1), np.mean(r == 2), np.mean(r >= 3))], "| DS2 (16 records) finds 2")
""")
md("""
## 8. Leads, number of beats, SVDB alignment

**Leads**

| Method | MIT-BIH | INCART | SVDB |
|---|---|---|---|
| Mondéjar-Guerra, Zhang, CNN, XGBoost | MLII | lead II | ECG1 |
| Saenz-Cogollo | channel 0: MLII, except training record 114 (V5) | lead II | ECG1 |

V1 was written into the converted INCART files, but **none of the four tested models reads it**. Only the failed de Chazal re-implementation uses a second lead, and it was not run on INCART or SVDB.

**SVDB alignment.** Yes, aligned as on INCART: one shift per record, from the median position of the largest amplitude near each beat mark, without using labels.
""")
code("""
r = pd.read_csv(RES / "2026-12-25_svdb_strict_31" / "31_svdb_records.csv")["R_shift"]
print(f"SVDB shifts in samples at 360 Hz: median {r.median():.0f}, range {r.min()} to {r.max()}, {int((r != 0).sum())} of {len(r)} records shifted")

n = SC.groupby(SC["label"].astype(str)).size()
raw = cfg.RAW_DIR
f_csv = OUT / "32_beat_total.csv"
if (raw / "100.atr").exists():
    import wfdb
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    rows = []
    for rec in DS2:
        a = wfdb.rdann(str(raw / rec), "atr")
        sym, smp = np.array(a.symbol), np.asarray(a.sample)
        beat = np.isin(sym, list(cfg.AAMI))
        have = SC.loc[SC["record"].astype(str) == rec, "sample"].to_numpy()
        lost = smp[beat][~np.isin(smp[beat], have)]
        rows.append({"record": rec, "N/S/V/F beats annotated": int(beat.sum()), "Q beats": int(np.isin(sym, ["/", "f", "Q"]).sum()), "scored": len(have),
                     "left out at the record edge": len(lost), "of these within 90 samples of an edge": int(((lost < 90) | (lost + 90 > 650_000)).sum())})
    pd.DataFrame(rows).to_csv(f_csv, index=False)
B = pd.read_csv(f_csv).drop(columns="record").sum()
print(B.to_string())
print(f"{B.iloc[0]:,} annotated + {B.iloc[1]} Q = {B.iloc[0] + B.iloc[1]:,}; {B.iloc[0]:,} - {B.iloc[3]} edge beats = {B.iloc[2]:,} scored", n.to_dict())
""")
md("""
## 9. What to take from this

* **SVDB:** more records give the per-record test its power. Concentration of S beats harms the pooled score, not this test.
* **Record 232:** "every beat S" already gives F1 0.874. Only Mondéjar-Guerra behaves almost like that rule; report Se, +P and specificity.
* **Methods do differ on DS2** in S beats found and false alarms, also without Zhang. They do not differ in per-record S-F1 without Zhang.
* **Saenz-Cogollo strict** keeps its 32-beat window, does not look ahead, and changed in one factor only.

The full list is in `SUMMARY.md` in the results folder.
""")

nb = nbf.v4.new_notebook(cells=cells)
for i, c in enumerate(nb.cells):
    c["id"] = f"c{i:02d}"
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "32_second_referee_checks.ipynb"
nbf.write(nb, out)
print("wrote", out)
