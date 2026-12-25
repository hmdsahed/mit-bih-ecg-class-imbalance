"""Builds notebooks/31_svdb_external_strict.ipynb (edit the cells here, then re-run this script)."""
from pathlib import Path
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# 31 — External test on SVDB: can we rank the methods when many patients have S beats?

**Why.** In DS2 one record (232) holds 75% of the S beats, in INCART one patient holds 57%. The paper says a fair ranking needs S beats from many patients. The MIT-BIH Supraventricular Arrhythmia Database (SVDB) has them: 78 half-hour records, 73 with S beats, and the largest record holds 15%.

**Models.** The four strict models of notebooks 24 and 27, trained on MIT-BIH DS1 only. **No retraining and no tuning on SVDB.**

## Test plan (committed before any model was run on SVDB)

| | Choice |
|---|---|
| **Primary test** | Per-record S-F1, all records with at least one S beat, 6 pairs of methods, exact Wilcoxon signed-rank test, Holm correction, 0.05 |
| Unit | The record. SVDB gives no patient IDs, so section 3 looks for records that may be the same person |
| Question 1 | How many of the 6 pairs differ significantly? (Same test on DS2 for comparison) |
| Question 2 | Does one record still decide pooled S-F1? (leave one record out) |
| Secondary | False S alarms per hour (78 records), per-record PR-AUC of the S score, pooled S-F1 with 95% CI |
| Sensitivity | Records with 20+ S beats; without the largest record; only records with an upright QRS in lead 1; possible same-person records removed; each Zhang seed alone |
| Control | DS2 reduced to 128 Hz and back: how much of a drop comes from the sampling rate alone? |
| Subsets of 16 | Draw 16 SVDB records many times: how often would a DS2-sized study have found the same differences? |

**Limits known in advance.** SVDB is sampled at 128 Hz (MIT-BIH: 360 Hz), and its two leads are only called ECG1 and ECG2. We use ECG1 in place of MLII for every method.

**How to run.** *Run all* takes under a minute: it reads the saved predictions. Set `RECOMPUTE = True` to download the data and run the models again (training included if `cache_nb27/` is empty, about 1.5 hours on a 4-core CPU).
""")

md("## 1. Setup")
code("""
import os, sys, subprocess
from pathlib import Path

if "google.colab" in sys.modules:
    repo = Path("/content/mit-bih-ecg-class-imbalance")
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/hmdsahed/mit-bih-ecg-class-imbalance.git", str(repo)], check=True)
    os.chdir(repo / "notebooks")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb"], check=True)
REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))

import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import average_precision_score
from IPython.display import display
from src import config as cfg
from src import paired_tests as T

warnings.filterwarnings("ignore", category=DeprecationWarning)
pd.set_option("display.width", 200, "display.max_columns", 40)

# ===================== USER SETTINGS =====================
RECOMPUTE = os.environ.get("NB31_RECOMPUTE", "0") == "1"     # True: download, convert and predict again
# =========================================================
OUT = cfg.RESULTS_DIR / "2026-12-25_svdb_strict_31"
OUT.mkdir(parents=True, exist_ok=True)
PRED_FILE, REC_FILE = OUT / "31_predictions.parquet", OUT / "31_svdb_records.csv"
METHODS = {"CNN": "Ours, CNN", "Mondejar": "Mondéjar strict", "Saenz": "Saenz strict", "Zhang": "Zhang strict"}
KEYS = list(METHODS)
PAIRS = [(a, b) for i, a in enumerate(KEYS) for b in KEYS[i + 1:]]
CLASSES, S = cfg.CLASSES, 1
DS2 = T.DS2
N_BOOT, SEED = 10_000, 20261225
""")

md("""
## 2. Data and predictions

SVDB is converted once to the MIT-BIH format, exactly as INCART in notebook 27: ECG1 → `MLII`, 128 → 360 Hz (`resample_poly`), annotation times scaled, then one shift per record that puts the beat marks on the R peak (uses no labels). The control set `DS2_128` is DS2 resampled 360 → 128 → 360 Hz with its own annotations.
""")
code("""
FS, SV_FS = 360, 128
SV_DIR, SV360, DS2_128 = (cfg.DATA_DIR / "raw" / d for d in ("svdb", "svdb360", "ds2_128"))

def download(db, records, dest):
    import urllib.request
    dest.mkdir(parents=True, exist_ok=True)
    for r in records:
        for e in ("hea", "dat", "atr"):
            f = dest / f"{r}.{e}"
            if not f.exists():                                   # PhysioNet's official open-data mirror
                urllib.request.urlretrieve(f"https://physionet-open.s3.amazonaws.com/{db}/1.0.0/{f.name}", f)

def r_shift(x, c):
    # as notebooks 18 and 27: median position of the largest |amplitude| in [R-14, R+15)
    from src.data import bandpass, robust_normalise
    z = robust_normalise(bandpass(x))
    c = c[(c >= 90) & (c + 90 <= len(z))]
    return int(np.rint(np.median(np.argmax(np.abs(z[c[:, None] + np.arange(-14, 15)]), axis=1) - 14)))

def write(name, x, samples, symbols, folder):
    import wfdb
    folder.mkdir(parents=True, exist_ok=True)
    ok = (samples >= 0) & (samples < len(x))
    wfdb.wrsamp(name, fs=FS, units=["mV"] * 2, sig_name=["MLII", "V1"], p_signal=np.clip(x, -32, 32), fmt=["16"] * 2,
                adc_gain=[1000] * 2, baseline=[0] * 2, write_dir=str(folder))
    wfdb.wrann(name, "atr", samples[ok], symbol=list(symbols[ok]), write_dir=str(folder))

def template(x, c):
    from src.data import bandpass, robust_normalise
    z = robust_normalise(bandpass(x))
    c = c[(c >= 100) & (c + 150 <= len(z))]
    return np.median(z[c[:, None] + np.arange(-100, 150)], axis=0)

def convert_svdb(r):
    import wfdb
    from scipy.signal import resample_poly
    from src.repro.common import AAMI_STANDARD
    rec, ann = wfdb.rdrecord(str(SV_DIR / r)), wfdb.rdann(str(SV_DIR / r), "atr")
    assert rec.fs == SV_FS and rec.sig_name == ["ECG1", "ECG2"]
    x = resample_poly(rec.p_signal, FS, SV_FS, axis=0)
    sym = np.array(["N" if s == "B" else s for s in ann.symbol])          # bundle-branch beat = AAMI N (as notebook 27)
    smp = np.rint(np.asarray(ann.sample) * FS / SV_FS).astype(int)
    beat = np.isin(sym, list(AAMI_STANDARD))
    shift = r_shift(x[:, 0], smp[beat])
    smp = smp + shift
    write(r, x, smp, sym, SV360)
    t = [template(x[:, k], smp[beat & (sym == "N")]) for k in (0, 1)]
    return {"record": r, "R_shift": shift, "upright": bool(t[0][80:120].max() >= -t[0][80:120].min())}, np.concatenate(t)

def convert_ds2(r):
    import wfdb
    from scipy.signal import resample_poly
    from src.repro.common import lead, second_lead
    rec, ann = wfdb.rdrecord(str(cfg.RAW_DIR / r)), wfdb.rdann(str(cfg.RAW_DIR / r), "atr")
    x = np.column_stack([lead(rec), second_lead(rec)])
    y = resample_poly(resample_poly(x, SV_FS, FS, axis=0), FS, SV_FS, axis=0)[:len(x)]
    write(r, y, np.asarray(ann.sample), np.array(ann.symbol), DS2_128)
""")
code("""
def reference(records, folder):
    # every AAMI N/S/V/F beat whose [R-90, R+90) window fits in the record (as notebooks 24 and 27)
    import wfdb
    from src.repro.common import AAMI_STANDARD
    rows = []
    for r in records:
        n, ann = wfdb.rdheader(str(folder / r)).sig_len, wfdb.rdann(str(folder / r), "atr")
        rows += [(r, int(s), AAMI_STANDARD[y]) for s, y in zip(ann.sample, ann.symbol) if y in AAMI_STANDARD and s >= 90 and s + 90 <= n]
    return pd.DataFrame(rows, columns=["record", "sample", "label"])

if RECOMPUTE or not PRED_FILE.exists():
    from joblib import Parallel, delayed
    from src.strict_models import StrictModels
    SV_REC = [str(r) for r in [*range(800, 813), *range(820, 830), *range(840, 895)]]
    assert len(SV_REC) == 78
    download("svdb", SV_REC, SV_DIR)
    download("mitdb", [str(r) for r in cfg.RECORDS], cfg.RAW_DIR)
    info, temp = zip(*Parallel(-1)(delayed(convert_svdb)(r) for r in SV_REC))
    Parallel(-1)(delayed(convert_ds2)(r) for r in DS2)
    REC = pd.DataFrame(info).set_index("record")
    C = np.corrcoef(np.array([t[:250] for t in temp])), np.corrcoef(np.array([t[250:] for t in temp]))
    both = np.minimum(*C) - 2 * np.eye(len(SV_REC))              # lowest correlation of the two leads' normal beats
    REC["most_similar"], REC["similarity"] = np.array(SV_REC)[both.argmax(1)], both.max(1)
    REC.to_csv(REC_FILE)

    M, parts = StrictModels(), []
    for db, recs, folder in (("SVDB", SV_REC, SV360), ("DS2", DS2, cfg.RAW_DIR), ("DS2_128", DS2, DS2_128)):
        d = reference(recs, folder)
        for m in KEYS:
            p = M.predict(m, recs, folder, db.lower())
            p = p.rename(columns={c: f"{c}_{m}" for c in p.columns if c not in ("record", "sample")})
            d = d.merge(p, on=["record", "sample"], how="left", validate="one_to_one")
            print(db, m, f"{d[f'pred_{m}'].notna().mean():.4f} of the beats have a prediction", flush=True)
        parts.append(d.assign(db=db))
    P = pd.concat(parts, ignore_index=True)
    for c in P.columns:
        if c.startswith("pred_") or c in ("record", "label", "db"):
            P[c] = P[c].astype("category")
    P.to_parquet(PRED_FILE, index=False)
P = pd.read_parquet(PRED_FILE)
for c in P.columns:
    if c.startswith("pred_") or c in ("record", "label", "db"):
        P[c] = P[c].astype(object)
REC = pd.read_csv(REC_FILE, dtype={"record": str, "most_similar": str}).set_index("record")
SV_REC = list(REC.index)
print(f"{len(P):,} rows:", P["db"].value_counts().to_dict())
""")
code("""
# Check 1: these are the paper's strict models (same DS2 S-F1 as notebooks 24 and 27)
def sf1(d, col):
    y, p = d["label"] == "S", d[col] == "S"
    return 2 * (y & p).sum() / (y.sum() + p.sum())

old = pd.read_csv(cfg.RESULTS_DIR / "2026-12-18_incart_strict_27" / "27_incart_table.csv")["DS2 S-F1 (this run)"].to_numpy()
for m, ref in zip(KEYS, old):
    d = P[(P["db"] == "DS2") & P[f"pred_{m}"].notna()]
    print(f"{METHODS[m]:16s} DS2 S-F1 {sf1(d, f'pred_{m}'):.4f} | notebook 27: {ref:.4f}")
    assert abs(sf1(d, f"pred_{m}") - ref) < 0.02, "not the same model"

# Beats without a prediction (record edges) are left out for all methods, so every method is scored on the same beats
ok = P[[f"pred_{m}" for m in KEYS]].notna().all(axis=1)
print("beats left out:", (~ok).groupby(P["db"]).sum().to_dict(), "| S beats among them:", ((~ok) & (P["label"] == "S")).groupby(P["db"]).sum().to_dict())
P = P[ok].reset_index(drop=True)
""")

md("## 3. What is in SVDB?")
code("""
sv = P[P["db"] == "SVDB"]
n = sv.groupby(["record", "label"]).size().unstack(fill_value=0).reindex(index=SV_REC, columns=CLASSES, fill_value=0)
REC = REC.join(n)
nS = REC["S"].to_numpy()
top = REC["S"].idxmax()
nS2 = P[(P["db"] == "DS2") & (P["label"] == "S")].groupby("record").size().reindex(DS2, fill_value=0).to_numpy()
nI = pd.read_csv(cfg.RESULTS_DIR / "2026-12-18_incart_strict_27" / "27_incart_patients.csv")["S"].to_numpy()

def spread(x):
    x = np.sort(x)[::-1]
    return {"records / patients": len(x), "with S beats": (x > 0).sum(), "with 20+": (x >= 20).sum(), "S beats": x.sum(),
            "largest share (%)": 100 * x[0] / x.sum(), "largest 5 (%)": 100 * x[:5].sum() / x.sum(), "effective number": x.sum() ** 2 / (x ** 2).sum()}
SPREAD = pd.DataFrame({"DS2 (records)": spread(nS2), "INCART (patients)": spread(nI), "SVDB (records)": spread(nS)}).T
SPREAD.to_csv(OUT / "31_S_beat_spread.csv")
print("SVDB beats:", n.sum().to_dict())
display(SPREAD.round(1))
print("effective number = how many equally large records would give the same concentration of S beats")
print(f"\\nQRS upright in ECG1: {REC['upright'].sum()} of 78 records")
SAME = 0.99
sus = REC[REC["similarity"] > SAME]
print(f"Possible same-person pairs (normal beats correlate > {SAME} in BOTH leads):", sorted({tuple(sorted(x)) for x in zip(sus.index, sus["most_similar"])}))
""")

md("""
## 4. Pooled S-F1, and does one record decide it?

95% CI by resampling records. `largest change` = the biggest change in pooled S-F1 when any single record is removed.
""")
code("""
def counts(db, recs, col="pred_{}"):
    d = P[P["db"] == db]
    return {m: T.counts_from_preds(pd.DataFrame({"record": d["record"], "label": d["label"], "pred": d[col.format(m)]}), recs) for m in KEYS}
CNT = {"SVDB": counts("SVDB", SV_REC), "DS2": counts("DS2", DS2), "DS2_128": counts("DS2_128", DS2)}
RECS = {"SVDB": SV_REC, "DS2": DS2, "DS2_128": DS2}
W = {n_: np.random.default_rng(SEED).multinomial(n_, np.ones(n_) / n_, N_BOOT).astype(float) for n_ in (78, 22)}

def f1_s(c):                                                             # (..., [TP, FP, FN]) -> F1
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)

rows, BOOT = [], {}
for db in CNT:
    for m in KEYS:
        c, p = CNT[db][m], T.pooled(CNT[db][m])
        BOOT[db, m] = f1_s(W[len(c)] @ c[:, S].astype(float))
        drop = f1_s(c[:, S].sum(0) - c[:, S]) - p["S_F1"]
        k = int(np.abs(drop).argmax())
        rows.append({"db": db, "method": METHODS[m], "S Se": p["S_Se"], "S +P": p["S_+P"], "S-F1": p["S_F1"],
                     "95% CI": "[{:.2f}, {:.2f}]".format(*np.percentile(BOOT[db, m], [2.5, 97.5])),
                     "largest change": drop[k], "from record": RECS[db][k], "2nd largest": np.sort(np.abs(drop))[-2],
                     "V-F1": p["V_F1"], "macro-F1": p["macro_F1"]})
POOLED = pd.DataFrame(rows)
POOLED.to_csv(OUT / "31_pooled.csv", index=False)
for db in CNT:
    print(db)
    display(POOLED[POOLED["db"] == db].drop(columns="db").style.hide(axis="index").format(precision=3))

print("How often each method ranks first in pooled S-F1 when the records are resampled")
rank = pd.DataFrame({db: np.bincount(np.argmax([BOOT[db, m] for m in KEYS], 0), minlength=4) / N_BOOT for db in ("DS2", "SVDB")}, index=METHODS.values())
rank.to_csv(OUT / "31_rank_first.csv")
display(rank.style.format("{:.0%}"))
""")

md("""
## 5. Primary test: per-record S-F1

Each record with S beats counts once. `HL` = typical per-record difference (Hodges–Lehmann). The DS2 rows use the same four models and the same test.
""")
code("""
def wilcoxon_exact(d):
    # exact two-sided signed-rank p with ties, zeros removed (same test as src.paired_tests, but exact for any n)
    d = np.asarray(d, float)
    d = np.round(d[~np.isclose(d, 0)], 12)
    if len(d) == 0:
        return 1.0
    r2 = np.rint(2 * stats.rankdata(np.abs(d))).astype(int)              # doubled ranks are whole numbers
    pmf = np.array([1.0])
    for r in r2:
        nxt = np.zeros(len(pmf) + r)
        nxt[:len(pmf)] += pmf / 2
        nxt[r:] += pmf / 2
        pmf = nxt
    t = np.abs(2 * np.arange(len(pmf)) - r2.sum())
    return float(min(1, pmf[t >= abs(2 * r2[d > 0].sum() - r2.sum())].sum()))

g = np.random.default_rng(0)
for n_ in (8, 14, 16):
    x = np.round(g.normal(0.3, 1, n_), 1)
    x = x[x != 0]
    assert np.isclose(wilcoxon_exact(x), T.signed_rank_p(x))
print("PASS: same p-values as the paper's test code (n up to 16).")

def hl(d):
    i, j = np.triu_indices(len(d))
    return np.median((d[i] + d[j]) / 2)

def paired(tab, mask, pairs=PAIRS, **info):
    # tab: DataFrame records x methods
    out = []
    for a, b in pairs:
        d = (tab[a] - tab[b]).to_numpy(float)[mask]
        d = d[np.isfinite(d)]
        out.append({**info, "A": a, "B": b, "records": len(d), "median A": np.nanmedian(tab[a][mask]), "median B": np.nanmedian(tab[b][mask]),
                    "HL": hl(d), "A higher/lower/same": f"{(d > 1e-12).sum()}/{(d < -1e-12).sum()}/{(np.abs(d) <= 1e-12).sum()}", "p": wilcoxon_exact(d)})
    out = pd.DataFrame(out)
    out["p_holm"] = T.holm(out["p"])
    return out

show = lambda t: display(t.replace({"A": METHODS, "B": METHODS}).style.hide(axis="index").format(precision=3).format("{:.2g}", subset=["p", "p_holm"]))
F1 = {db: pd.DataFrame({m: T.f1_from(CNT[db][m])[:, S] for m in KEYS}, index=RECS[db]) for db in CNT}
has = nS > 0
PRIMARY = pd.concat([paired(F1["SVDB"], has, db="SVDB"), paired(F1["DS2"], nS2 > 0, db="DS2")], ignore_index=True)
PRIMARY.to_csv(OUT / "31_primary_tests.csv", index=False)
F1["SVDB"].assign(S_beats=nS).to_csv(OUT / "31_per_record_S_F1.csv")
for db in ("SVDB", "DS2"):
    t = PRIMARY[PRIMARY["db"] == db]
    print(f"{db}: {(t['p_holm'] < 0.05).sum()} of 6 pairs significant after Holm")
    show(t)
""")

md("## 6. Secondary: false S alarms and threshold-free ranking (PR-AUC)")
code("""
HOURS = 0.5
FA = {db: pd.DataFrame({m: CNT[db][m][:, S, T.FP] / HOURS for m in KEYS}, index=RECS[db]) for db in CNT}
def rec_ap(db):
    d = P[P["db"] == db]
    out = pd.DataFrame(index=RECS[db], columns=KEYS, dtype=float)
    for r, x in d.groupby("record"):
        y = (x["label"] == "S").to_numpy()
        if y.any():
            out.loc[r] = [average_precision_score(y, x[f"pS_{m}"]) for m in KEYS]
    return out
AP = {db: rec_ap(db) for db in CNT}
AP["SVDB"].to_csv(OUT / "31_per_record_PR_AUC.csv")
FA["SVDB"].to_csv(OUT / "31_false_S_alarms_per_hour.csv")
MED = pd.DataFrame({(q, db): t[db].median() for q, t in (("false S alarms per hour", FA), ("per-record S-F1", F1), ("per-record PR-AUC", AP)) for db in ("DS2", "SVDB")}).rename(index=METHODS)
MED.to_csv(OUT / "31_medians.csv")
print("Median over records")
display(MED.round(2))
SECOND = pd.concat([paired(FA["SVDB"], np.ones(78, bool), measure="false S alarms per hour"), paired(AP["SVDB"], has, measure="PR-AUC")], ignore_index=True)
SECOND.to_csv(OUT / "31_secondary_tests.csv", index=False)
for q, t in SECOND.groupby("measure"):
    print("SVDB,", q)
    show(t)
""")

md("""
## 7. Does the result hold? (sensitivity checks from the plan)

Each column repeats the primary test (Holm p) on other records or with another Zhang model.
""")
code("""
drop_same, seen = set(), set()
for a, b in zip(sus.index, sus["most_similar"]):
    if a not in drop_same and b not in drop_same:
        drop_same.add(max(a, b))
idx = np.array(SV_REC)
SETS = {"all with S beats": has, "20+ S beats": nS >= 20, f"without {top}": has & (idx != top), "upright QRS": has & REC["upright"].to_numpy(),
        "without possible duplicates": has & ~np.isin(idx, list(drop_same))}
SENS = pd.concat([paired(F1["SVDB"], k, set=s) for s, k in SETS.items()], ignore_index=True)
d = P[P["db"] == "SVDB"]
for s in (42, 123, 2026):
    c = T.counts_from_preds(pd.DataFrame({"record": d["record"], "label": d["label"], "pred": d[f"pred_s{s}_Zhang"]}), SV_REC)
    SENS = pd.concat([SENS, paired(F1["SVDB"].assign(Zhang=T.f1_from(c)[:, S]), has, set=f"Zhang seed {s} only")], ignore_index=True)
SENS.to_csv(OUT / "31_sensitivity.csv", index=False)
SENS["pair"] = SENS["A"].map(METHODS) + " vs " + SENS["B"].map(METHODS)
order = list(dict.fromkeys(SENS["set"]))
print("Records used:", {s: int(k.sum()) for s, k in SETS.items()})
print("Holm p")
display(SENS.pivot(index="pair", columns="set", values="p_holm")[order].style.format("{:.2g}"))
print("Typical per-record difference (HL)")
display(SENS.pivot(index="pair", columns="set", values="HL")[order].round(3))
""")

md("## 8. Control: DS2 at 128 Hz")
code("""
C128 = POOLED[POOLED["db"].isin(["DS2", "DS2_128"])].pivot(index="method", columns="db", values="S-F1").loc[list(METHODS.values())]
C128["difference"] = C128["DS2_128"] - C128["DS2"]
C128["beats with the same prediction (%)"] = [100 * (P.loc[P["db"] == "DS2", f"pred_{m}"].to_numpy() == P.loc[P["db"] == "DS2_128", f"pred_{m}"].to_numpy()).mean() for m in KEYS]
C128["SVDB"] = POOLED[POOLED["db"] == "SVDB"].set_index("method")["S-F1"]
C128.to_csv(OUT / "31_control_128Hz.csv")
display(C128.round(3))
""")

md("""
## 9. What would a study with only 16 records have found?

DS2 has 16 records with S beats. We draw 16 of the SVDB records 5,000 times and repeat the primary test. `share significant` = how often the pair is significant after Holm. We also try larger studies.
""")
code("""
rng = np.random.default_rng(SEED)
X = F1["SVDB"].to_numpy()[has]
n_all, REPS, rows = len(X), 5000, []

def holm_reject(p, alpha=0.05):
    o = np.argsort(p, axis=1)
    s = np.take_along_axis(p, o, 1) * np.arange(p.shape[1], 0, -1)
    return np.take_along_axis(np.maximum.accumulate(s, 1) < alpha, np.argsort(o, 1), 1)

for size in (16, 30, 50):
    I = rng.permuted(np.tile(np.arange(n_all), (REPS, 1)), axis=1)[:, :size]          # without replacement
    p = np.ones((REPS, 6))
    for k, (a, b) in enumerate(PAIRS):
        d = (X[:, KEYS.index(a)] - X[:, KEYS.index(b)])[I]
        # normal approximation with tie correction: fast, and close to the exact test at these sizes
        z = np.abs(d) < 1e-12
        rk = stats.rankdata(np.where(z, -1, np.abs(d)), axis=1) - z.sum(1, keepdims=True)
        rk[z] = 0
        v = np.sqrt((rk ** 2).sum(1))
        w = np.abs((np.sign(np.where(z, 0, d)) * rk).sum(1))
        p[:, k] = np.where(v > 0, 2 * stats.norm.sf(np.maximum(w - 1, 0) / np.maximum(v, 1e-9)), 1)
    R = holm_reject(p)
    for k, (a, b) in enumerate(PAIRS):
        rows.append({"records": size, "pair": f"{METHODS[a]} vs {METHODS[b]}", "share": R[:, k].mean()})
    rows.append({"records": size, "pair": "average number of significant pairs (of 6)", "share": R.sum(1).mean()})
SUB = pd.DataFrame(rows).pivot(index="pair", columns="records", values="share")
full = PRIMARY[PRIMARY["db"] == "SVDB"].set_index(PRIMARY.loc[PRIMARY["db"] == "SVDB", "A"].map(METHODS) + " vs " + PRIMARY.loc[PRIMARY["db"] == "SVDB", "B"].map(METHODS))["p_holm"]
SUB[f"all {n_all}: Holm p"] = full
SUB.to_csv(OUT / "31_subsets_of_16.csv")
display(SUB.style.format(precision=2, na_rep="").format("{:.2g}", subset=[f"all {n_all}: Holm p"], na_rep=f"{(full < 0.05).sum()} pairs"))
""")

md("## 10. Figure for the paper")
code("""
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"CNN": "#0072B2", "Mondejar": "#E69F00", "Saenz": "#009E73", "Zhang": "#CC79A7"}
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1, 1.35]})
for x, name, c, ls in ((nS2, "DS2 (22 records)", "#d55e00", "-"), (nI, "INCART (32 patients)", "0.55", "--"), (nS, "SVDB (78 records)", "#0072B2", "-")):
    y = np.r_[0, np.cumsum(np.sort(x)[::-1]) / x.sum()]
    ax[0].plot(np.arange(len(y)), 100 * y, color=c, ls=ls, lw=2, label=name)
ax[0].set(xlabel="records or patients, largest first", ylabel="share of all S beats (%)", xlim=(0, 40), ylim=(0, 102), title="(a) Where the S beats are")
ax[0].legend(frameon=False, fontsize=8, loc="lower right")
rj = np.random.default_rng(1)
for i, m in enumerate(KEYS):
    for db, dx, size in (("DS2", -0.2, 16), ("SVDB", 0.2, 9)):
        v = F1[db][m].dropna().to_numpy()
        ax[1].scatter(i + dx + rj.uniform(-0.1, 0.1, len(v)), v, s=size, color=COL[m], alpha=0.45, lw=0, marker="o" if db == "SVDB" else "D")
        ax[1].plot([i + dx - 0.15, i + dx + 0.15], [np.median(v)] * 2, color="k", lw=2)
ax[1].set_xticks([i + dx for i in range(4) for dx in (-0.2, 0.2)], ["DS2", "SVDB"] * 4, fontsize=7.5)
for i, m in enumerate(KEYS):
    ax[1].text(i, -0.2, METHODS[m], ha="center", va="top", fontsize=8.5, color="k", transform=ax[1].get_xaxis_transform())
ax[1].set(ylabel="S-F1 of one record", ylim=(-0.02, 1.02), title="(b) Per-record S-F1 (black bar: median)")
fig.tight_layout()
fig.savefig(OUT / "31_svdb.pdf")
fig.savefig(OUT / "31_svdb.png", dpi=300)
plt.show()
""")
code("""
json.dump({"notebook": "31_svdb_external_strict", "svdb_counts": {k: int(v) for k, v in n.sum().items()}, "top_record": top, "top_share": float(nS.max() / nS.sum()),
           "records_with_S": int(has.sum()), "pairs_significant": {db: int((PRIMARY.loc[PRIMARY["db"] == db, "p_holm"] < 0.05).sum()) for db in ("SVDB", "DS2")},
           "possible_duplicates_removed": sorted(drop_same)}, open(OUT / "31_run_summary.json", "w"), indent=2)
print("saved to", OUT)
""")

md("""
## 11. What to take from this

* **With S beats from many patients, the test separates the methods:** 5 of 6 pairs differ on SVDB, 2 of 6 on DS2 with the same models. No single record changes pooled S-F1 by more than 0.04 (DS2: 0.20 to 0.55).
* **Safe to claim** (significant in every check of section 7): Mondéjar better than Saenz, CNN better than Saenz, CNN better than Zhang.
* **Not safe:** Mondéjar vs Zhang and Saenz vs Zhang change with the Zhang training seed. CNN vs Mondéjar: no difference found.
* **The pooled order turns around:** Saenz and Zhang are first on DS2 and last on SVDB. This comparison was not in the plan.
* **S-F1 is low for everyone (0.15 to 0.45)**, and 128 Hz is not the reason: DS2 at 128 Hz gives the same scores. Different leads may be one.
* **CNN and Zhang rank S beats well inside a record (median PR-AUC 0.80), but miss most of them.** Part of the problem is the decision threshold, not the ranking.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}})
for i, c in enumerate(nb.cells):
    c["id"] = f"c{i:02d}"
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "31_svdb_external_strict.ipynb")
