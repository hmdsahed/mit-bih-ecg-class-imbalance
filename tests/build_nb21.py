"""Builds notebooks/21_pwave_patient_standardization.ipynb.

Same protocol and code as notebook 20 (build_nb20.py is read and edited here), with other feature sets:
P-wave features from the raw signal and label-free per-patient standardisation.
"""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SRC = (HERE / "build_nb20.py").read_text()


def cut(text, start, end):
    i, j = text.index(start), text.index(end)
    return text[:i], text[j:]


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old[:70], text.count(old))
    return text.replace(old, new)


# ---------------------------------------------------------------- 1. title
head, rest = cut(SRC, 'md(r"""\n# 20 —', 'md("## 1. Settings")')
SRC = head + r'''md(r"""
# 21 — P-wave features and per-patient standardization: a stronger no-label baseline?

**Why.** Notebook 20 showed that no RR normalization beats the 38 features (`v1`) when the choice is made on DS1 only. Two other label-free ideas target the two known weak points:
* **P-wave features.** An S beat starts in the atria: its P wave is early, odd-shaped or hidden in the T wave. Our 38 features summarise the whole 500 ms window and never look at the P wave on its own.
* **Per-patient standardization.** Patient shift is our main finding (notebooks 10, 14). Here every feature is rescaled by the patient's own median and IQR from their first 300 beats (about 4–5 min, no labels), so "unusual for this patient" becomes visible.

**Feature sets (fixed before any run).**
| set | features |
|---|---|
| `v1` | the 38 features of notebook 06 |
| `v1_P` | `v1` + 13 P-wave features: P-region shape (R−300 ms to R−50 ms, 10 steps of 25 ms, 9 points relative to the first), range, peak position, total variation, energy |
| `v1_z` | `v1`, each feature standardized per record: (x − median) / IQR of the record's first 300 beats |
| `v1_P_z` | `v1_P`, standardized the same way |

Code: `src/beat_context.py`. Everything is label-free and causal after the first 300 beats.

**Selection rule (written before running).**
1. LOSO over the 22 DS1 subjects only. No DS2 record is used.
2. Pick the set with the highest pooled macro-F1. Within 0.005 of the best, the simpler set wins (order: `v1`, `v1_P`, `v1_z`, `v1_P_z`).
3. Test the chosen set **once** on DS2 (train DS1, 3 seeds). Report it whatever it gives, with and without record 232. The other sets' DS2 rows are shown for transparency only.
4. LOSO over all 43 subjects for `v1` and the chosen set.

Disclosure: DS2 was seen twice before the choice: a crude P-feature version while planning notebook 20 (+0.006 macro-F1), and `v1_P_z` in the quick smoke test of this notebook (0.471 vs `v1` 0.520). The rule above was fixed before both and not changed. Quick mode touches DS2, so for a clean run go straight to `full`.

**Protocol and code.** Exactly notebooks 06 / 15 / 20 (`M3_XGB`, class weights, temperature scaling, V threshold from inner CV over training subjects).

**How to run.** Needs the raw MIT-BIH files (`MITDB_DIR`, same folder notebook 05 used). `MODE = "quick"`: smoke test, DS1→DS2 for `v1` and `v1_P_z`, 1 seed (a few minutes, no selection; it looks at DS2). `MODE = "full"`: the selection, DS2 and LOSO (about 1.5 h on an M3, cached).
""")

''' + rest

# ---------------------------------------------------------------- 2. settings
SRC = sub(SRC, 'FEATURE_FILE = None       # None = search. Or e.g. Path("v6/mitdb_features_v6.pkl") or Path("artifacts/v6")\n',
          'FEATURE_FILE = None       # None = search. Or e.g. Path("v6/mitdb_features_v6.pkl") or Path("artifacts/v6")\n'
          'MITDB_DIR = None          # raw MIT-BIH (100.dat, 100.hea, ...). None = search (mitdb/, data/raw/mitdb/), else download\n')
SRC = sub(SRC, 'FEATURE_SETS = ["v1", "v2"] if MODE == "quick" else ["v1", "v1_noabs", "v2_median", "v2", "v2_global"]\nPRIMARY_SET, BASE_SET = "v2", "v1"',
          'FEATURE_SETS = ["v1", "v1_P_z"] if MODE == "quick" else ["v1", "v1_P", "v1_z", "v1_P_z"]\nPRIMARY_SET, BASE_SET = FEATURE_SETS[-1], "v1"   # replaced by the DS1 choice in full mode\nCALIB_BEATS = 300         # per-record standardization window (first beats, no labels)')
SRC = sub(SRC, '''SELECTION_CANDIDATES = ["v1", "v1_noabs", "v2_median", "v2"]   # v2_global is excluded: it uses future beats''',
          '''SELECTION_CANDIDATES = ["v1", "v1_P", "v1_z", "v1_P_z"]''')
SRC = sub(SRC, '''LOSO_SETS = ["v1", "v2_median", "v2"]                   # 43-subject LOSO: confirmation on all patients''',
          '''LOSO_SETS = ["v1"]                                      # + the DS1 choice, added after the selection''')
SRC = sub(SRC, '''from src import rr_norm                                  # the v2 RR features (one implementation for every notebook)''',
          '''from src import beat_context                             # P-wave features and per-patient standardization
import wfdb''')

# ---------------------------------------------------------------- 3. feature sets
head, rest = cut(SRC, 'md(r"""\n## 3. Build the feature sets', 'md(r"""\n## 4. Notebook 06 model code')
SRC = head + r'''md(r"""
## 3. Build the feature sets

P-wave features come from the raw MLII signal, filtered and normalised exactly as in notebook 05, at the R positions of the v6 table. They are cached in `data/processed/pwave_v6.pkl`. A beat whose P region starts before the recording gets NaN (imputed later, training data only).
""")
code(r"""
V1_COLUMNS = list(FEATURE_COLUMNS)
def find_mitdb():
    if MITDB_DIR is not None:
        return Path(MITDB_DIR)
    for base in [REPO_ROOT / "data" / "raw", REPO_ROOT / "data", REPO_ROOT, Path.cwd(), REPO_ROOT.parent]:
        if (base / "mitdb" / "232.dat").exists():
            return base / "mitdb"
    d = REPO_ROOT / "data" / "raw" / "mitdb"
    print("Downloading MIT-BIH to", d); wfdb.dl_database("mitdb", dl_dir=str(d))
    return d

P_CACHE = REPO_ROOT / "data" / "processed" / "pwave_v6.pkl"
if P_CACHE.exists():
    PW = pd.read_pickle(P_CACHE)
    print("P-wave features loaded from", P_CACHE)
else:
    MITDB = find_mitdb(); print("Raw MIT-BIH:", MITDB.resolve())
    PW = pd.DataFrame(np.nan, index=range(len(Y)), columns=beat_context.P_COLS)
    for r in sorted(np.unique(RECORD)):
        rec = wfdb.rdrecord(str(MITDB / r)); names = [n.strip() for n in rec.sig_name]
        sig = beat_context.filter_and_normalize(rec.p_signal[:, names.index("MLII")])
        rows = np.flatnonzero(RECORD == r)
        PW.iloc[rows] = beat_context.p_wave_features(sig, SAMPLE[rows]).to_numpy()
    assert PW.isna().to_numpy().mean() < 0.01 and (PW.nunique() > 1).all(), "P-wave features look broken"
    P_CACHE.parent.mkdir(parents=True, exist_ok=True); PW.to_pickle(P_CACHE)
assert len(PW) == len(Y) and PW.columns.tolist() == beat_context.P_COLS
assert PW.isna().to_numpy().mean() < 0.01 and (PW.nunique() > 1).all(), "P-wave features look broken"

V1 = X_features[V1_COLUMNS].reset_index(drop=True).astype(np.float32)
V1P = pd.concat([V1, PW.astype(np.float32)], axis=1)
std = lambda T: beat_context.patient_standardize(T, RECORD, SAMPLE, CALIB_BEATS)
TABLES = {"v1": V1, "v1_P": V1P, "v1_z": std(V1), "v1_P_z": std(V1P)}
TABLES = {k: TABLES[k] for k in FEATURE_SETS}
for k, t in TABLES.items():
    assert len(t) == len(Y)
    assert not t.columns[t.isna().all()].tolist() and (t.nunique() > 1).all(), f"{k}: broken column"
    print(f"{k:>7}: {t.shape[1]} features | missing {t.isna().to_numpy().mean():.4%}")
XS = {k: t.to_numpy(np.float32) for k, t in TABLES.items()}

# label-free look: do S beats differ from N in the P region, inside the same record? (median p_range, record 232 and others)
look = pd.DataFrame({"record": RECORD, "label": Y, "p_range": PW["p_range"].to_numpy(), "p_energy": PW["p_energy"].to_numpy()})
look = look[look["record"].isin(["209", "220", "222", "232"]) & look["label"].isin(["N", "S"])]
display(look.groupby(["record", "label"])[["p_range", "p_energy"]].median().unstack().round(2))
""")

''' + rest

# ---------------------------------------------------------------- 5. config, run (choose after DS1_LOSO, before LOSO-43)
SRC = sub(SRC, '''"avg_window_s": rr_norm.AVG_WINDOW_S, "local_window_s": rr_norm.LOCAL_WINDOW_S,''',
          '''"calib_beats": CALIB_BEATS, "p_cols": beat_context.P_COLS,''')
SRC = sub(SRC, '"stronger_baseline_20"', '"pwave_z_21"')
SRC = sub(SRC, '''Results are cached in `artifacts/stronger_baseline_20/run_<config>/`, one file per (protocol, set, fold).''',
          '''Results are cached in `artifacts/pwave_z_21/run_<config>/`, one file per (protocol, set, fold). The DS1-only choice (rule in the introduction) is made as soon as `DS1_LOSO` is done, before LOSO over 43 subjects, which then runs `v1` and the chosen set.''')
SRC = sub(SRC, '''        PROBS[(prot, fset)] = (P, P_SEED)
        print(f"{prot:>4} {fset:>10}: done ({n_new} new fold fits) | {(time.time() - t_start) / 60:.1f} min", flush=True)
''', '''        PROBS[(prot, fset)] = (P, P_SEED)
        print(f"{prot:>4} {fset:>10}: done ({n_new} new fold fits) | {(time.time() - t_start) / 60:.1f} min", flush=True)
    if prot == "DS1_LOSO":                                # the choice, from DS1 only, before anything else runs
        def _macro(fset):
            P = PROBS[("DS1_LOSO", fset)][0]; pred = np.full(len(Y), -1, dtype=np.int8)
            for g in [g for g in PARAMS if g["protocol"] == "DS1_LOSO" and g["set"] == fset]:
                te = FOLD_ROWS[("DS1_LOSO", g["fold"])]; pred[te] = apply_v_threshold(P[te], g["tau"])
            y, p = Y_IDX[TRAIN_DS1], pred[TRAIN_DS1]
            return np.mean([2 * ((y == i) & (p == i)).sum() / max((y == i).sum() + (p == i).sum(), 1) for i in range(len(CLASS_NAMES)) if (y == i).any()])
        _scores = {f: _macro(f) for f in SETS_OF["DS1_LOSO"]}
        CHOSEN_EARLY = next(f for f in SETS_OF["DS1_LOSO"] if _scores[f] >= max(_scores.values()) - SELECTION_TIE)
        SETS_OF["LOSO"] = list(dict.fromkeys(["v1", CHOSEN_EARLY]))
        print("DS1-only macro-F1:", {k: round(v, 3) for k, v in _scores.items()}, "-> chosen:", CHOSEN_EARLY, flush=True)
''')
SRC = sub(SRC, '''    PRIMARY_SET = SELECTED_SET
else:''', '''    assert SELECTED_SET == CHOSEN_EARLY, "selection mismatch"
    PRIMARY_SET = SELECTED_SET
else:''')
SRC = sub(SRC, '''LOSO over the 22 DS1 subjects (DS2 records are never used). Rule fixed before the run: highest pooled macro-F1 among the deployable sets; within 0.005 of the best, the simpler set (earlier in the list) wins.''',
          '''LOSO over the 22 DS1 subjects (DS2 records are never used). Rule fixed before the run (see the introduction). This repeats the choice made in section 5 with the full metric table.''')

# ---------------------------------------------------------------- 6-7. outputs
SRC = SRC.replace('OUT_DIR / "20_', 'OUT_DIR / "21_')
SRC = sub(SRC, '_stronger_baseline_20{SUFFIX}', '_pwave_z_21{SUFFIX}')
SRC = sub(SRC, '''REC_TAB.to_csv(OUT_DIR / "21_rr_mean_vs_median_by_record.csv", index=False)
''', '')
SRC = sub(SRC, '''FIG_232.savefig(OUT_DIR / "21_record232_rr.png", dpi=200, bbox_inches="tight"); FIG_232.savefig(OUT_DIR / "21_record232_rr.pdf", bbox_inches="tight")
''', '')
SRC = sub(SRC, '"notebook": "20_stronger_baseline"', '"notebook": "21_pwave_patient_standardization"')
SRC = sub(SRC, 'f"# Notebook 20: stronger no-label baseline ({MODE})"', 'f"# Notebook 21: P-wave features and per-patient standardization ({MODE})"')
SRC = sub(SRC, '''Which records gain? S Se per record (records with ≥ 30 S beats), plus false alarms: beats wrongly called S, and beats wrongly called F (watch this: a model that stops using absolute RR can confuse N with F in some records).''',
          '''Which records gain? S Se per record (records with ≥ 30 S beats), plus false alarms: beats wrongly called S or F.''')

head, rest = cut(SRC, 'md(r"""\n## 8. How to read this', 'nb = nbf.v4.new_notebook()')
SRC = head + r'''md(r"""
## 8. How to read this

* **Section 6a is the main result**: the set chosen on DS1 only, tested once on DS2. If it beats `v1` there (and under LOSO-43), it becomes the new baseline for notebooks 15, 17, 18. If not, `v1` stays and this is a clean negative result worth one sentence in the paper.
* Look at `S-F1 without 232` too: a gain that lives only in record 232 is not a general improvement (notebook 20).
* `v1_z` vs `v1` isolates per-patient standardization; `v1_P` vs `v1` isolates the P-wave features.
""")

''' + rest
SRC = sub(SRC, '"20_stronger_baseline.ipynb"', '"21_pwave_patient_standardization.ipynb"')
SRC = SRC.replace('"""Builds notebooks/20_stronger_baseline.ipynb', '"""Builds notebooks/21_pwave_patient_standardization.ipynb', 1)
assert "rr_norm" not in SRC and "REC_TAB" not in SRC and "FIG_232" not in SRC, [m.start() for m in re.finditer("rr_norm|REC_TAB|FIG_232", SRC)]

__file__ = str(HERE / "build_nb20.py")      # the nb20 builder resolves HERE from __file__
exec(compile(SRC, "build_nb21 (from build_nb20)", "exec"))
