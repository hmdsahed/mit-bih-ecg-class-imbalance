"""Alforja and Aban 2026, medRxiv doi 10.64898/2026.10.04.26364683: XGBoost on the beat + 21 features (stage S4, "ECG+21").

Public code: github.com/janusaban/interpatient-ecg-classification (MIT licence, commit 0ef1001), notebooks
02_preprocessing, 03_feature_engineering and 04_baseline_models. This is a line-by-line port (plots and
prints left out):

* lead: MLII (else II, else channel 0); Butterworth band-pass 0.5-40 Hz, order 4, zero phase (sosfiltfilt);
* beat: 128 samples before R, R, 126 after (255 samples), z-scored per beat;
* labels: standard AAMI (e and j are N); beats whose window leaves the record are dropped;
* RR anchors: AAMI beats plus B, r, n, /, f, Q, ?;
* 6 RR features: pre, post, median of the previous 10 RR (needs >= 3), pre and post over that median, pre/post;
* 3 rhythm features: mean, SD and CV of the same previous 10 RR;
* 4 morphology-context features: correlation and RMS distance to the previous beat and to the median of the
  previous 5 beats (needs >= 3);
* 8 waveform descriptors: min, max, peak to peak, mean |x|, skewness, kurtosis, mean and max |first difference|;
* all features use past beats only, plus the next R (the post RR, as every other method here);
* model: median imputation fitted on the training rows; XGBoost (300 trees, depth 5, lr 0.05, subsample 0.8,
  colsample 0.8, min_child_weight 2, gamma 0.1, hist, multi:softprob, seed 42); class weights
  (n / (4 n_c)) ** alpha, alpha chosen from {0.85, 1.0, 1.15, 1.3} by mean macro-F1 over five record-grouped
  DS1 folds (their published folds, CV seed 186); argmax decision (no tuned threshold).

Everything is chosen on DS1, the RR history is causal and the labels are standard, so the method already
meets the strict protocol.
"""
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis, skew
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score

AAMI_MAP = {"N": "N", "L": "N", "R": "N", "e": "N", "j": "N", "A": "S", "a": "S", "J": "S", "S": "S",
            "V": "V", "E": "V", "F": "F"}
CLASSES = ["N", "S", "V", "F"]
CLASS_TO_INT = {c: i for i, c in enumerate(CLASSES)}
RR_BEAT_SYMBOLS = set(AAMI_MAP) | {"B", "r", "n", "/", "f", "Q", "?"}
BEFORE, AFTER = 128, 126
LENGTH = BEFORE + 1 + AFTER
RR_HISTORY, MIN_RR_HISTORY, MORPH_HISTORY, MIN_MORPH_HISTORY = 10, 3, 5, 3
RR6 = ["rr_pre_sec", "rr_post_sec", "rr_local_median_sec", "rr_pre_norm", "rr_post_norm", "rr_pre_post_ratio"]
RHYTHM3 = ["rr_history_mean_sec", "rr_history_std_sec", "rr_history_cv"]
MORPH4 = ["morph_corr_prev", "morph_dist_prev", "morph_corr_template", "morph_dist_template"]
CONTEXT13 = RR6 + RHYTHM3 + MORPH4
MORPH8 = ["minimum_amplitude", "maximum_amplitude", "peak_to_peak", "mean_absolute_amplitude", "skewness",
          "kurtosis", "mean_absolute_derivative", "maximum_absolute_derivative"]
ENG21 = CONTEXT13 + MORPH8
ALPHA_GRID = [0.85, 1.0, 1.15, 1.3]
# Their published DS1 folds (02_preprocessing output, StratifiedGroupKFold seed 186)
FOLDS = {"114": 1, "115": 1, "119": 1, "124": 1, "203": 1, "101": 2, "109": 2, "118": 2, "201": 2, "207": 2,
         "106": 3, "215": 3, "223": 3, "230": 3, "108": 4, "205": 4, "209": 4, "220": 4,
         "112": 5, "116": 5, "122": 5, "208": 5}
XGB_PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=2, gamma=0.1, tree_method="hist", objective="multi:softprob", num_class=4,
                  eval_metric="mlogloss", random_state=42, n_jobs=-1)


def bandpass(signal, fs, low=0.5, high=40.0, order=4):
    return sosfiltfilt(butter(order, [low, high], btype="bandpass", fs=fs, output="sos"), signal)


def channel(rec):
    names = list(rec.sig_name)
    return names.index("MLII") if "MLII" in names else names.index("II") if "II" in names else 0


def normalize_beat(b):
    m, s = np.mean(b), np.std(b)
    return b - m if s < 1e-8 else (b - m) / s


def window(signal, sample):
    a, e = int(sample) - BEFORE, int(sample) + AFTER + 1
    if a < 0 or e > len(signal):
        return None
    return normalize_beat(signal[a:e]).astype(np.float32)


def corr(a, b):
    if a is None or b is None or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def dist(a, b):
    if a is None or b is None:
        return np.nan
    return float(np.sqrt(np.mean((a - b) ** 2)))


def build_record(record, raw_dir, fs_expected=360):
    """One record -> (table with record, sample, symbol, y and the 13 context features), beats (n, 255)."""
    path = str(raw_dir / str(record))
    rec, ann = wfdb.rdrecord(path), wfdb.rdann(path, "atr")
    fs = float(rec.fs)
    if int(fs) != fs_expected:
        raise ValueError(f"{record}: fs {fs}")
    sig = bandpass(rec.p_signal[:, channel(rec)], fs)
    sym, smp = list(ann.symbol), np.asarray(ann.sample)
    rr_idx = [i for i, s in enumerate(sym) if s in RR_BEAT_SYMBOLS]
    rr_s = smp[rr_idx]
    pos_of = {a: p for p, a in enumerate(rr_idx)}
    waves = {}
    for p, s in enumerate(rr_s):
        b = window(sig, s)
        if b is not None:
            waves[p] = b
    rows, beats = [], []
    n_rr = len(rr_s)
    for a in (i for i, s in enumerate(sym) if s in AAMI_MAP):
        p = pos_of[a]
        beat = waves.get(p)
        if beat is None:
            continue
        pre = (rr_s[p] - rr_s[p - 1]) / fs if p > 0 else np.nan
        post = (rr_s[p + 1] - rr_s[p]) / fs if p < n_rr - 1 else np.nan
        hist = rr_s[max(0, p - (RR_HISTORY + 1)):p]
        if len(hist) >= MIN_RR_HISTORY + 1:
            h = (np.diff(hist) / fs).astype(np.float64)
            med, hm, hs = float(np.median(h)), float(np.mean(h)), float(np.std(h))
            cv = hs / hm if hm > 0 else np.nan
        else:
            med = hm = hs = cv = np.nan
        if np.isfinite(med) and med > 0:
            pre_n = pre / med if np.isfinite(pre) else np.nan
            post_n = post / med if np.isfinite(post) else np.nan
        else:
            pre_n = post_n = np.nan
        ratio = pre / post if np.isfinite(pre) and np.isfinite(post) and post > 0 else np.nan
        prev = waves.get(p - 1)
        tmpl = [waves[q] for q in range(max(0, p - MORPH_HISTORY), p) if q in waves]
        if len(tmpl) >= MIN_MORPH_HISTORY:
            t = np.median(np.stack(tmpl), axis=0).astype(np.float32)
            ct, dt = corr(beat, t), dist(beat, t)
        else:
            ct = dt = np.nan
        rows.append((str(record), int(smp[a]), sym[a], AAMI_MAP[sym[a]], pre, post, med, pre_n, post_n, ratio,
                     hm, hs, cv, corr(beat, prev), dist(beat, prev), ct, dt))
        beats.append(beat)
    D = pd.DataFrame(rows, columns=["record", "sample", "symbol", "y"] + CONTEXT13)
    return D, np.stack(beats).astype(np.float32)


def morphology8(beats):
    d = np.diff(beats, axis=1)
    return np.column_stack([beats.min(1), beats.max(1), np.ptp(beats, axis=1), np.abs(beats).mean(1),
                            skew(beats, axis=1, bias=False), kurtosis(beats, axis=1, fisher=True, bias=False),
                            np.abs(d).mean(1), np.abs(d).max(1)]).astype(np.float32)


def build(records, raw_dir, **kw):
    out = [build_record(r, raw_dir, **kw) for r in records]
    D = pd.concat([o[0] for o in out], ignore_index=True)
    B = np.concatenate([o[1] for o in out])
    return D, B


def stage4(D, B):
    """ECG + 21 features (276 columns), float32 with NaN, as their notebook 04."""
    ctx = D[CONTEXT13].to_numpy(dtype=np.float32)
    return np.column_stack([B, ctx, morphology8(B)]).astype(np.float32)


def weights(y, alpha):
    c, n = np.unique(y, return_counts=True)
    w = {k: (len(y) / (4 * m)) ** alpha for k, m in zip(c, n)}
    return np.asarray([w[k] for k in y], dtype=float)


def fit(X, y, alpha, seed=42):
    from xgboost import XGBClassifier
    imp = SimpleImputer(strategy="median")
    Xi = imp.fit_transform(X)
    m = XGBClassifier(**{**XGB_PARAMS, "random_state": seed})
    m.fit(Xi, y, sample_weight=weights(y, alpha))
    return imp, m


def predict_proba(model, X):
    imp, m = model
    return m.predict_proba(imp.transform(X))


def choose_alpha(X, y, records, seed=42):
    """Their notebook 04 cell 21: alpha by mean macro-F1 (tie: balanced accuracy) over the five DS1 folds."""
    fold = np.asarray([FOLDS[str(r)] for r in records])
    rows = []
    for a in ALPHA_GRID:
        f1s, bas = [], []
        for k in range(1, 6):
            tr, va = fold != k, fold == k
            pred = predict_proba(fit(X[tr], y[tr], a, seed), X[va]).argmax(1)
            f1s.append(f1_score(y[va], pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
            bas.append(balanced_accuracy_score(y[va], pred))
        rows.append(dict(alpha=a, mean_cv_macro_f1=np.mean(f1s), std_cv_macro_f1=np.std(f1s),
                         mean_cv_balanced_accuracy=np.mean(bas)))
    T = pd.DataFrame(rows)
    best = T.sort_values(["mean_cv_macro_f1", "mean_cv_balanced_accuracy"], ascending=[False, False],
                         kind="stable").iloc[0]
    return float(best["alpha"]), T
