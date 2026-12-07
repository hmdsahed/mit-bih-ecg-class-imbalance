"""Metrics that do not hide minority classes."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.preprocessing import label_binarize

from .config import CLASSES


def summary(y_true, y_pred, proba=None, classes=CLASSES):
    """One row: accuracy, balanced acc, macro F1, per-class P/R/F1 (+ AP if proba).

    Classes absent from y_true get NaN recall/F1, and macro F1 averages only
    the classes present. (sklearn's macro F1 would count them as 0, which
    unfairly drags down per-subject LOSO scores.) On pooled predictions all
    4 classes are present, so both definitions agree.
    proba columns must be in the order of `classes`.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0)
    for c, pi, ri, fi, si in zip(classes, p, r, f, sup):
        out[f"n_{c}"] = int(si)
        out[f"precision_{c}"] = float(pi)
        out[f"recall_{c}"] = float(ri) if si > 0 else np.nan
        out[f"f1_{c}"] = float(fi) if si > 0 else np.nan
    out["macro_f1"] = float(np.nanmean([out[f"f1_{c}"] for c in classes]))
    if proba is not None:
        Y = label_binarize(y_true, classes=classes)
        for k, c in enumerate(classes):
            out[f"ap_{c}"] = (float(average_precision_score(Y[:, k], proba[:, k]))
                              if Y[:, k].any() else np.nan)
    return out


def confusion(y_true, y_pred, classes=CLASSES):
    """Confusion matrix as a labelled DataFrame (rows = true)."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    return pd.DataFrame(cm, index=[f"true_{c}" for c in classes],
                        columns=[f"pred_{c}" for c in classes])


def subject_bootstrap_ci(y_true, y_pred, subjects, metric="macro_f1",
                         n_boot=1000, alpha=0.05, seed=0):
    """95% CI by resampling SUBJECTS (not beats) with replacement.

    Use on pooled out-of-fold predictions. Returns (point, low, high).
    """
    y_true, y_pred, subjects = map(np.asarray, (y_true, y_pred, subjects))
    uniq = np.unique(subjects)
    by_subj = {s: np.where(subjects == s)[0] for s in uniq}
    rng = np.random.default_rng(seed)
    point = summary(y_true, y_pred)[metric]
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_subj[s] for s in pick])
        stats.append(summary(y_true[idx], y_pred[idx])[metric])
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, lo, hi
