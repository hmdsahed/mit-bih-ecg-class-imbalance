"""Tests that count both kinds of chance: which patients are in the test set, and which seed trained the model.

A method is a matrix (records, seeds) of per-record scores. A method without training randomness has one column.
"""
import numpy as np
from scipy import stats


def crossed_t(A, B):
    """Mean of A minus B over records and seeds. Records are paired, seeds are not. Returns a dict.

    variance = between-record variance of the difference / R + between-seed variance of each arm / seeds
               - the record x seed part, which both terms contain (never below the largest single term).
    Degrees of freedom: Satterthwaite.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    A, B = (x[:, None] if x.ndim == 1 else x for x in (A, B))
    R = len(A)
    assert len(B) == R and np.isfinite(A).all() and np.isfinite(B).all()
    d = A.mean(1) - B.mean(1)
    v, df, inter = [d.var(ddof=1) / R], [R - 1], 0.0
    for Y in (A, B):
        n = Y.shape[1]
        if n > 1:
            v.append(Y.mean(0).var(ddof=1) / n)
            df.append(n - 1)
            res = Y - Y.mean(1, keepdims=True) - Y.mean(0) + Y.mean()
            inter += (res ** 2).sum() / ((R - 1) * (n - 1)) / (R * n)
    v, df = np.array(v), np.array(df)
    V = max(v.sum() - inter, v.max())
    est = d.mean()
    if V == 0:
        return {"diff": est, "ci_low": est, "ci_high": est, "t": np.nan, "df": np.nan, "p": 1.0, "seed_share": 0.0}
    dof = V ** 2 / (v ** 2 / df).sum()
    se, q = V ** 0.5, stats.t.ppf(0.975, dof)
    return {"diff": est, "ci_low": est - q * se, "ci_high": est + q * se, "t": est / se, "df": dof,
            "p": float(2 * stats.t.sf(abs(est / se), dof)), "seed_share": v[1:].sum() / v.sum()}


def pooled_f1(C):
    """(..., 3) TP, FP, FN -> F1."""
    tp, fp, fn = C[..., 0], C[..., 1], C[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)


def crossed_boot_pooled(CA, CB, n_boot=10_000, seed=33):
    """CA, CB: (records, seeds, 3) S counts. Difference of the seed-averaged pooled S-F1 with a 95% percentile interval.

    Every draw resamples the records (same draw for both arms) and the seeds of each arm.
    """
    rng = np.random.default_rng(seed)
    R = len(CA)
    f = lambda C, w: pooled_f1(np.tensordot(w, C, (1, 0)))                # (draws, seeds)
    out = []
    for i in range(0, n_boot, 1000):
        k = min(1000, n_boot - i)
        w = rng.multinomial(R, [1 / R] * R, k).astype(float)
        m = []
        for C in (CA, CB):
            s = rng.integers(0, C.shape[1], (k, C.shape[1]))
            m.append(np.take_along_axis(f(C, w), s, 1).mean(1))
        out.append(m[0] - m[1])
    out = np.concatenate(out)
    est = pooled_f1(CA.sum(0)).mean() - pooled_f1(CB.sum(0)).mean()
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return {"diff": est, "ci_low": lo, "ci_high": hi, "draws_without_S": int(np.isnan(out).sum())}
