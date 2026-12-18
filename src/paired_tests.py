"""Per-record confusion counts and paired tests on DS2 records (same logic as notebook 25).

Every method is reduced to one array of shape (records, 4 classes, [TP, FP, FN]).
Pooled F1 = 2TP / (2TP + FP + FN) after summing the records, as in the published tables.
"""
import numpy as np
import pandas as pd
from scipy import stats

from .config import CLASSES, DS2 as _DS2

DS2 = [str(r) for r in _DS2]
CI_ = {c: i for i, c in enumerate(CLASSES)}
TP, FP, FN = 0, 1, 2


def counts_from_preds(df, records=DS2):
    """df with columns record, label, pred (one method) -> (records, 4, 3) int array."""
    R = len(records)
    C = np.zeros((R, len(CLASSES), 3), np.int64)
    rec_i = df["record"].astype(str).map({r: i for i, r in enumerate(records)})
    assert rec_i.notna().all(), "predictions contain a record outside the list"
    rec_i = rec_i.to_numpy(int)
    y, p = df["label"].astype(str).to_numpy(), df["pred"].astype(str).to_numpy()
    for c, k in CI_.items():
        yt, yp = y == c, p == c
        C[:, k, TP] = np.bincount(rec_i[yt & yp], minlength=R)
        C[:, k, FP] = np.bincount(rec_i[~yt & yp], minlength=R)
        C[:, k, FN] = np.bincount(rec_i[yt & ~yp], minlength=R)
    return C


def counts_from_nb15(per_rec, records=DS2):
    """Notebook 15 per-record table -> counts (TP recovered exactly from F1, n and false alarms)."""
    pr = per_rec.assign(record=per_rec["record"].astype(str)).set_index("record").loc[records]
    C = np.zeros((len(records), len(CLASSES), 3), np.int64)
    for c, k in CI_.items():
        n, fp, f1 = (pr[f"{c}_n"].to_numpy(float), pr[f"{c}_false_alarms"].to_numpy(float),
                     pr[f"{c}_F1"].to_numpy(float))
        tp = np.where(n > 0, np.rint(np.nan_to_num(f1) * (n + fp) / (2 - np.nan_to_num(f1))), 0)
        C[:, k, TP], C[:, k, FP], C[:, k, FN] = tp, fp, n - tp
        back = np.where(n > 0, 2 * tp / np.maximum(tp + n + fp, 1), np.nan)
        assert np.allclose(back[n > 0], f1[n > 0], atol=1e-9), f"nb15 {c}: counts not recovered exactly"
    return C


def f1_from(S):
    """(..., 4, 3) counts -> F1 per class (NaN if the class has no true beats)."""
    tp, fp, fn = S[..., TP].astype(float), S[..., FP], S[..., FN]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)


def metrics_from(S):
    f = f1_from(S)
    return {"S_F1": f[..., 1], "V_F1": f[..., 2], "F_F1": f[..., 3], "N_F1": f[..., 0], "macro_F1": np.nanmean(f, -1)}


def pooled(C, mask=None):
    """Pooled Se, +P (in %), F1 per class, macro-F1 and S false alarms."""
    S = C[mask].sum(0) if mask is not None else C.sum(0)
    tp, fp, fn = S[:, TP].astype(float), S[:, FP], S[:, FN]
    out = {f"{c}_Se": 100 * tp[k] / (tp[k] + fn[k]) if tp[k] + fn[k] else np.nan for c, k in CI_.items()}
    out.update({f"{c}_+P": 100 * tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else np.nan for c, k in CI_.items()})
    out.update({k: float(v) for k, v in metrics_from(S).items()})
    out["S_found"], out["S_false_alarms"] = int(tp[CI_["S"]]), int(fp[CI_["S"]])
    return out


def signed_rank_p(d, n_mc=200_000, seed=20261217):
    """Two-sided Wilcoxon signed-rank p (zeros removed by the caller). Exact for n <= 16, else Monte Carlo."""
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return 1.0
    rk = stats.rankdata(np.abs(d))
    t_obs = abs(np.sum(np.sign(d) * rk))
    if n <= 16:
        signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = 1 - 2 * (np.random.default_rng(seed).random((n_mc, n)) < 0.5)
    return float(np.mean(np.abs(signs @ rk) >= t_obs - 1e-9))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m)
    out[o] = adj
    return out


class PairedTester:
    """Paired record bootstrap CI, sign-flip permutation p, Wilcoxon p, drop-one-record check (as notebook 25)."""

    METRICS = ("S_F1", "V_F1", "macro_F1")

    def __init__(self, n_records, n_boot=10_000, n_perm=20_000, seed=20261217):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_records, (n_boot, n_records))
        self.WB = np.stack([np.bincount(r, minlength=n_records) for r in idx]).astype(float)
        self.FLIPS = rng.random((n_perm, n_records)) < 0.5
        self.seed = seed

    def test(self, CA, CB, mask, a="A", b="B"):
        n = int(mask.sum())
        A, B = CA[mask].reshape(n, -1).astype(float), CB[mask].reshape(n, -1).astype(float)
        obs_a, obs_b = metrics_from(A.sum(0).reshape(4, 3)), metrics_from(B.sum(0).reshape(4, 3))
        w = self.WB[:, mask]
        boot_a, boot_b = metrics_from((w @ A).reshape(-1, 4, 3)), metrics_from((w @ B).reshape(-1, 4, 3))
        fl = self.FLIPS[:, mask].astype(float)
        D = B - A
        perm_a = metrics_from((A.sum(0) + fl @ D).reshape(-1, 4, 3))
        perm_b = metrics_from((B.sum(0) - fl @ D).reshape(-1, 4, 3))
        drop_a, drop_b = metrics_from((A.sum(0) - A).reshape(-1, 4, 3)), metrics_from((B.sum(0) - B).reshape(-1, 4, 3))
        fa, fb = f1_from(CA[mask]), f1_from(CB[mask])
        rec_a = {"S_F1": fa[:, 1], "V_F1": fa[:, 2], "macro_F1": np.nanmean(fa, 1)}
        rec_b = {"S_F1": fb[:, 1], "V_F1": fb[:, 2], "macro_F1": np.nanmean(fb, 1)}
        out = []
        for k in self.METRICS:
            delta = float(obs_a[k] - obs_b[k])
            bd = boot_a[k] - boot_b[k]
            ok = np.isfinite(bd)
            pdist = perm_a[k] - perm_b[k]
            pdist = pdist[np.isfinite(pdist)]
            p_perm = (1 + np.sum(np.abs(pdist) >= abs(delta) - 1e-12)) / (1 + len(pdist))
            x, y = rec_a[k], rec_b[k]
            both = np.isfinite(x) & np.isfinite(y)
            nz = both & ~np.isclose(x, y)
            dd = drop_a[k] - drop_b[k]
            out.append({"A": a, "B": b, "metric": k, "A_value": float(obs_a[k]), "B_value": float(obs_b[k]),
                        "delta": delta, "ci_low": float(np.percentile(bd[ok], 2.5)),
                        "ci_high": float(np.percentile(bd[ok], 97.5)), "boot_skipped": int((~ok).sum()),
                        "p_perm": float(p_perm), "delta_min_drop1": float(np.nanmin(dd)),
                        "delta_max_drop1": float(np.nanmax(dd)),
                        "rests_on_one_record": bool(np.nanmin(np.sign(dd) * np.sign(delta)) <= 0) if delta != 0 else True,
                        "records_A_better": int((x[both] > y[both] + 1e-12).sum()),
                        "records_B_better": int((y[both] > x[both] + 1e-12).sum()),
                        "records_tied": int((both & ~nz).sum()), "p_wilcoxon": signed_rank_p(x[nz] - y[nz], seed=self.seed)})
        return out


def add_holm(tests, by=("family", "subset", "metric")):
    tests = tests.copy()
    for _, idx in tests.groupby(list(by)).groups.items():
        tests.loc[idx, "p_perm_holm"] = holm(tests.loc[idx, "p_perm"])
        tests.loc[idx, "p_wilcoxon_holm"] = holm(tests.loc[idx, "p_wilcoxon"])
    tests["significant (Wilcoxon, Holm, 0.05)"] = tests["p_wilcoxon_holm"] < 0.05
    return tests
