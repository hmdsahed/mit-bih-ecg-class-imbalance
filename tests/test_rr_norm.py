"""Checks for src/rr_norm.py (feature set v2). Run: python -m pytest tests/test_rr_norm.py"""
import numpy as np
import pandas as pd

from src import rr_norm


def _rec(rr):
    rr = np.asarray(rr, float)
    t = np.cumsum(rr)
    prev = np.r_[np.nan, rr[1:]]
    nxt = np.r_[rr[1:], np.nan]
    return prev, nxt, t


def test_constant_rhythm_gives_ones():
    p, n, t = _rec([0.8] * 50)
    f = rr_norm.rr_norm_features(p, n, t)
    assert np.allclose(f.iloc[1:-1].to_numpy(), 1.0)


def test_premature_beat_is_below_one():
    rr = [0.8] * 30 + [0.5, 1.1] + [0.8] * 30
    p, n, t = _rec(rr)
    f = rr_norm.rr_norm_features(p, n, t)
    i = 30                                      # the beat that ends the 0.5 s interval
    assert f.loc[i, "rr_prev_avg"] < 0.7 and f.loc[i, "rr_next_avg"] > 1.2 and f.loc[i, "rr_prev_local"] < 0.7


def test_causal_does_not_use_future():
    p, n, t = _rec([0.8] * 40 + [2.0] * 40)
    p2, n2, t2 = _rec([0.8] * 40 + [0.6] * 40)
    a = rr_norm.rr_norm_features(p, n, t)
    b = rr_norm.rr_norm_features(p2, n2, t2)
    # rr_next looks one beat ahead (as in v1), so compare the other three up to the change
    cols = ["rr_prev_avg", "rr_local_avg", "rr_prev_local"]
    assert np.allclose(a.loc[:39, cols].to_numpy(), b.loc[:39, cols].to_numpy(), equal_nan=True)


def test_mean_vs_median_when_s_is_majority():
    # record 232 pattern: mostly 0.73 s intervals (S) with long pauses (N after a pause)
    rr = ([0.73] * 3 + [2.0]) * 50
    p, n, t = _rec(rr)
    mean = rr_norm.rr_norm_features(p, n, t, stat="mean")
    med = rr_norm.rr_norm_features(p, n, t, stat="median")
    s_rows = np.isclose(p, 0.73)
    assert np.nanmedian(mean.loc[s_rows, "rr_prev_avg"]) < 0.8      # S looks early vs the mean
    assert np.nanmedian(med.loc[s_rows, "rr_prev_avg"]) > 0.95      # but normal vs the median


def test_to_v2_columns_and_order():
    rng = np.random.default_rng(0)
    rows = []
    for r in ["100", "101"]:
        rr = rng.uniform(0.6, 1.0, 60)
        s = (np.cumsum(rr) * 360).astype(int)
        rows.append(pd.DataFrame({"record": r, "sample": s, "rr_previous": np.r_[np.nan, rr[1:]], "rr_next": np.r_[rr[1:], np.nan]}))
    meta = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=0).reset_index(drop=True)   # shuffled rows
    X = meta[["rr_previous", "rr_next"]].assign(rr_median_previous_10=1.0, rr_previous_ratio=1.0, rr_next_ratio=1.0, amplitude_max=0.5)
    v2 = rr_norm.to_v2(X, meta)
    assert v2.columns.tolist() == rr_norm.v2_columns(X.columns.tolist())
    for r in ["100", "101"]:                       # same result as computing the record alone, in time order
        m = meta[meta["record"] == r].sort_values("sample")
        ref = rr_norm.rr_norm_features(m["rr_previous"], m["rr_next"], m["sample"] / 360)
        assert np.allclose(v2.loc[m.index, rr_norm.NEW_RR].to_numpy(), ref.to_numpy(), equal_nan=True, atol=1e-6)
