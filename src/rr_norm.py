"""Feature set v2: the stronger, label-free baseline (notebook 20).

v1 = the 38 features of notebooks 05/06 (33 morphology + 5 RR).
v2 = v1 without the 3 absolute RR features, plus 4 RR features divided by
     the patient's own MEAN RR. No labels are used.

Why (notebook 20):
* Absolute RR (seconds) lets the model learn each training patient's heart
  rate instead of "is this beat early?". Dropping it is needed.
* Dividing by the MEAN RR (de Chazal et al. 2004 "average RR") works; dividing
  by the MEDIAN does not. In record 232 (75% of DS2 S beats) S beats are the
  majority rhythm, so the median RR is an S interval and S looks normal.
  Long pauses pull the mean up, so S beats still look early.

variant="causal"  (default, deployable): mean RR over the trailing 5 minutes.
variant="global"  (sensitivity check):   mean RR over the whole recording
                  (uses future beats of the same patient, label-free).
"""
import numpy as np
import pandas as pd

ABS_RR = ["rr_previous", "rr_next", "rr_median_previous_10"]
NEW_RR = ["rr_prev_avg", "rr_next_avg", "rr_local_avg", "rr_prev_local"]
AVG_WINDOW_S = 300      # 5 min (de Chazal 2004)
LOCAL_WINDOW_S = 10     # 10 s


def rr_norm_features(rr_previous, rr_next, t_seconds, variant="causal", stat="mean"):
    """One recording, beats in time order. Returns a DataFrame with NEW_RR columns.

    stat="mean" is v2. stat="median" is the ablation that notebook 20 shows does NOT work.
    """
    assert stat in {"mean", "median"}
    p = np.asarray(rr_previous, dtype=np.float64)
    n = np.asarray(rr_next, dtype=np.float64)
    t = np.asarray(t_seconds, dtype=np.float64)
    assert np.all(np.diff(t) > 0), "beats must be in strictly increasing time order"
    s = pd.Series(p, index=pd.to_timedelta(t, unit="s"))
    local = s.rolling(f"{LOCAL_WINDOW_S}s", min_periods=1).mean().to_numpy()   # trailing 10 s, incl. this beat's RR
    if variant == "causal":
        avg = getattr(s.rolling(f"{AVG_WINDOW_S}s", min_periods=1), stat)().to_numpy()   # trailing 5 min
    elif variant == "global":
        avg = np.full(len(p), np.nanmean(p) if stat == "mean" else np.nanmedian(p))
    else:
        raise ValueError(variant)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pd.DataFrame({
            "rr_prev_avg": p / avg,          # how early is this beat vs the patient's average rhythm
            "rr_next_avg": n / avg,          # compensatory pause
            "rr_local_avg": local / avg,     # is the last 10 s faster than usual (runs, SVT)
            "rr_prev_local": p / local,      # how early vs the last 10 s
        })
    return out.replace([np.inf, -np.inf], np.nan)


def to_v2(X, meta, fs=360, variant="causal", stat="mean", record_col="record", sample_col="sample"):
    """v1 feature table (with rr_previous, rr_next) + metadata -> v2 table, same row order.

    `fs` is the sampling rate of `meta[sample_col]` (360 for MIT-BIH v6).
    """
    X = X.reset_index(drop=True)
    meta = meta.reset_index(drop=True)
    assert len(X) == len(meta) and {"rr_previous", "rr_next"} <= set(X.columns)
    new = pd.DataFrame(np.nan, index=X.index, columns=NEW_RR)
    for _, rows in meta.groupby(meta[record_col].astype(str)).groups.items():
        rows = np.asarray(rows)
        rows = rows[np.argsort(meta.loc[rows, sample_col].to_numpy(), kind="stable")]
        f = rr_norm_features(X.loc[rows, "rr_previous"], X.loc[rows, "rr_next"],
                             meta.loc[rows, sample_col].to_numpy() / fs, variant, stat)
        new.loc[rows] = f.to_numpy()
    v2 = pd.concat([X.drop(columns=[c for c in ABS_RR if c in X.columns]), new], axis=1)
    return v2.astype(np.float32)


def v2_columns(v1_columns):
    return [c for c in v1_columns if c not in ABS_RR] + NEW_RR
