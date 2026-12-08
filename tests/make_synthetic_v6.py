"""Write a SYNTHETIC stand-in for v6/mitdb_features_v6.pkl (same layout, same counts).

Only for testing notebooks end to end without PhysioNet. The numbers it produces mean nothing.
Usage: python tests/make_synthetic_v6.py <out_dir>   ->  <out_dir>/v6/mitdb_features_v6.pkl
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SUBJECTS = ["100", "101", "103", "105", "106", "108", "109", "111", "112", "113", "114", "115", "116",
            "117", "118", "119", "121", "122", "123", "124", "200", "201_202", "203", "205", "207", "208",
            "209", "210", "212", "213", "214", "215", "219", "220", "221", "222", "223", "228", "230", "231",
            "232", "233", "234"]
TOTALS = {"N": 90102, "S": 2781, "V": 7008, "F": 802}
WAVE = (["amplitude_max", "amplitude_min", "amplitude_range", "amplitude_mean", "amplitude_std", "amplitude_rms",
         "qrs_max", "qrs_min", "qrs_range", "qrs_energy", "derivative_mean_abs", "derivative_std", "derivative_max_abs"]
        + [f"wavelet_{b}_{s}" for b in ["cA4", "cD4", "cD3", "cD2", "cD1"] for s in ["std", "mean", "entropy", "max_abs"]])
RR = ["rr_previous", "rr_next", "rr_median_previous_10", "rr_previous_ratio", "rr_next_ratio"]
COLS = WAVE + RR


def split_counts(total, weights, rng):
    w = np.asarray(weights, float) / np.sum(weights)
    c = np.floor(w * total).astype(int)
    for i in rng.choice(len(w), total - c.sum(), p=w):
        c[i] += 1
    return c


def main(out_dir):
    rng = np.random.default_rng(7)
    n_s = len(SUBJECTS)
    hot = lambda d: [d.get(s, 0.05) for s in SUBJECTS]
    per = {
        "N": split_counts(TOTALS["N"], rng.uniform(1.5, 2.6, n_s), rng),
        "S": split_counts(TOTALS["S"], hot({"232": 40, "209": 12, "222": 7, "220": 3, "223": 3, "118": 3, "201_202": 3}), rng),
        "V": split_counts(TOTALS["V"], hot({"208": 10, "233": 8, "200": 8, "119": 4, "203": 4, "221": 3, "106": 5, "213": 2, "223": 4}), rng),
        "F": split_counts(TOTALS["F"], hot({"208": 37, "213": 36, "223": 1.4, "203": 0.1}), rng),
    }
    base = {c: rng.normal(0, 1, len(COLS)) * (0 if c == "N" else s) for c, s in [("N", 0), ("S", 0.7), ("V", 2.0), ("F", 0.5)]}
    X_parts, M_parts = [], []
    for i, subj in enumerate(SUBJECTS):
        n = {c: per[c][i] for c in TOTALS}
        labels = np.array(sum([[c] * n[c] for c in TOTALS], []))
        rng.shuffle(labels)
        f_pos = np.flatnonzero(labels == "F")                     # cluster F beats in time
        if len(f_pos) > 3:
            start = rng.integers(0, max(1, len(labels) - 3 * len(f_pos)))
            new = np.sort(rng.choice(np.arange(start, min(len(labels), start + 3 * len(f_pos))), len(f_pos), replace=False))
            others = labels[labels != "F"]
            labels = np.empty(len(labels), dtype=object); labels[new] = "F"
            labels[np.setdiff1d(np.arange(len(labels)), new)] = others
        offset = rng.normal(0, 1.2, len(COLS))                     # patient shift
        twist = {c: rng.normal(0, 0.8, len(COLS)) for c in TOTALS}  # subject-specific class look
        X = np.stack([base[c] + offset + twist[c] for c in labels]) + rng.normal(0, 0.6, (len(labels), len(COLS)))
        rr = rng.uniform(0.6, 1.1) * np.where(np.isin(labels, ["S", "V"]), 0.7, 1.0) * rng.lognormal(0, 0.05, len(labels))
        X[:, COLS.index("rr_previous")] = rr
        X[:, COLS.index("rr_next")] = np.r_[rr[1:], np.nan]
        X[:, COLS.index("rr_median_previous_10")] = pd.Series(rr).rolling(10, min_periods=1).median().to_numpy()
        X[:, COLS.index("rr_previous_ratio")] = rr / X[:, COLS.index("rr_median_previous_10")]
        X[:, COLS.index("rr_next_ratio")] = X[:, COLS.index("rr_next")] / X[:, COLS.index("rr_median_previous_10")]
        X[0, [COLS.index(c) for c in ["rr_previous", "rr_median_previous_10", "rr_previous_ratio"]]] = np.nan
        sample = np.cumsum((rr * 360).astype(int)) + 100
        if subj == "201_202":
            h = len(labels) // 2
            records = np.array(["201"] * h + ["202"] * (len(labels) - h))
            sample[h:] = sample[h:] - sample[h] + 100
        else:
            records = np.array([subj] * len(labels))
        X_parts.append(pd.DataFrame(X, columns=COLS))
        M_parts.append(pd.DataFrame({"record": records, "subject_id": subj, "sample": sample,
                                     "symbol": labels, "label": labels}))
    X_features = pd.concat(X_parts, ignore_index=True)
    metadata = pd.concat(M_parts, ignore_index=True)
    # same global order as the real cache: by record, then sample
    order = np.lexsort((metadata["sample"].to_numpy(), metadata["record"].to_numpy()))
    X_features, metadata = X_features.iloc[order].reset_index(drop=True), metadata.iloc[order].reset_index(drop=True)
    assert len(X_features) == 100693
    bundle = {"X_features": X_features, "metadata": metadata, "feature_columns": COLS,
              "waveform_metadata": metadata[["record", "subject_id", "sample"]].copy(), "synthetic": True}
    out = Path(out_dir) / "v6"
    out.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(bundle, out / "mitdb_features_v6.pkl")
    print("Wrote", out / "mitdb_features_v6.pkl", metadata["label"].value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
