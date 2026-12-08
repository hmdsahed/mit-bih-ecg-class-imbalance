"""Write a SYNTHETIC stand-in for a notebook 06 run folder (.npz per fold, predictions_primary.pkl,
fold_parameters.csv, pooled_metrics.csv). Only for testing notebook 14 without the real 06 run.

Usage: python tests/make_synthetic_06_outputs.py <out_dir>
  -> <out_dir>/artifacts/baseline_loso_v6_fixed/run_synthetic/
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["N", "S", "V", "F"]
GRID = np.round(np.arange(0.02, 0.9801, 0.01), 2)
MODELS = ["M3_XGB", "M1_RF"]


def softmax_T(p, T):
    z = np.log(np.clip(p, 1e-8, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def select_v(yv, pv):
    P = yv.sum()
    o = np.argsort(-pv, kind="stable")
    cum = np.r_[0, np.cumsum(yv[o])]
    k = np.searchsorted(-pv[o], -GRID, side="right")
    tp = cum[k]
    f1 = 2 * tp / np.maximum(2 * tp + (k - tp) + (P - tp), 1)
    c = GRID[np.isclose(f1, f1.max(), atol=1e-12)]
    return float(c[np.argmin(np.abs(c - 0.5))])


def rule06(p, tau):
    others = [0, 1, 3]
    pred = np.asarray(others)[np.argmax(p[:, others], 1)]
    pred[p[:, 2] >= tau] = 2
    return pred


def main(out):
    out = Path(out)
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "make_synthetic_v6.py"), str(out)], check=True)
    bundle = pd.read_pickle(out / "v6" / "mitdb_features_v6.pkl")
    meta = bundle["metadata"]
    y = meta["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    g = meta["subject_id"].astype(str).to_numpy()
    subjects = sorted(np.unique(g))
    run = out / "artifacts" / "baseline_loso_v6_fixed" / "run_synthetic"
    run.mkdir(parents=True, exist_ok=True)
    pooled, fparams, preds = [], [], []
    for mi, model in enumerate(MODELS):
        rng = np.random.default_rng(100 + mi)
        sep = np.array([0, 2.0, 3.5, 1.0])                      # class signal
        shift = rng.normal(0, 1.0, (len(subjects), 4)) * np.array([0, 1, 0.6, 1.5])   # patient miscalibration
        sidx = np.array([subjects.index(s) for s in g])

        def raw_probs(extra_shift_scale):
            z = rng.normal(0, 1, (len(y), 4))
            z[np.arange(len(y)), y] += sep[y]
            z += extra_shift_scale * shift[sidx]
            z[:, 0] += 2.5                                       # prior towards N
            e = np.exp(z - z.max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)

        oof_all = raw_probs(0.3)                                 # training-patient OOF: little shift
        test_all = raw_probs(1.0)                                # held-out patient: full shift
        allp, allpred = np.zeros((len(y), 4)), np.zeros(len(y), int)
        for f, s in enumerate(subjects):
            te = np.flatnonzero(g == s)
            tr = np.flatnonzero(g != s)
            T = 1.1
            oof_cal = softmax_T(oof_all[tr], T)
            tau = select_v((y[tr] == 2).astype(int), oof_cal[:, 2])
            seeds = [softmax_T(np.clip(test_all[te] * rng.lognormal(0, 0.05, (len(te), 4)), 1e-9, None), T) for _ in range(3)]
            seeds = [p / p.sum(1, keepdims=True) for p in seeds]
            ens = np.mean(seeds, 0)
            pred = rule06(ens, tau)
            params = {"model": model, "fold": f, "test_subject": s, "config_id": "synthetic00", "temperature": T,
                      "temperature_at_bound": False, "v_threshold": tau, "threshold_status": "oof_max_V_F1",
                      "oof_v_f1": 0.0, "n_oof_v": int((y[tr] == 2).sum()), "n_fits": 8, "nonconverged_fits": 0,
                      "elapsed_s": 0.0, "synthetic": True}
            np.savez_compressed(run / f"{model}_fold{f:02d}_subject_{s}.npz", test_rows=te.astype(np.int32),
                                probs_seed=np.stack(seeds).astype(np.float32), probs_ens=ens.astype(np.float32),
                                pred_seed=np.stack([rule06(p, tau) for p in seeds]).astype(np.int8), pred_ens=pred.astype(np.int8),
                                oof_rows=tr.astype(np.int32), oof_probs_raw=oof_all[tr].astype(np.float32),
                                oof_inner_fold=(np.arange(len(tr)) % 5).astype(np.int8), seeds=np.array([42, 123, 2026]),
                                params_json=np.array(json.dumps(params)))
            fparams.append(params)
            allp[te], allpred[te] = ens, pred
        cm = np.bincount(y * 4 + allpred, minlength=16).reshape(4, 4)
        f1 = 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
        pooled.append({"model": model, "variant": "strategy (seed average)", "macro_f1": f1.mean(),
                       **{f"{c}_f1": f1[i] for i, c in enumerate(CLASSES)}})
        t = meta[["record", "subject_id", "sample", "symbol", "label"]].rename(columns={"label": "y_true"}).copy()
        t["row"] = np.arange(len(t)); t["fold"] = [subjects.index(s) for s in g]; t["model"] = model
        t["y_pred"] = np.asarray(CLASSES)[allpred]
        for i, c in enumerate(CLASSES):
            t[f"prob_{c}"] = allp[:, i]
        preds.append(t)
    pd.DataFrame(pooled).to_csv(run / "pooled_metrics.csv", index=False)
    pd.DataFrame(fparams).to_csv(run / "fold_parameters.csv", index=False)
    pd.concat(preds, ignore_index=True).to_pickle(run / "predictions_primary.pkl")
    print("Wrote", run)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic_data")
