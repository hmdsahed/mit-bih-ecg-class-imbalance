"""Many training seeds of the Zhang-style CNN and of our CNN (notebook 33, docs/PLAN_33_seed_stability.md).

    python -m src.seed_study OUT_DIR [--workers 4]

Trains every missing run and saves weights, DS1 validation and DS2 probabilities in OUT_DIR, one pair of files per
model. Runs that are already saved are skipped, so it can be stopped and started again. No DS2 score is printed.
"""
import argparse
import multiprocessing as mp
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .repro.common import AAMI_STANDARD

DS1, DS2 = [str(r) for r in cfg.DS1], [str(r) for r in cfg.DS2]
ZHANG_VAL = ["106", "114", "116", "124", "215", "220"]      # DS1 fold 0 of notebook 24
ZHANG_ARMS = {"original": ("global", "beats"), "patient_val": ("global", "patients"), "strict": ("causal", "patients")}
ZHANG_MAX_EPOCHS = 60
SEEDS = {"zhang_original": range(1, 21), "zhang_strict": range(1, 21), "cnn": range(1, 11), "zhang_patient_val": range(1, 11)}


def jobs():
    """(arm, seed, fold); arms alternate so that no arm depends on the time of day or on the machine's load."""
    out = []
    for s in range(1, 21):
        out += [(f"zhang_{a}", s, None) for a in ("original", "strict")]
        if s in SEEDS["cnn"]:
            out += [("cnn", s, k) for k in range(4)]
    return out + [("zhang_patient_val", s, None) for s in SEEDS["zhang_patient_val"]]


def name(job):
    arm, seed, fold = job
    return f"{arm}_s{seed:02d}" + ("" if fold is None else f"_f{fold}")


def zhang_data(raw_dir=None):
    from .repro import zhang as ZH
    parts = [ZH.build_record(r, raw_dir or cfg.RAW_DIR) for r in cfg.RECORDS]
    D, seg = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
    y = np.array([cfg.CLASSES.index(AAMI_STANDARD[s]) for s in D["symbol"]])
    return D, seg, y


def run_zhang(data, arm, seed):
    from .repro import zhang as ZH
    D, seg, y = data
    rr, val = ZHANG_ARMS[arm]
    rec = D["record"].to_numpy().astype(str)
    tr_all, te = np.flatnonzero(np.isin(rec, DS1)), np.flatnonzero(np.isin(rec, DS2))
    subj = np.zeros(len(y), np.int64)
    subj[tr_all] = [DS1.index(r) for r in rec[tr_all]]
    if val == "beats":                                       # as notebook 24
        perm = np.random.default_rng(seed).permutation(tr_all)
        va, tr = np.sort(perm[:len(perm) // 5]), np.sort(perm[len(perm) // 5:])
    else:
        isva = np.isin(rec[tr_all], ZHANG_VAL)
        tr, va = tr_all[~isva], tr_all[isva]
    X = ZH.make_input(seg, ZH.rr_inputs(D, rr))
    model, hist = ZH.train(X, y, subj, tr, va, seed, "cpu", max_epochs=ZHANG_MAX_EPOCHS)
    P = lambda i: ZH.softmax(ZH.predict_logits(model, X, i, "cpu"))
    return ({k: v.cpu() for k, v in model.state_dict().items()},
            {"va": va, "P_va": P(va), "P_ds2": P(te), "hist": hist, "best_val": hist.min()})


def run_cnn(data, seed, fold):
    from sklearn.model_selection import StratifiedGroupKFold
    from . import strict_models as SM
    ds1, ds2 = data
    m = SM._cnn_train(ds1, seed, fold, "cpu")
    net = SM.BeatNet()
    net.load_state_dict(m["state"])
    P = lambda X, rr: SM._cnn_predict(net, X, ((rr - m["mu"]) / m["sd"]).astype(np.float32), "cpu")
    rec, _, y, rr, X = ds1
    va = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=20261215).split(np.zeros(len(y)), y, groups=rec))[fold][1]
    return m, {"va": va, "P_va": P(X[va], rr[va]), "P_ds2": P(ds2[4], ds2[3]), "best_ep": m["best_ep"], "best_val": m["best_val_f1"]}


_DATA = {}


def _init():
    import torch
    torch.set_num_threads(1)


def _one(args):
    import torch
    job, out = args
    arm, seed, fold = job
    f_npz, f_pt = Path(out) / f"{name(job)}.npz", Path(out) / f"{name(job)}.pt"
    if f_npz.exists() and f_pt.exists():
        return name(job), 0.0
    t = time.time()
    if arm == "cnn":
        if "cnn" not in _DATA:
            from . import strict_models as SM
            _DATA["cnn"] = tuple(SM.cnn_data([r for r in cfg.RECORDS if str(r) in s], cfg.RAW_DIR) for s in (DS1, DS2))
        w, res = run_cnn(_DATA["cnn"], seed, fold)
    else:
        if "zhang" not in _DATA:
            _DATA["zhang"] = zhang_data()
        w, res = run_zhang(_DATA["zhang"], arm[6:], seed)
    res["secs"] = time.time() - t
    with tempfile.TemporaryDirectory() as td:                # weights first; the npz marks a finished run
        torch.save(w, f"{td}/w.pt")
        np.savez_compressed(f"{td}/r.npz", **res)
        for a, b in ((f"{td}/w.pt", f_pt), (f"{td}/r.npz", f_npz)):
            shutil.copyfile(a, f"{b}.part")
            os.replace(f"{b}.part", b)
    return name(job), res["secs"]


def trim(x):
    """float32 with a 10-bit mantissa (relative error below 0.05%), so that the file compresses well."""
    m = np.asarray(x, np.float32).copy().view(np.uint32)
    return ((m + 0x1000) & 0xFFFFE000).view(np.float32)


def collect(models_dir, out_dir):
    """Saved models -> two small files for notebook 33: DS2 probabilities per seed, and one row per trained model."""
    from .repro import zhang as ZH
    from . import strict_models as SM
    missing = [name(j) for j in jobs() if not (Path(models_dir) / f"{name(j)}.npz").exists()]
    assert not missing, f"not trained yet: {missing}"
    D, _, yz = zhang_data()
    rz = D["record"].to_numpy().astype(str)
    c1, c2 = (SM.cnn_data([r for r in cfg.RECORDS if str(r) in s], cfg.RAW_DIR)[:3] for s in (DS1, DS2))
    te = np.isin(rz, DS2)
    beats = {"zhang": pd.DataFrame({"record": rz[te], "sample": D["sample"].to_numpy()[te], "y": yz[te]}),
             "cnn": pd.DataFrame({"record": c2[0].astype(str), "sample": c2[1], "y": c2[2]})}
    P, runs = {}, []
    for job in jobs():
        arm, seed, fold = job
        with np.load(Path(models_dir) / f"{name(job)}.npz") as f:
            r = {k: f[k] for k in f.files}
        yv = (c1[2] if arm == "cnn" else yz)[r["va"]]
        t, p = yv == 1, r["P_va"].argmax(1) == 1
        runs.append({"model": name(job), "arm": arm, "seed": seed, "fold": fold, "epochs": len(r["hist"]) if "hist" in r else np.nan,
                     "best_epoch": int(r["hist"].argmin()) if "hist" in r else int(r["best_ep"]), "best_val": float(r["best_val"]),
                     "val_S_beats": int(t.sum()), "val_S_F1": 2 * (t & p).sum() / max(1, t.sum() + p.sum()), "minutes": float(r["secs"]) / 60})
        P.setdefault((arm, seed), []).append(r["P_ds2"])
    P = {f"{a}_s{s:02d}": np.mean(x, 0).astype(np.float32) for (a, s), x in P.items()}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for k, b in beats.items():
        for run, x in P.items():
            if run.startswith(k):
                assert len(x) == len(b)
                b[f"{run}_pred"] = x.argmax(1).astype(np.int8)          # exact decision, before rounding
                for i, c in enumerate(cfg.CLASSES[1:], 1):       # N = 1 - (S + V + F), so it is not stored
                    b[f"{run}_{c}"] = trim(x[:, i])
        b.to_parquet(Path(out_dir) / f"33_probs_DS2_{k}.parquet", index=False, compression="zstd", compression_level=19,
                     use_dictionary=False, column_encoding={c: "BYTE_STREAM_SPLIT" for c in b.columns[3:] if b[c].dtype == np.float32})
    pd.DataFrame(runs).to_csv(Path(out_dir) / "33_training_runs.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--collect", metavar="RESULTS_DIR", help="no training: write the input files of notebook 33")
    a = ap.parse_args()
    if a.collect:
        return collect(a.out, a.collect)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs() if not (Path(a.out) / f"{name(j)}.npz").exists()]
    print(f"{len(todo)} of {len(jobs())} models to train", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, _init) as pool:
        for i, (n, s) in enumerate(pool.imap_unordered(_one, [(j, a.out) for j in todo]), 1):
            print(f"[{(time.time() - t0) / 60:6.1f} min] {i}/{len(todo)} {n} ({s / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
