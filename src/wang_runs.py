"""All Wang et al. 2020 trainings of notebook 36 (docs/PLAN_36_wang_reproduction.md).

    python -m src.wang_runs OUT_DIR choice   [--workers 4]   # DS1 loss choice: 2 losses x seeds 1-3 x 4 DS1 folds
    python -m src.wang_runs OUT_DIR main     [--workers 4]   # 20 seeds per arm, trained on DS1, DS2 probabilities
    python -m src.wang_runs OUT_DIR external [--workers 4]   # strict models on SVDB and INCART (inference only)

Every run is saved in OUT_DIR/runs (weights, RR scaler, probabilities); runs already saved are skipped, so the script can
be stopped and started again. The choice stage prints DS1 validation scores only; no other stage prints a score.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg

DS1, DS2 = [str(r) for r in cfg.DS1], [str(r) for r in cfg.DS2]
SEEDS, CHOICE_SEEDS, LOSSES = range(1, 21), range(1, 4), ("focal", "ce")
NB24 = cfg.RESULTS_DIR / "2026-12-15_reproduce_strict_24" / "24_run_summary.json"
TIE = 0.01


def ds1_folds():
    """The 4 DS1 patient folds of notebook 24 (also used by our CNN and by Zhang-style validation)."""
    f = json.load(open(NB24))["ds1_folds"]
    return {r: int(k) for k, rs in f.items() for r in rs}


def data(out, db="mit"):
    """Wang beats and RR features of one database, built once and cached in OUT_DIR/data."""
    from joblib import Parallel, delayed
    from .repro import wang as W
    d = Path(out) / "data"
    d.mkdir(parents=True, exist_ok=True)
    fD, fX = d / f"{db}.parquet", d / f"{db}_beats.npy"
    if fD.exists() and fX.exists():
        return pd.read_parquet(fD), np.load(fX)
    if db == "mit":
        recs, raw = cfg.RECORDS, cfg.RAW_DIR
    elif db == "svdb":
        from . import svdb
        recs, raw = svdb.RECORDS, svdb.CONVERTED
    else:
        from . import incart
        recs, raw = incart.RECORDS, incart.CONVERTED
    parts = Parallel(n_jobs=-1)(delayed(W.build_record)(r, raw) for r in recs)
    D, X = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
    D.to_parquet(fD)
    np.save(fX, X)
    return D, X


def chosen_loss(out):
    f = Path(out) / "loss_choice.json"
    return json.load(open(f))["loss"] if f.exists() else None


def arms(out):
    loss = chosen_loss(out)
    assert loss is not None, "run the choice stage first"
    a = {"original": ("global", "focal"), "strict": ("causal", loss)}
    if loss != "focal":
        a["step2"] = ("causal", "focal")
    return a


def run(job, out):
    import torch
    from sklearn.preprocessing import RobustScaler
    from .repro import wang as W
    torch.set_num_threads(1)
    stage, arm, seed, fold = job
    f = Path(out) / "runs" / name(job)
    if f.with_suffix(".npz").exists():
        return
    D, X = data(out)
    rec, y = D["record"].to_numpy().astype(str), D["y"].to_numpy()
    if stage == "choice":
        fo = ds1_folds()
        isva = np.array([fo.get(r, -1) == fold for r in rec])
        tr, te = np.flatnonzero(np.isin(rec, DS1) & ~isva), np.flatnonzero(isva)
        rr, loss = "causal", arm
    else:
        tr, te = np.flatnonzero(np.isin(rec, DS1)), np.flatnonzero(np.isin(rec, DS2))
        rr, loss = arms(out)[arm]
    Rraw = W.rr_matrix(D, rr)
    sc = RobustScaler().fit(Rraw[tr])
    R = sc.transform(Rraw).astype(np.float32)
    log = []
    net = W.train(X, R, y, tr, seed, loss, log=log)
    torch.save(net.state_dict(), f.with_suffix(".pt"))
    np.savez(f.with_suffix(".tmp.npz"), te=te, P=W.predict_proba(net, X[te], R[te]).astype(np.float32),
             center=sc.center_, scale=sc.scale_, rr=rr, loss=loss, train_loss=np.array(log))
    os.replace(f.with_suffix(".tmp.npz"), f.with_suffix(".npz"))


def name(job):
    stage, arm, seed, fold = job
    return f"{stage}_{arm}_s{seed:02d}" + ("" if fold is None else f"_f{fold}")


def choose(out):
    """Pooled S-F1 of the out-of-fold DS1 predictions, per loss and seed; mean over seeds; ties keep focal loss."""
    D, _ = data(out)
    y = D["y"].to_numpy()
    rows = []
    for loss in LOSSES:
        for s in CHOICE_SEEDS:
            te, P = [], []
            for k in range(4):
                z = np.load(Path(out) / "runs" / (name(("choice", loss, s, k)) + ".npz"))
                te.append(z["te"]), P.append(z["P"])
            te, p = np.concatenate(te), np.concatenate(P).argmax(1)
            tp, ps, n = ((y[te] == 1) & (p == 1)).sum(), (p == 1).sum(), (y[te] == 1).sum()
            rows.append({"loss": loss, "seed": s, "DS1_val_S_F1": 2 * tp / (ps + n), "DS1_val_S_Se": tp / n,
                         "DS1_val_S_PPV": tp / max(ps, 1), "DS1_val_macro_F1": macro_f1(y[te], p)})
    T = pd.DataFrame(rows)
    T.to_csv(Path(out) / "loss_choice.csv", index=False)
    m = T.groupby("loss")["DS1_val_S_F1"].mean()
    loss = "ce" if m["ce"] > m["focal"] + TIE else "focal"
    json.dump({"loss": loss, "mean_DS1_val_S_F1": m.to_dict(), "tie": TIE}, open(Path(out) / "loss_choice.json", "w"), indent=1)
    print(T.round(3).to_string(index=False))
    print("mean DS1 validation S-F1:", m.round(4).to_dict(), "-> strict loss:", loss)
    return loss


def macro_f1(y, p):
    f = []
    for c in range(4):
        tp, ps, n = ((y == c) & (p == c)).sum(), (p == c).sum(), (y == c).sum()
        f.append(2 * tp / (ps + n) if ps + n else np.nan)
    return float(np.nanmean(f))


def external(out, workers):
    """SVDB and INCART probabilities of every strict seed (and step 2 if it exists)."""
    import torch
    from joblib import Parallel, delayed
    from .repro import wang as W
    from . import svdb, incart
    svdb.prepare(), incart.prepare()
    for db in ("svdb", "incart"):
        D, X = data(out, db)
        f = Path(out) / f"probs_{db}.npz"
        if f.exists():
            continue
        res = {}
        for arm, (rr, _) in arms(out).items():
            if arm == "original":
                continue
            Rraw = W.rr_matrix(D, rr)

            def one(s):
                torch.set_num_threads(1)
                z = np.load(Path(out) / "runs" / (name(("main", arm, s, None)) + ".npz"))
                net = W.WangNet()
                net.load_state_dict(torch.load(Path(out) / "runs" / (name(("main", arm, s, None)) + ".pt"), weights_only=True))
                R = ((Rraw - z["center"]) / z["scale"]).astype(np.float32)
                return W.predict_proba(net, X, R).astype(np.float32)
            for s, P in zip(SEEDS, Parallel(n_jobs=workers)(delayed(one)(s) for s in SEEDS)):
                res[f"{arm}_s{s:02d}"] = P
        np.savez(f, **res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("stage", choices=["choice", "main", "external"])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    (Path(a.out) / "runs").mkdir(parents=True, exist_ok=True)
    data(a.out)
    if a.stage == "external":
        return external(a.out, a.workers)
    if a.stage == "choice":
        jobs = [("choice", l, s, k) for s in CHOICE_SEEDS for l in LOSSES for k in range(4)]
    else:
        jobs = [("main", arm, s, None) for s in SEEDS for arm in arms(a.out)]       # arms alternate within a seed
    todo = [j for j in jobs if not (Path(a.out) / "runs" / (name(j) + ".npz")).exists()]
    print(f"{len(jobs) - len(todo)} of {len(jobs)} runs already saved; training {len(todo)} with {a.workers} workers")
    with mp.get_context("spawn").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(_run, [(j, a.out) for j in todo]), 1):
            print(f"  {i}/{len(todo)} done", flush=True)
    if a.stage == "choice":
        choose(a.out)


def _run(args):
    run(*args)


if __name__ == "__main__":
    main()
