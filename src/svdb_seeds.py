"""Models of the seed study (notebook 33) on SVDB, inference only (notebook 34, docs/PLAN_34_round2_svdb_seeds.md).

    python -m src.svdb_seeds SEEDS_MODELS_DIR NB27_WEIGHTS_DIR OUT_FILE

Writes one row per scored beat of notebook 31: exact decision (N, S, V, F = 0..3) of every seed, and rounded S, V, F
probabilities (not for the original protocol, to keep the file small). Stops if notebook 27's weights do not reproduce notebook 31's saved predictions. Prints no score.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as cfg, strict_models as SM, svdb
from .repro import zhang as ZH
from .seed_study import SEEDS, trim

P31 = cfg.RESULTS_DIR / "2026-12-25_svdb_strict_31" / "31_predictions.parquet"
RR = {"zhang_strict": "causal", "zhang_original": "global"}


def zhang_probs(X, file):
    state = torch.load(file, map_location="cpu", weights_only=True)
    net = ZH.ZhangNet(state["adv.weight"].shape[0])
    net.load_state_dict(state)
    return ZH.softmax(ZH.predict_logits(net, X, np.arange(len(X)), "cpu"))


def cnn_probs(X, rr, files):
    out = []
    for f in files:
        m = torch.load(f, map_location="cpu", weights_only=False)
        net = SM.BeatNet()
        net.load_state_dict(m["state"])
        out.append(SM._cnn_predict(net, X, ((rr - m["mu"]) / m["sd"]).astype(np.float32), torch.device("cpu")))
    return np.mean(out, 0)


def main(seeds_dir, nb27_dir, out_file):
    seeds_dir, nb27 = Path(seeds_dir), Path(nb27_dir)
    shifts = svdb.prepare()
    ref = pd.read_csv(P31.parent / "31_svdb_records.csv", dtype={"record": str}).set_index("record")["R_shift"]
    assert ref.to_dict() == shifts, "conversion differs from notebook 31"

    P = pd.read_parquet(P31)
    P = P[P["db"].astype(str) == "SVDB"]
    keep = P[[f"pred_{m}" for m in SM.METHODS]].notna().all(axis=1)
    P = P[keep].astype({"record": str}).reset_index(drop=True)
    key = P[["record", "sample"]]

    parts = [ZH.build_record(r, svdb.CONVERTED) for r in svdb.RECORDS]
    D, seg = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
    rec, smp, _, rr, Xc = SM.cnn_data(svdb.RECORDS, svdb.CONVERTED)

    def rows(r, s):                                                  # position of every scored beat in the method's own table
        t = pd.DataFrame({"record": np.asarray(r).astype(str), "sample": np.asarray(s, int), "i": np.arange(len(s))})
        i = key.merge(t, on=["record", "sample"], how="left", validate="one_to_one")["i"]
        assert i.notna().all()
        return i.to_numpy(int)
    iz, ic = rows(D["record"], D["sample"]), rows(rec, smp)
    Xz = {k: ZH.make_input(seg, ZH.rr_inputs(D, k))[iz] for k in ("causal", "global")}
    Xc, rr = Xc[ic], rr[ic]

    def check(name, probs, col):
        old = P[col].astype(str).map({c: i for i, c in enumerate(cfg.CLASSES)}).to_numpy()
        d = int((probs.argmax(1) != old).sum())
        print(f"check against notebook 31, {name}: {d} of {len(old):,} decisions differ", flush=True)
        assert d <= 5, "not the same model or data"
    for s in SM.SEEDS:
        check(f"Zhang seed {s}", zhang_probs(Xz["causal"], nb27 / f"zhang_strict_s{s}_e60_full.pt"), f"pred_s{s}_Zhang")
        check(f"CNN seed {s}", cnn_probs(Xc, rr, [nb27 / f"ours_cnn_rr_causal_s{s}_f{k}_full.pt" for k in range(4)]), f"pred_s{s}_CNN")

    out = {"record": P["record"], "sample": P["sample"], "y": P["label"].astype(str).map({c: i for i, c in enumerate(cfg.CLASSES)}).astype(np.int8)}
    for arm in ("zhang_strict", "zhang_original", "cnn"):
        for s in SEEDS[arm]:
            n = f"{arm}_s{s:02d}"
            p = (cnn_probs(Xc, rr, [seeds_dir / f"{n}_f{k}.pt" for k in range(4)]) if arm == "cnn" else zhang_probs(Xz[RR[arm]], seeds_dir / f"{n}.pt"))
            out[f"{n}_pred"] = p.argmax(1).astype(np.int8)
            for i, c in enumerate(cfg.CLASSES[1:], 1):
                if arm == "zhang_original":                              # decisions are enough, keeps the file small
                    break
                out[f"{n}_{c}"] = trim(p[:, i])
        print("done", arm, flush=True)
    out = pd.DataFrame(out)
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_file, index=False, compression="zstd", compression_level=15, use_dictionary=["record"],
                   column_encoding={c: "BYTE_STREAM_SPLIT" for c in out if out[c].dtype == np.float32})


if __name__ == "__main__":
    main(*sys.argv[1:4])
