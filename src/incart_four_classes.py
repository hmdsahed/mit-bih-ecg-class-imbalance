"""Four-class INCART counts of the 20 single models of Zhang-style and Saenz-Cogollo (notebook 43, docs/PLAN_43_seed_test_joint_table.md).

    python -m src.incart_four_classes ZHANG_MODELS_DIR OUT_FILE      # ZHANG_MODELS_DIR: weights of notebook 33 (zhang_strict_sNN.pt)

Inference only for Zhang-style; the forests of Saenz-Cogollo are fitted again on DS1 (seconds). One row per method, seed, patient
and class: TP, FP, FN. Stops if the S decisions differ from those of notebook 42.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from . import config as cfg, incart
from .next_rr import SEEDS, aami, published_beats, source
from .repro import zhang as ZH

R42 = cfg.RESULTS_DIR / "2026-12-27_next_rr_42"


def counts(method, keys, y, preds):
    k = published_beats(method, "INCART").merge(keys.reset_index(drop=True).reset_index(), on=["record", "sample"], validate="one_to_one")
    i, unit = k["index"].to_numpy(int), k["record"].map(incart.PATIENT_OF).to_numpy(str)
    old = pd.read_parquet(R42 / f"42_S_decisions_{method}_INCART.parquet").astype({"record": str})
    assert (old["record"].to_numpy() == k["record"].to_numpy()).all() and (old["sample"].to_numpy() == k["sample"].to_numpy()).all()
    rows = []
    for j, p in enumerate(preds):
        p, t = p[i], y[i]
        d = int(((p == 1) != old[f"without_{j:02d}"].to_numpy()).sum())
        assert d <= 5, f"{method} seed {j + 1}: {d} S decisions differ from notebook 42"
        for u in np.unique(unit):
            m = unit == u
            rows += [(method, j + 1, u, c, int(((t == c) & (p == c) & m).sum()), int(((t != c) & (p == c) & m).sum()), int(((t == c) & (p != c) & m).sum())) for c in range(4)]
    print(method, "20 seeds, S decisions equal to notebook 42", flush=True)
    return rows


def main(models, out):
    recs, raw = source("INCART")
    parts = Parallel(4)(delayed(ZH.build_record)(r, raw) for r in recs)
    D, seg = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
    X = ZH.make_input(seg, ZH.rr_inputs(D, "causal"))

    def one(s):
        state = torch.load(Path(models) / f"zhang_strict_s{s:02d}.pt", map_location="cpu", weights_only=True)
        net = ZH.ZhangNet(state["adv.weight"].shape[0])
        net.load_state_dict(state)
        return ZH.predict_logits(net, X, np.arange(len(X)), "cpu").argmax(1)
    rows = counts("Zhang", D[["record", "sample"]].astype({"record": str}), aami(D["symbol"]), [one(s) for s in SEEDS])

    from sklearn.ensemble import RandomForestClassifier
    from .strict_models import SAENZ_TREES, StrictModels
    M = StrictModels()
    D1, D = (M._sz_features(*source(db), db.lower()).reset_index(drop=True) for db in ("DS1", "INCART"))
    top, _ = M._saved("saenz_rf_k3_full.joblib", M._sz_fit)
    code = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}
    preds = [np.array([code[c] for c in RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=s, n_jobs=-1).fit(D1[top].to_numpy(), D1["their_label"].to_numpy()).predict(D[top].to_numpy())])
             for s in SEEDS]
    rows += counts("Saenz", D[["record", "sample"]].astype({"record": str}), aami(D["symbol"]), preds)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["method", "seed", "patient", "class", "TP", "FP", "FN"]).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
