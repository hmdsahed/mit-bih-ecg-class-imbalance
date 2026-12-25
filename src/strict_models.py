"""The four strict models of notebooks 23, 24 and 27, ready to test on any database in MIT-BIH format.

    M = StrictModels()
    df = M.predict("Zhang", records, raw_dir, tag="svdb")     # record, sample, pred, pS (+ pred_s<seed> for the two CNNs)

All are trained on MIT-BIH DS1 only. A trained model is saved in DATA_DIR/cache_nb27 (same files as notebook 27)
and loaded the next time. The code of each method is that of notebook 27; nothing is tuned here.
A database is a folder of WFDB records at 360 Hz whose first lead is called MLII.
"""
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as cfg
from .data import load_record
from .metrics import summary
from .repro import mondejar as MG, saenz as SZ, zhang as ZH
from .repro.common import AAMI_STANDARD
from .utils import get_device, set_seed

CLASSES = np.array(cfg.CLASSES)
S = cfg.CLASSES.index("S")
DS1, DS2 = [str(r) for r in cfg.DS1], [str(r) for r in cfg.DS2]
SEEDS = (42, 123, 2026)
METHODS = ("CNN", "Mondejar", "Saenz", "Zhang")
ZHANG_VAL = ["106", "114", "116", "124", "215", "220"]       # held-out DS1 patients (notebook 24, fold 0)
MG_MEMBERS, SVM_C = ("RR", "myMorph"), 0.001                 # chosen on DS1 (notebook 24)
SAENZ_K, SAENZ_TREES = 3, 40                                 # chosen on DS1 (notebook 24)
ZHANG_MAX_EPOCHS = 60


# ------------------------------------------------------------------ CNN + causal RR (notebook 23)
WIN_BEFORE, WIN_AFTER = 100, 150


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout)))

    def forward(self, x):
        return F_.relu(self.b2(self.c2(F_.relu(self.b1(self.c1(x))))) + self.skip(x))


class BeatNet(nn.Module):
    def __init__(self, w=32, p_drop=0.3, n_rr=5):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(1, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU(),
                                 ResBlock(w, w, 1), ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w, 1),
                                 ResBlock(2 * w, 4 * w, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.rr = nn.Sequential(nn.Linear(n_rr, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(4 * w + 32, 64), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(64, 4))

    def forward(self, x, rr):
        return self.head(torch.cat([self.cnn(x.unsqueeze(1)), self.rr(rr)], 1))


def cnn_record(record, raw_dir):
    sig, samples, symbols = load_record(record, raw_dir)
    anchor = np.isin(symbols, list(cfg.RR_ANCHOR_SYMBOLS))
    s, sym = samples[anchor], symbols[anchor]
    assert np.all(np.diff(s) > 0)
    rr = np.diff(s) / cfg.FS
    pre, post = np.r_[np.nan, rr], np.r_[rr, np.nan]
    local = pd.Series(pre).rolling(10, min_periods=1).mean().to_numpy()
    avg = pd.Series(pre, index=pd.to_timedelta(s / cfg.FS, unit="s")).rolling("300s", min_periods=1).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.column_stack([pre / avg, post / avg, local / avg, pre / local, post / pre])
    f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
    f = np.log(np.clip(f, 0.1, 10.0)).astype(np.float32)
    keep = np.isin(sym, list(cfg.AAMI)) & (s - WIN_BEFORE >= 0) & (s + WIN_AFTER <= len(sig))
    X = np.stack([sig[i - WIN_BEFORE: i + WIN_AFTER] for i in s[keep]]).astype(np.float32)
    return np.full(keep.sum(), str(record)), s[keep], np.array([cfg.CLASSES.index(cfg.AAMI[x]) for x in sym[keep]]), f[keep], X


def cnn_data(records, raw_dir):
    return [np.concatenate(p) for p in zip(*[cnn_record(r, raw_dir) for r in records])]


def _augment(x, g):
    n = x.shape[0]
    x = x * torch.empty(n, 1).uniform_(0.9, 1.1, generator=g)
    x = x + torch.empty(n, 1).uniform_(-0.1, 0.1, generator=g)
    x = x + 0.03 * torch.randn(x.shape, generator=g)
    return torch.roll(x, int(torch.randint(-5, 6, (1,), generator=g)), dims=1)


@torch.no_grad()
def _cnn_predict(model, X, rr, device, bs=2048):
    model.eval()
    return np.concatenate([torch.softmax(model(torch.from_numpy(X[i:i + bs]).to(device), torch.from_numpy(rr[i:i + bs]).to(device)).float(), 1).cpu().numpy()
                           for i in range(0, len(X), bs)])


def _cnn_train(data, seed, fold, device):
    rec, _, y, rr, X = data                                              # DS1 only
    a, b = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=20261215).split(np.zeros(len(y)), y, groups=rec))[fold]
    set_seed(seed * 100 + fold)
    g = torch.Generator().manual_seed(seed * 100 + fold)
    mu, sd = rr[a].mean(0), rr[a].std(0) + 1e-6
    rz = ((rr - mu) / sd).astype(np.float32)
    n = np.bincount(y[a], minlength=4).astype(float)
    cw = torch.tensor((n.sum() / (4 * np.maximum(n, 1))) ** 0.5, dtype=torch.float32, device=device)
    model = BeatNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, rt, yt = torch.from_numpy(X), torch.from_numpy(rz), torch.from_numpy(y)
    best, state, best_ep, wait = -1, None, -1, 0
    for ep in range(30):
        model.train()
        perm = a[torch.randperm(len(a), generator=g).numpy()]
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            loss = F_.cross_entropy(model(_augment(Xt[j], g).to(device), rt[j].to(device)), yt[j].to(device), weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = summary(CLASSES[y[b]], CLASSES[_cnn_predict(model, X[b], rz[b], device).argmax(1)])["macro_f1"]
        if f1 > best + 1e-4:
            best, best_ep, wait = f1, ep, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    return {"state": state, "mu": mu, "sd": sd, "best_ep": best_ep, "best_val_f1": best}


# ------------------------------------------------------------------ all four
class StrictModels:
    def __init__(self, cache_dir=None, mitdb_dir=None, device=None, n_jobs=-1):
        self.cache = cache_dir or cfg.DATA_DIR / "cache_nb27"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.mit, self.device, self.n_jobs = mitdb_dir or cfg.RAW_DIR, device or get_device(), n_jobs

    def predict(self, method, records, raw_dir, tag):
        """tag names the feature cache of this database."""
        return getattr(self, "_" + method.lower())([str(r) for r in records], raw_dir, tag)

    def _saved(self, name, fit, save=joblib.dump, load=joblib.load):
        f = self.cache / name
        if not f.exists():
            t = time.time()
            save(fit(), f)
            print(f"  trained {name} ({(time.time() - t) / 60:.1f} min)", flush=True)
        return load(f)

    @staticmethod
    def _frame(rec, sample, P, pred=None):
        return pd.DataFrame({"record": np.asarray(rec).astype(str), "sample": np.asarray(sample, int),
                             "pred": CLASSES[P.argmax(1)] if pred is None else pred, "pS": (P[:, S] / P.sum(1)).astype(np.float32)})

    # ---- CNN: 3 seeds x 4 DS1 folds, mean probability
    def _cnn(self, records, raw_dir, tag):
        rec, smp, _, rr, X = cnn_data(records, raw_dir)
        ds1 = None
        P = {}
        for s in SEEDS:
            for k in range(4):
                name = f"ours_cnn_rr_causal_s{s}_f{k}_full.pt"
                if not (self.cache / name).exists() and ds1 is None:
                    ds1 = self._cnn_ds1()
                m = self._saved(name, lambda: _cnn_train(ds1, s, k, self.device), torch.save, lambda f: torch.load(f, weights_only=False))
                net = BeatNet().to(self.device)
                net.load_state_dict(m["state"])
                P[s, k] = _cnn_predict(net, X, ((rr - m["mu"]) / m["sd"]).astype(np.float32), self.device)
        out = self._frame(rec, smp, np.mean(list(P.values()), 0))
        for s in SEEDS:
            out[f"pred_s{s}"] = CLASSES[np.mean([P[s, k] for k in range(4)], 0).argmax(1)]
        return out

    def _cnn_ds1(self):
        # DS1 beats in the order of cfg.RECORDS, as notebook 23
        return cnn_data([r for r in cfg.RECORDS if str(r) in DS1], self.mit)

    # ---- Mondéjar-Guerra 2019: SVM on RR + SVM on own morphology, product rule
    def _mg_features(self, records, raw_dir, tag):
        f = self.cache / f"mondejar_features_{tag}.parquet"
        if not f.exists():
            pd.concat(Parallel(self.n_jobs)(delayed(MG.build_record)(r, raw_dir) for r in records), ignore_index=True).to_parquet(f)
        return pd.read_parquet(f)

    def _mg_fit(self, desc):
        D = self._mg_features([str(r) for r in cfg.RECORDS], self.mit, "mit")
        D = D[D["record"].isin(DS1)].reset_index(drop=True)
        y = np.array([cfg.CLASSES.index(AAMI_STANDARD[s]) for s in D["symbol"]])
        X = MG.descriptor_matrix(D, desc, "causal")
        sc = StandardScaler().fit(X)
        cw = {c: len(y) / max(1, (y == c).sum()) for c in range(4)}
        return sc, SVC(C=SVM_C, kernel="rbf", gamma="auto", class_weight=cw, decision_function_shape="ovo").fit(sc.transform(X), y)

    def _mondejar(self, records, raw_dir, tag):
        D = self._mg_features(records, raw_dir, tag)
        assert set(D["record"]) == set(records), "feature cache belongs to other records"
        votes = []
        for d in MG_MEMBERS:
            sc, m = self._saved(f"mondejar_{d}_C{SVM_C}_full.joblib", lambda: self._mg_fit(d))
            X = sc.transform(MG.descriptor_matrix(D, d, "causal"))
            dec = Parallel(self.n_jobs)(delayed(m.decision_function)(x) for x in np.array_split(X, 32))
            votes.append(MG.ovo_votes(np.concatenate(dec), m.classes_))
        return self._frame(D["record"], D["sample"], MG.product_rule(votes))

    # ---- Saenz-Cogollo 2020: random forest on 3 features chosen on DS1
    def _sz_features(self, records, raw_dir, tag):
        f = self.cache / f"saenz_features_{tag}.parquet"
        if not f.exists():
            # The authors' 32-beat buffers run on from one record to the next. Each block therefore starts one record early
            # and drops it again: same values as one long run, but in parallel.
            def block(a, b):
                d = SZ.extract_own(records[max(a - 1, 0): b], raw_dir)
                return d[d["record"].isin(records[a:b])]
            pd.concat(Parallel(self.n_jobs)(delayed(block)(a, a + 6) for a in range(0, len(records), 6)), ignore_index=True).to_parquet(f)
        return pd.read_parquet(f)

    def _sz_fit(self):
        D = self._sz_features(DS1, self.mit, "ds1")
        feats = [c for c in D.columns if c not in ("record", "sample", "symbol", "their_label")]
        nsv = D[D["their_label"].isin(["N", "S", "V"])]
        mi = mutual_info_classif(nsv[feats].to_numpy(), nsv["their_label"].map({"N": 0, "S": 1, "V": 2}).to_numpy(), random_state=42)
        top = list(np.array(feats)[np.argsort(mi)[-1:0:-1]])[:SAENZ_K]
        return top, RandomForestClassifier(n_estimators=SAENZ_TREES, random_state=42, n_jobs=self.n_jobs).fit(D[top].to_numpy(), D["their_label"].to_numpy())

    def _saenz(self, records, raw_dir, tag):
        top, rf = self._saved(f"saenz_rf_k{SAENZ_K}_full.joblib", self._sz_fit)
        D = self._sz_features(records, raw_dir, tag)
        assert set(D["record"]) == set(records), "feature cache belongs to other records"
        P = rf.predict_proba(D[top].to_numpy())
        full = np.zeros((len(P), 5))                                     # N, S, V, F, other (Q)
        for j, c in enumerate(rf.classes_):
            full[:, cfg.CLASSES.index(c) if c in cfg.CLASSES else 4] += P[:, j]
        return self._frame(D["record"], D["sample"], full, rf.classes_[P.argmax(1)].astype(str))

    # ---- Zhang 2021: adversarial CNN, 3 seeds, mean probability
    def _zh_fit(self, seed):
        parts = [ZH.build_record(r, self.mit) for r in cfg.RECORDS]
        D, seg = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
        rec = D["record"].to_numpy()
        y = np.array([cfg.CLASSES.index(AAMI_STANDARD[s]) for s in D["symbol"]])
        tr = np.flatnonzero(np.isin(rec, DS1))
        subj = np.zeros(len(y), np.int64)
        subj[tr] = [DS1.index(r) for r in rec[tr]]
        val = np.isin(rec[tr], ZHANG_VAL)
        model, _ = ZH.train(ZH.make_input(seg, ZH.rr_inputs(D, "causal")), y, subj, tr[~val], tr[val], seed, self.device, max_epochs=ZHANG_MAX_EPOCHS)
        return model.state_dict()

    def _zhang(self, records, raw_dir, tag):
        parts = Parallel(self.n_jobs)(delayed(ZH.build_record)(r, raw_dir) for r in records)
        D, seg = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
        X = ZH.make_input(seg, ZH.rr_inputs(D, "causal"))
        P = {}
        for s in SEEDS:
            state = self._saved(f"zhang_strict_s{s}_e{ZHANG_MAX_EPOCHS}_full.pt", lambda: self._zh_fit(s), torch.save,
                                lambda f: torch.load(f, map_location=self.device))
            net = ZH.ZhangNet(state["adv.weight"].shape[0]).to(self.device)
            net.load_state_dict(state)
            P[s] = ZH.softmax(ZH.predict_logits(net, X, np.arange(len(X)), self.device))
        out = self._frame(D["record"], D["sample"], np.mean(list(P.values()), 0))
        for s in SEEDS:
            out[f"pred_s{s}"] = CLASSES[P[s].argmax(1)]
        return out
