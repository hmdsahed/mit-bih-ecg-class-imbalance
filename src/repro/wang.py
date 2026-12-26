"""Wang, Lu, Yang, Hong and Liu 2020, PeerJ Comput. Sci. 6:e324 (doi 10.7717/peerj-cs.324): CNN on the beat + 4 RR features, focal loss.

Public code: github.com/JackAndCole/Deep-Neural-Network-For-Heartbeat-Classification (MIT licence, commit 45663e9),
Keras 2.3.1 / TF 1.15. This is a PyTorch port of `preprocessing.py` and `main.py`:

* lead: channel 0 of every record (V5 in record 114, as their code);
* baseline: median filters of 71 then 215 samples; R moved to the maximum within +-18 samples;
* beat: 90 samples before R, 110 after (200 samples, raw mV, no scaling);
* RR over every beat annotation (non-beat marks dropped): pre, post, pre/post, mean of the last 10;
  pre, post and local minus the mean RR of the **whole record** (original) or of the **trailing 5 min** (strict);
* first and last beat of a record are not used; labels: AAMI, e and j are N, Q beats are not used;
* RR features scaled by a RobustScaler fitted on DS1;
* Conv(16, 11, stride 3)-BN-ReLU-MaxPool(3, 2), Conv(32, 5), Conv(64, 3), flatten, concat RR, Dense 64, Dense 4;
* focal loss (gamma = 2, no alpha) or cross-entropy, L2 1e-3 on conv and first dense layer, Adam 1e-3,
  batch 512, 50 epochs, learning rate x 0.1 at the start of epochs 10, 20, 30, 40, 50, last epoch kept.

`load_keras()` reads their trained `.h5` weights into the same network (used to check the port).
"""
import numpy as np
import pandas as pd
import scipy.signal as sg
import torch
import torch.nn as nn
import torch.nn.functional as F
import wfdb

from .common import trailing_mean

FS = 360
BEFORE, AFTER, TOL = 90, 110, int(0.05 * FS)
INVALID = ["|", "~", "!", "+", "[", "]", '"', "x"]
LABEL = {**{k: 0 for k in "NLRej"}, **{k: 1 for k in "AaSJ"}, "V": 2, "E": 2, "F": 3}
CLASSES = ["N", "S", "V", "F"]
EPOCHS, BATCH, LR, L2 = 50, 512, 1e-3, 1e-3


def build_record(record, raw_dir):
    """One record -> (table with record, sample (annotation), symbol, y, 4 RR features of each RR kind), beats (n, 200)."""
    path = str(raw_dir / str(record))
    s = wfdb.rdrecord(path, channels=[0]).p_signal[:, 0]
    s = s - sg.medfilt(sg.medfilt(s, int(0.2 * FS) - 1), int(0.6 * FS) - 1)
    ann = wfdb.rdann(path, "atr")
    keep = [i for i, x in enumerate(ann.symbol) if x not in INVALID]
    ann_smp, sym = np.asarray(ann.sample)[keep], np.asarray(ann.symbol)[keep]
    r = np.array([max(p - TOL, 0) + np.argmax(s[max(p - TOL, 0):min(p + TOL, len(s))]) for p in ann_smp], int)
    rr = np.diff(r).astype(float)
    causal = trailing_mean(r[1:] / FS, rr)                 # mean of the RR intervals ending in the last 5 min
    rows, X = [], []
    for i in range(1, len(r) - 1):
        if sym[i] not in LABEL or r[i] - BEFORE < 0 or r[i] + AFTER > len(s):
            continue
        pre, post, local = rr[i - 1], rr[i], rr[max(i - 10, 0):i].mean()
        g, c = rr.mean(), causal[i - 1]
        rows.append((str(record), int(ann_smp[i]), sym[i], LABEL[sym[i]],
                     pre - g, post - g, pre / post, local - g, pre - c, post - c, pre / post, local - c))
        X.append(s[r[i] - BEFORE:r[i] + AFTER])
    cols = ["record", "sample", "symbol", "y"] + [f"{k}_{m}" for m in ("global", "causal") for k in ("pre", "post", "ratio", "local")]
    return pd.DataFrame(rows, columns=cols), np.asarray(X, np.float32).reshape(-1, BEFORE + AFTER)


def rr_matrix(D, kind):
    return D[[f"{k}_{kind}" for k in ("pre", "post", "ratio", "local")]].to_numpy(np.float64)


class WangNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.b1 = nn.Conv1d(1, 16, 11, 3), nn.BatchNorm1d(16, eps=1e-3, momentum=0.01)
        self.c2, self.b2 = nn.Conv1d(16, 32, 5), nn.BatchNorm1d(32, eps=1e-3, momentum=0.01)
        self.c3, self.b3 = nn.Conv1d(32, 64, 3), nn.BatchNorm1d(64, eps=1e-3, momentum=0.01)
        self.d1, self.d2 = nn.Linear(324, 64), nn.Linear(64, 4)
        for m in (self.c1, self.c2, self.c3, self.d1):            # Keras he_normal (truncated), zero bias
            fan_in = m.weight[0].numel()
            nn.init.trunc_normal_(m.weight, 0.0, (2.0 / fan_in) ** 0.5 / 0.87962566103423978, -2 * (2.0 / fan_in) ** 0.5 / 0.87962566103423978,
                                  2 * (2.0 / fan_in) ** 0.5 / 0.87962566103423978)
            nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.d2.weight)                    # Keras glorot_uniform
        nn.init.zeros_(self.d2.bias)

    def forward(self, x1, x2):
        x = F.max_pool1d(F.relu(self.b1(self.c1(x1))), 3, 2)
        x = F.max_pool1d(F.relu(self.b2(self.c2(x))), 3, 2)
        x = F.max_pool1d(F.relu(self.b3(self.c3(x))), 3, 2)
        x = x.transpose(1, 2).flatten(1)                           # Keras flattens time-major (channels last)
        return self.d2(F.relu(self.d1(torch.cat([x, x2], 1))))

    def l2(self):
        return sum((p ** 2).sum() for m in (self.c1, self.c2, self.c3, self.d1) for p in (m.weight, m.bias))


def loss_fn(logits, y, loss):
    p = F.softmax(logits, 1).clamp(1e-7, 1 - 1e-7)
    pt = p.gather(1, y[:, None])[:, 0]
    w = (1 - pt) ** 2 if loss == "focal" else 1.0
    return (-w * torch.log(pt)).mean()


def train(X, R, y, idx, seed, loss="focal", epochs=EPOCHS, log=None):
    """X (n, 200) beats, R (n, 4) scaled RR, y, idx training rows. Returns the model after the last epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = WangNet()
    opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-7)
    x1, x2, yt = (torch.as_tensor(X[idx][:, None]), torch.as_tensor(R[idx], dtype=torch.float32), torch.as_tensor(y[idx]))
    n = len(idx)
    for ep in range(epochs):
        if (ep + 1) % 10 == 0:                                     # Keras LearningRateScheduler, called before the epoch
            for g in opt.param_groups:
                g["lr"] *= 0.1
        net.train()
        order, tot = torch.as_tensor(rng.permutation(n)), 0.0
        for b in range(n // BATCH + 1):
            j = order[b * BATCH:(b + 1) * BATCH]
            if len(j) == 0:
                continue
            opt.zero_grad()
            out = loss_fn(net(x1[j], x2[j]), yt[j], loss) + L2 * net.l2()
            out.backward()
            opt.step()
            tot += out.item() * len(j)
        if log is not None:
            log.append(tot / n)
    return net.eval()


@torch.no_grad()
def predict_proba(net, X, R, batch=4096):
    net.eval()
    out = [F.softmax(net(torch.as_tensor(X[i:i + batch][:, None]), torch.as_tensor(R[i:i + batch], dtype=torch.float32)), 1)
           for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def load_keras(path):
    """Their trained Keras model (models/model_focalloss.h5 or model_crossentropy.h5) as a WangNet."""
    import h5py
    net = WangNet()
    with h5py.File(path, "r") as f:
        w = f["model_weights"]
        g = lambda n, k: torch.tensor(w[n][n][k + ":0"][()])
        for i, (c, b) in enumerate([(net.c1, net.b1), (net.c2, net.b2), (net.c3, net.b3)], 1):
            c.weight.data, c.bias.data = g(f"conv1d_{i}", "kernel").permute(2, 1, 0).contiguous(), g(f"conv1d_{i}", "bias")
            n = f"batch_normalization_{i}"
            b.weight.data, b.bias.data = g(n, "gamma"), g(n, "beta")
            b.running_mean, b.running_var = g(n, "moving_mean"), g(n, "moving_variance")
        for i, d in enumerate([net.d1, net.d2], 1):
            d.weight.data, d.bias.data = g(f"dense_{i}", "kernel").T.contiguous(), g(f"dense_{i}", "bias")
    return net.eval()
