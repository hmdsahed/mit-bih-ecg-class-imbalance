"""Zhang et al. 2021, adversarial CNN + RR (J Healthc Eng 2021:9946596).

No public code, and the paper leaves several details open. Our re-implementation keeps
everything the paper states and fills the gaps with the simplest choice (marked *):

* Beat input: signal from (previous R + 50 samples) to (current R + 100 samples),
  resampled to 128 points; MLII*; baseline removed by subtracting the segment mean*.
* RR inputs, each repeated to a 128-point channel:
  - pre-RR / mean pre-RR of the recording (original) or of the trailing 5 min (strict);
  - pre-RR / mean of the previous 10 pre-RR (both).
* CNN (Table 1): conv 3 -> 16, then 3 residual blocks (16, 64, 64 filters, kernel 3,
  stride 2 in blocks 2-3, dilation 3 in the second conv of each block), global average
  pooling (64). The spatiotemporal attention modules are left out* (not fully specified).
* Adversary: a linear layer predicts the training subject from the 64 features; the
  encoder is trained against it with a gradient-reversal layer*, lambda = 0.005 (paper).
* Training: Adam, lr 1e-3, batch 128, lr -> 1e-4 after 10 epochs without a lower
  validation loss, stop after 20; best validation model kept; no class weights*.
  - original: validation = random 20% of DS1 beats (paper);
  - strict: validation = 20% of DS1 records (held-out patients).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample

from .common import AAMI_STANDARD, BEAT_SYMBOLS, keyed, lead, read_record, trailing_mean

FS = 360
L = 128


def build_record(record, raw_dir):
    rec, samples, symbols = read_record(record, raw_dir)
    x = lead(rec)
    anchor = np.isin(symbols, list(BEAT_SYMBOLS))
    s, sym = samples[anchor], symbols[anchor]
    pre = np.r_[np.nan, np.diff(s) / FS]
    pre[0] = pre[1]
    keep = np.isin(sym, list(AAMI_STANDARD)) & (np.arange(len(s)) > 0) & (s + 100 <= len(x))
    idx = np.flatnonzero(keep)
    segs = np.empty((len(idx), L), np.float32)
    for k, i in enumerate(idx):
        seg = x[s[i - 1] + 50: s[i] + 100]
        seg = resample(seg, L)
        segs[k] = seg - seg.mean()
    t = s / FS
    near = np.r_[pre[0], np.array([pre[max(0, i - 10):i].mean() for i in range(1, len(pre))])]
    return keyed(record, s[idx], symbol=sym[idx], t_s=t[idx], pre=pre[idx], near=near[idx],
                 avg_global=np.full(len(idx), pre.mean()),
                 avg_causal=trailing_mean(t, pre)[idx]), segs


def rr_inputs(df, kind):
    avg = df["avg_global"] if kind == "global" else df["avg_causal"]
    return np.column_stack([df["pre"] / avg, df["pre"] / df["near"]]).astype(np.float32)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 3, 1, 3, dilation=3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.AvgPool1d(stride, stride, ceil_mode=True) if stride > 1 else nn.Identity(),
                                   nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout)))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.skip(x))


class ZhangNet(nn.Module):
    def __init__(self, n_subjects, n_classes=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(3, 16, 3, 1, 0, bias=False), nn.BatchNorm1d(16), nn.ReLU(),
                                 Block(16, 16, 1), Block(16, 64, 2), Block(64, 64, 2),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.cls = nn.Linear(64, n_classes)
        self.adv = nn.Linear(64, n_subjects)

    def forward(self, x, lam=0.0):
        h = self.enc(x)
        return self.cls(h), self.adv(GradReverse.apply(h, lam))


def make_input(segs, rr):
    """(n, 3, 128): beat + 2 RR channels (each value repeated)."""
    out = np.empty((len(segs), 3, L), np.float32)
    out[:, 0] = segs
    out[:, 1] = rr[:, :1]
    out[:, 2] = rr[:, 1:2]
    return out


def train(X, y, subj, tr, va, seed, device, lam=0.005, max_epochs=100, batch=128,
          lr_patience=10, stop_patience=20, log=None):
    """Returns (model, history). X: (n,3,128) float32, y: int classes, subj: int subject ids."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)
    n_sub = int(subj[tr].max()) + 1
    model = ZhangNet(n_sub).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, yt, st = torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(subj)
    best, best_state, since_best, lr_dropped, hist = np.inf, None, 0, False, []
    for ep in range(max_epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for b in range(0, len(perm), batch):
            j = perm[b:b + batch]
            if len(j) < 2:
                continue
            logits, dlog = model(Xt[j].to(device), lam)
            loss = F.cross_entropy(logits, yt[j].to(device)) + F.cross_entropy(dlog, st[j].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        vloss = float(F.cross_entropy(torch.from_numpy(predict_logits(model, X, va, device)), yt[va]))
        hist.append(vloss)
        if vloss < best - 1e-5:
            best, since_best = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
            if since_best >= lr_patience and not lr_dropped:
                for pg in opt.param_groups:
                    pg["lr"] = 1e-4
                lr_dropped = True
            if since_best >= stop_patience:
                break
        if log:
            log(ep, vloss)
    model.load_state_dict(best_state)
    return model, np.array(hist)


@torch.no_grad()
def predict_logits(model, X, idx, device, bs=4096):
    model.eval()
    out = [model(torch.from_numpy(X[idx[i:i + bs]]).to(device))[0].float().cpu().numpy()
           for i in range(0, len(idx), bs)]
    return np.concatenate(out)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
