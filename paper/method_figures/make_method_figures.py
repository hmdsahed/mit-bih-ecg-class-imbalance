"""Methodology figures for the paper (journal style).

Fig M1  pipeline_protocol : data + DS1/DS2 split with real ECG, global vs causal
                            RR normalisation, and the two evaluation protocols.
Fig M2  model_architecture: CNN + RR model of notebook 23 drawn as 3D blocks, with a
                            zoomed inset on the RR-feature computation.

Real signals come from MIT-BIH records 100 and 232 (MLII, same 0.5-40 Hz band-pass
and robust normalisation as src.data.load_record). Missing records are fetched from
the official PhysioNet open-data mirror.

Usage:  python paper/method_figures/make_method_figures.py [--raw DIR] [--out DIR]
Output: <out>/FigM1_pipeline_protocol.{pdf,png}, <out>/FigM2_model_architecture.{pdf,png}
"""
import argparse
import pathlib
import sys
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import (ConnectionPatch, FancyArrowPatch, FancyBboxPatch,
                                Polygon, Rectangle)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import DS1, DS2, FS  # noqa: E402
from src.data import load_record     # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
})

# colours (colour-blind safe; S = orange, N = blue as in the other paper figures)
C_N, C_S = "#0072B2", "#D55E00"
C_TEAL = "#1B8A8F"
C_CONV, E_CONV = "#E6D5F0", "#8E44AD"        # Conv1d + BN + ReLU
C_DOWN, E_DOWN = "#F8C9C4", "#D9534F"        # strided conv (length / 2)
C_POOL, E_POOL = "#FCE4B0", "#C98A0B"        # global average pooling
C_FC, E_FC = "#D6E9F8", "#4A90C2"            # fully connected
C_CAT, E_CAT = "#E8402F", "#A82315"          # concatenation
C_RR, E_RR = "#CDEDE4", "#1B8A8F"            # RR features
C_GLOBAL, C_CAUSAL = "#7F7F7F", C_TEAL
MIRROR = "https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/"


# ----------------------------------------------------------------------------- data
def ensure(records, raw):
    raw.mkdir(parents=True, exist_ok=True)
    for r in records:
        for ext in ("hea", "dat", "atr"):
            f = raw / f"{r}.{ext}"
            if not f.exists():
                urllib.request.urlretrieve(f"{MIRROR}{r}.{ext}", f)


def beats(record, raw):
    sig, s, sym = load_record(record, raw)
    keep = np.isin(sym, list("NLRejAaJSVEF/fQ"))
    return sig, s[keep], sym[keep]


def rr_series(s):
    """pre-RR (s) of each beat and its time (s)."""
    t = s / FS
    pre = np.r_[np.nan, np.diff(t)]
    return t, pre


def causal_mean(t, pre, win_s=300):
    ser = pd.Series(pre, index=pd.to_timedelta(t, unit="s"))
    return ser.rolling(f"{win_s}s", min_periods=1).mean().to_numpy()


# ----------------------------------------------------------------------------- drawing helpers
def arrow(ax, p0, p1, color="k", lw=1.0, ls="-", rad=0.0, head=7, z=5, **kw):
    a = FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head / 10:.2f},head_width={head / 18:.2f}",
                        mutation_scale=10, color=color, lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0, **kw)
    ax.add_patch(a)
    return a


def rbox(ax, x, y, w, h, text, fc="white", ec="k", lw=0.9, fs=8, weight="normal", r=0.012,
         color="k", ls="-", z=4, ha="center", style="normal"):
    b = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                       lw=lw, ls=ls, zorder=z)
    ax.add_patch(b)
    tx = x + w / 2 if ha == "center" else x + 0.012
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, weight=weight, color=color,
            zorder=z + 1, linespacing=1.25, style=style)
    return b


def block3d(ax, x, yc, w, h, d, fc, ec, lw=0.7, z=3, alpha=1.0):
    """3D slab: front face [x, x+w] x [yc-h/2, yc+h/2], receding by (d, 0.8 d)."""
    dx, dy = d, 0.8 * d
    y0, y1 = yc - h / 2, yc + h / 2
    front = [(x, y0), (x + w, y0), (x + w, y1), (x, y1)]
    top = [(x, y1), (x + w, y1), (x + w + dx, y1 + dy), (x + dx, y1 + dy)]
    side = [(x + w, y0), (x + w + dx, y0 + dy), (x + w + dx, y1 + dy), (x + w, y1)]
    shade = lambda c, k: tuple(min(1, v * k) for v in matplotlib.colors.to_rgb(c))
    for poly, c in ((side, shade(fc, 0.86)), (top, shade(fc, 1.04)), (front, fc)):
        ax.add_patch(Polygon(poly, closed=True, fc=c, ec=ec, lw=lw, zorder=z, alpha=alpha,
                             joinstyle="round"))
    return dict(left=x, right=x + w, top=y1, bottom=y0, back_right=x + w + dx, back_top=y1 + dy,
                yc=yc, xc=x + w / 2)


def legend_cube(ax, x, y, fc, ec, label, s=0.018, fs=8):
    block3d(ax, x, y, s * 1.3, s * 1.1, s * 0.45, fc, ec, lw=0.8, z=6)
    ax.text(x + s * 2.4, y, label, va="center", ha="left", fontsize=fs, zorder=6)


def panel_label(ax, x, y, s, fs=10):
    ax.text(x, y, s, ha="center", va="center", fontsize=fs, transform=ax.transAxes)


def ecg_axes(fig, rect, off=True):
    a = fig.add_axes(rect)
    if off:
        a.axis("off")
    return a


# ============================================================================= Fig M1
def fig_pipeline(raw, out):
    sig232, s232, sym232 = beats(232, raw)
    sig100, s100, sym100 = beats(100, raw)

    fig = plt.figure(figsize=(7.2, 7.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # ---------------------------------------------------------------- (a) data and split
    ax.text(0.115, 0.972, "MIT-BIH Arrhythmia Database", ha="center", fontsize=8.5, color=C_TEAL, weight="bold")
    # database "cylinder"
    cx, cy, cw, ch = 0.115, 0.885, 0.11, 0.06
    from matplotlib.patches import Ellipse
    th = np.linspace(np.pi, 2 * np.pi, 60)
    body = np.c_[np.r_[cx + cw / 2 * np.cos(th), cx + cw / 2, cx - cw / 2],
                 np.r_[cy - ch / 2 + 0.011 * np.sin(th), cy + ch / 2, cy + ch / 2]]
    ax.add_patch(Polygon(body, closed=True, fc="#EEF5F6", ec="k", lw=0.8, zorder=2))
    ax.add_patch(Ellipse((cx, cy + ch / 2), cw, 0.022, fc="#DDEDEF", ec="k", lw=0.8, zorder=4))
    for k in (-0.01, 0.01):
        ax.plot(cx + cw / 2 * np.cos(th), cy + k + 0.011 * np.sin(th), c="k", lw=0.5, zorder=3)
    ax.text(cx, 0.832, "48 half-hour recordings\n47 patients, 360 Hz, MLII lead\nbeat labels by 2 cardiologists",
            ha="center", va="top", fontsize=7, linespacing=1.3)

    # exclusion
    arrow(ax, (0.18, 0.885), (0.265, 0.885))
    ax.text(0.2225, 0.897, "AAMI EC57", ha="center", fontsize=7)
    rbox(ax, 0.265, 0.855, 0.15, 0.06, "44 records\n(4 paced excluded)\nN / S / V / F classes", fs=7)

    # DS1 / DS2 split
    rbox(ax, 0.49, 0.905, 0.17, 0.052, "DS1: 22 records\ntraining + all tuning", fc="#E3F1E6", ec="#3C8D50", fs=7.5)
    rbox(ax, 0.49, 0.815, 0.17, 0.052, "DS2: 22 records\ntest only, used once", fc="#FBE6DA", ec=C_S, fs=7.5)
    arrow(ax, (0.415, 0.885), (0.49, 0.931), rad=-0.15)
    arrow(ax, (0.415, 0.885), (0.49, 0.841), rad=0.15)
    ax.text(0.452, 0.952, "inter-patient\nsplit", ha="center", fontsize=7, color="k", linespacing=1.1)
    ax.text(0.575, 0.885, "no patient in both", ha="center", va="center", fontsize=6.5, style="italic", color="0.35")

    # ECG snippets (real) --------------------------------------------------
    ax.text(0.83, 0.972, "Real MLII snippets (DS2)", ha="center", fontsize=8.5, color=C_TEAL, weight="bold")

    def strip(rect, sig, s, sym, t0, dur, title, s_label="S"):
        a = ecg_axes(fig, rect)
        i0, i1 = int(t0 * FS), int((t0 + dur) * FS)
        tt = np.arange(i0, i1) / FS - t0
        a.plot(tt, sig[i0:i1], c="0.15", lw=0.55)
        m = (s >= i0) & (s < i1)
        lo, hi = np.percentile(sig[i0:i1], [0.5, 99.5])
        for si, sy in zip(s[m], sym[m]):
            isS = sy in "AaJSe j"
            c = C_S if sy in "AaJS" else C_N
            a.plot(si / FS - t0, sig[si] + 0.12 * (hi - lo), marker="v", ms=3.2, c=c, mec="none")
            a.text(si / FS - t0, sig[si] + 0.32 * (hi - lo), s_label if sy in "AaJS" else "N",
                   ha="center", va="bottom", fontsize=6, color=c, weight="bold")
        a.set_xlim(0, dur); a.set_ylim(lo - 0.35 * (hi - lo), hi + 0.6 * (hi - lo))
        a.set_title(title, fontsize=7, pad=4, loc="left")
        return a

    strip([0.70, 0.875, 0.29, 0.07], sig100, s100, sym100, 30.0, 6.0, "Record 100: sinus rhythm (N)")
    a232 = strip([0.70, 0.765, 0.29, 0.07], sig232, s232, sym232, 52.0, 7.0,
                 "Record 232: frequent S beats + long pauses")
    # scale bar
    y0 = a232.get_ylim()[0]
    a232.plot([5.9, 6.9], [y0 + 0.02] * 2, c="k", lw=1, clip_on=False)
    a232.text(5.85, y0 + 0.02, "1 s ", ha="right", va="center", fontsize=6)

    # record-232 dominance callout
    n_s232 = 1382; n_sds2 = 1837
    rbox(ax, 0.70, 0.703, 0.29, 0.045,
         f"Record 232: {n_s232:,} of {n_sds2:,} DS2 S beats ({100 * n_s232 / n_sds2:.0f}%);\n"
         "S beats are its majority rhythm", fs=6.6, fc="#FFF4EC", ec=C_S, lw=0.7)

    # composition bar: share of DS2 S beats
    bx, by, bw, bh = 0.06, 0.725, 0.56, 0.022
    ax.add_patch(Rectangle((bx, by), bw * n_s232 / n_sds2, bh, fc=C_S, ec="none"))
    ax.add_patch(Rectangle((bx + bw * n_s232 / n_sds2, by), bw * (1 - n_s232 / n_sds2), bh, fc="#F4B183", ec="none"))
    ax.add_patch(Rectangle((bx, by), bw, bh, fc="none", ec="k", lw=0.6))
    ax.text(bx + bw * n_s232 / n_sds2 / 2, by + bh / 2, "record 232", ha="center", va="center", fontsize=7, color="white", weight="bold")
    ax.text(bx + bw * (1 + n_s232 / n_sds2) / 2, by + bh / 2, "21 other\nrecords", ha="center", va="center", fontsize=5.8, linespacing=1.0)
    ax.text(bx, by + bh + 0.008, "All S beats in DS2 (n = 1,837)", fontsize=7, va="bottom")

    panel_label(ax, 0.5, 0.685, "(a)")
    ax.plot([0.03, 0.97], [0.668, 0.668], c="0.8", lw=0.6)

    # ---------------------------------------------------------------- (b) global vs causal RR
    t, pre = rr_series(s232)
    cm = causal_mean(t, pre)
    gm = np.nanmean(pre)
    tm = t / 60
    tb = 14.0                                  # the beat being classified (min)
    ib = np.searchsorted(tm, tb)

    axb = fig.add_axes([0.085, 0.395, 0.56, 0.235])
    axb.axvspan(0, tm[-1], color=C_GLOBAL, alpha=0.08, lw=0)
    axb.axvspan(tb - 5, tb, color=C_CAUSAL, alpha=0.18, lw=0)
    axb.axvspan(tb, tm[-1], ymin=0.0, ymax=0.04, color=C_GLOBAL, alpha=0.6, lw=0)
    isS = np.isin(sym232, list("AaJS"))
    axb.scatter(tm[~isS], pre[~isS], s=1.2, c=C_N, lw=0, rasterized=True, label="N beat (RBBB)")
    axb.scatter(tm[isS], pre[isS], s=1.2, c=C_S, lw=0, rasterized=True, label="S beat")
    axb.axhline(gm, c=C_GLOBAL, lw=1.3, ls="--")
    axb.plot(tm, cm, c=C_CAUSAL, lw=1.3)
    axb.axvline(tb, c="k", lw=0.8)
    axb.set_ylim(0.3, 3.9); axb.set_xlim(0, tm[-1])
    axb.set_xlabel("Time in record 232 (min)", fontsize=7.5, labelpad=1)
    axb.set_ylabel("RR interval (s)", fontsize=7.5, labelpad=2)
    for sp in ("top", "right"):
        axb.spines[sp].set_visible(False)
    WB = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
    axb.text(tb + 0.4, 3.75, "beat to classify, $t$", fontsize=7, va="top", bbox=WB)
    axb.text(tb - 3.2, 3.75, "causal window:\nlast 5 min", ha="center", va="top", fontsize=7, color=C_CAUSAL,
             weight="bold", bbox=WB)
    axb.text(23.5, 3.75, "future beats\n(used only by global)", ha="center", va="top", fontsize=7, color="0.35", bbox=WB)
    axb.annotate(f"global mean {gm:.2f} s", xy=(25, gm), xytext=(25.5, 1.45), fontsize=6.8, color="0.25",
                 ha="center", bbox=WB, arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))
    axb.annotate("causal mean", xy=(8, cm[np.searchsorted(tm, 8)]), xytext=(6.0, 1.45), fontsize=6.8,
                 color=C_CAUSAL, ha="center", bbox=WB, arrowprops=dict(arrowstyle="-", lw=0.6, color=C_CAUSAL))
    axb.annotate(f"median {np.nanmedian(pre):.2f} s (an S interval)", xy=(19, np.nanmedian(pre)), xytext=(6.5, 0.42),
                 fontsize=6.8, color=C_S, ha="center", va="center", bbox=WB)
    axb.axhline(np.nanmedian(pre), c=C_S, lw=0.6, ls=":")
    lg = axb.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=6.5, frameon=False, markerscale=4,
                    handletextpad=0.2, ncol=2, columnspacing=0.8)

    # formulas on the right
    fx = 0.68
    ax.text(fx, 0.615, "RR normalisation of beat $t$", fontsize=8, weight="bold", va="top")
    rbox(ax, fx, 0.525, 0.30, 0.07,
         "Global (literature)\n"
         r"$\overline{RR} = $ mean of the whole test recording" "\n"
         "also uses future beats of the patient", fs=6.8, ha="left", ec=C_GLOBAL, fc="#F2F2F2")
    rbox(ax, fx, 0.435, 0.30, 0.07,
         "Causal (deployable, ours)\n"
         r"$\overline{RR}_t = $ mean of beats in $(t-5\,\mathrm{min},\ t]$" "\n"
         "only the past, as a monitor would see it", fs=6.8, ha="left", ec=C_CAUSAL, fc="#E3F3F1")
    ax.text(fx + 0.15, 0.405, r"feature: $\log\left(RR_{\mathrm{pre}}\,/\,\overline{RR}\right)$, $S$ beats are early $\Rightarrow < 0$",
            ha="center", va="center", fontsize=6.8)

    panel_label(ax, 0.5, 0.345, "(b)")
    ax.plot([0.03, 0.97], [0.328, 0.328], c="0.8", lw=0.6)

    # ---------------------------------------------------------------- (c) evaluation protocols
    # methods column
    ax.text(0.135, 0.305, "Methods", ha="center", fontsize=8.5, weight="bold", color=C_TEAL)
    meths = ["de Chazal et al. 2004", "Mondéjar-Guerra et al. 2019", "Saenz-Cogollo & Agelli 2020",
             "Zhang et al. 2021", "Ours: CNN + RR (Fig. M2)"]
    for i, m in enumerate(meths):
        y = 0.255 - i * 0.047
        ours = i == len(meths) - 1
        rbox(ax, 0.03, y, 0.21, 0.036, m, fs=6.9, fc="#FBE6DA" if ours else "white",
             ec=C_S if ours else "0.4", weight="bold" if ours else "normal", lw=0.8)
    ax.text(0.135, 0.278, "re-implemented", ha="center", fontsize=6.5, style="italic", color="0.35")
    # brace / fan-out
    ymid = 0.255 - 2 * 0.047 + 0.018
    ax.plot([0.25, 0.27, 0.27, 0.25], [0.273, 0.273, 0.085, 0.085], c="k", lw=0.8)
    arrow(ax, (0.27, ymid + 0.045), (0.335, 0.232), rad=-0.1)
    arrow(ax, (0.27, ymid - 0.045), (0.335, 0.088), rad=0.1)

    # literature protocol
    rbox(ax, 0.335, 0.185, 0.30, 0.095, "", fc="#F4F4F4", ec=C_GLOBAL, lw=0.9)
    ax.text(0.485, 0.268, "Literature protocol", ha="center", va="center", fontsize=7.8, weight="bold", color="0.25", zorder=8)
    ax.text(0.348, 0.228, "• RR normalised over the whole test recording\n"
                          "• single run, settings as published\n"
                          "• S-F1 on full DS2 (record 232 included)",
            fontsize=6.7, va="center", linespacing=1.45, zorder=8)
    # strict protocol
    rbox(ax, 0.335, 0.035, 0.30, 0.125, "", fc="#E3F3F1", ec=C_CAUSAL, lw=1.1)
    ax.text(0.485, 0.145, "Strict protocol (ours)", ha="center", va="center", fontsize=7.8, weight="bold", color=C_CAUSAL, zorder=8)
    ax.text(0.348, 0.088, "• every choice tuned on DS1 only\n"
                          "   (patient-grouped 4-fold CV)\n"
                          "• causal RR: last 5 min\n"
                          "• DS2 with and without record 232\n"
                          "• 3 seeds, 95% CI by resampling records",
            fontsize=6.7, va="center", linespacing=1.35, zorder=8)

    # metrics
    rbox(ax, 0.715, 0.12, 0.13, 0.085, "DS2 metrics\nS-F1, V-F1\nSe, +P, macro-F1", fs=6.9, fc="white", ec="k")
    arrow(ax, (0.635, 0.232), (0.715, 0.175), rad=-0.12)
    arrow(ax, (0.635, 0.098), (0.715, 0.15), rad=0.12)
    rbox(ax, 0.875, 0.12, 0.10, 0.085, "Gap\n= the\nparadox", fs=7.3, fc="#FFF4EC", ec=C_S, weight="bold", color=C_S)
    arrow(ax, (0.845, 0.1625), (0.875, 0.1625))
    ax.text(0.78, 0.235, "same models,\ntwo protocols", ha="center", fontsize=6.5, style="italic", color="0.35")

    panel_label(ax, 0.5, 0.012, "(c)")

    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(out / f"FigM1_pipeline_protocol.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


# ============================================================================= Fig M2
def fig_architecture(raw, out):
    sig232, s232, sym232 = beats(232, raw)
    fig = plt.figure(figsize=(7.2, 6.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_aspect("auto")

    # legend -----------------------------------------------------------------
    lx, ly = 0.20, 0.965
    legend_cube(ax, lx, ly, C_CONV, E_CONV, "Conv1d + BatchNorm + ReLU")
    legend_cube(ax, lx, ly - 0.038, C_DOWN, E_DOWN, "Strided Conv1d (length ÷ 2)")
    legend_cube(ax, lx + 0.33, ly, C_POOL, E_POOL, "Global average pooling")
    legend_cube(ax, lx + 0.33, ly - 0.038, C_FC, E_FC, "Fully connected + ReLU")
    legend_cube(ax, lx + 0.60, ly, C_CAT, E_CAT, "Concatenation")
    legend_cube(ax, lx + 0.60, ly - 0.038, C_RR, E_RR, "RR features")

    # input sample (real S beat window from record 232) ------------------------
    iS = np.flatnonzero(np.isin(sym232, ["A"]) & (s232 > 60 * FS))[0]
    iN = np.flatnonzero(np.isin(sym232, ["R"]) & (s232 > 60 * FS))[0]
    ax.text(0.115, 0.86, "Sample", ha="center", fontsize=9)
    ax.text(0.115, 0.55, "x axis: samples from the R peak", ha="center", va="top", fontsize=5.8, color="0.3")
    ax.add_patch(Rectangle((0.025, 0.565), 0.18, 0.28, fc="none", ec="k", ls=(0, (4, 3)), lw=1.0))
    ax.plot([0.025, 0.205], [0.705, 0.705], c="k", ls=(0, (4, 3)), lw=1.0)
    for k, (idx, lab, col) in enumerate(((iN, "N beat", C_N), (iS, "S beat", C_S))):
        a = ecg_axes(fig, [0.045, 0.735 - k * 0.14, 0.145, 0.09], off=False)
        c = s232[idx]
        w = sig232[c - 100:c + 150]
        a.plot(np.arange(-100, 150), w, c=col, lw=0.8)
        a.axvline(0, c="0.6", lw=0.5, ls=":")
        a.set_xlim(-100, 150)
        a.set_xticks([-100, 0, 150]); a.set_yticks([])
        a.tick_params(labelsize=5.5, pad=1, length=1.5)
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
        a.text(-95, w.max(), lab, fontsize=6.5, color=col, va="top", weight="bold")
    ax.text(0.03, 0.7, "", fontsize=6)
    ax.text(0.012, 0.705, "MLII, 250 samples (0.69 s)", rotation=90, ha="center", va="center", fontsize=6.2)

    arrow(ax, (0.205, 0.705), (0.25, 0.705), lw=1.2)
    ax.text(0.2275, 0.72, "Input", ha="center", fontsize=8)

    # CNN branch ----------------------------------------------------------------
    yc = 0.70
    S = 0.0011             # height per sample of sequence length
    D = 0.00034            # depth per channel
    layers = [  # (label, length, channels, kind)
        ("Conv k15, s2", 125, 32, "down"),
        ("", 125, 32, "conv"), ("", 125, 32, "conv"),         # ResBlock 1
        ("", 63, 64, "down"), ("", 63, 64, "conv"),           # ResBlock 2 (s2)
        ("", 63, 64, "conv"), ("", 63, 64, "conv"),           # ResBlock 3
        ("", 32, 128, "down"), ("", 32, 128, "conv"),         # ResBlock 4 (s2)
    ]
    x = 0.255
    geo = []
    gaps = [0.05, 0.003, 0.03, 0.003, 0.026, 0.003, 0.03, 0.003, 0.0]
    for (lab, L, C, kind), g in zip(layers, gaps):
        fc, ec = (C_DOWN, E_DOWN) if kind == "down" else (C_CONV, E_CONV)
        wthk = 0.008 + 0.00005 * C
        b = block3d(ax, x, yc, wthk, L * S, C * D, fc, ec)
        geo.append(b)
        x = b["right"] + g + (0.6 * C * D if g > 0.01 else 0.0)
    pairs = [(1, 2), (3, 4), (5, 6), (7, 8)]
    names = ["ResBlock 1\nstride 1\n32 ch, L 125", "ResBlock 2\nstride 2\n64 ch, L 63", "ResBlock 3\nstride 1\n64 ch, L 63",
             "ResBlock 4\nstride 2\n128 ch, L 32"]
    ylab = yc - 125 * S / 2 - 0.012
    for (i, j), nm in zip(pairs, names):
        x0 = geo[i]["xc"]
        x1 = geo[j]["back_right"] - 0.004
        ytop = geo[i]["back_top"] + 0.006
        ax.annotate("", xy=(x1, geo[j]["back_top"] - 0.002), xytext=(x0, ytop),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", lw=0.7, color="0.3",
                                    connectionstyle="arc3,rad=-0.5", shrinkA=0, shrinkB=0), zorder=6)
        ax.text((geo[i]["left"] + geo[j]["back_right"]) / 2, ylab, nm, ha="center", va="top",
                fontsize=5.8, linespacing=1.15)
    ax.text(geo[0]["xc"] + 0.008, ylab, "Stem, k 15\nstride 2\n32 ch, L 125", ha="center", va="top",
            fontsize=5.8, linespacing=1.15)
    ax.text(0.45, 0.875, "1D ResNet (CNN branch); residual block = two Conv1d (k 7) + identity / 1\u00d71 skip",
            ha="center", fontsize=7, color="0.25", style="italic")
    ax.text(0.45, 0.85, "curved arrows = residual (skip) connections, added before the final ReLU",
            ha="center", fontsize=6.3, color="0.4")

    # GAP and feature vector
    gx = geo[-1]["back_right"] + 0.025
    gap = block3d(ax, gx, yc, 0.016, 0.016, 128 * D, C_POOL, E_POOL)
    arrow(ax, (geo[-1]["back_right"] + 0.003, yc), (gx, yc), lw=0.8)
    ax.text(gap["xc"] + 0.012, gap["bottom"] - 0.012, "GAP\n128", ha="center", va="top", fontsize=5.8)

    # RR branch (below) ---------------------------------------------------------
    ry = 0.455
    rr_in = block3d(ax, 0.37, ry, 0.024, 0.06, 0.008, C_RR, E_RR)
    ax.text(rr_in["xc"] + 0.004, rr_in["back_top"] + 0.008, "5 RR\nratios\n(causal)", ha="center", va="bottom", fontsize=6.3)
    f1 = block3d(ax, 0.43, ry, 0.012, 0.05, 0.010, C_FC, E_FC)
    f2 = block3d(ax, 0.47, ry, 0.012, 0.05, 0.010, C_FC, E_FC)
    arrow(ax, (rr_in["back_right"] + 0.002, ry), (0.43, ry), lw=0.8)
    arrow(ax, (f1["back_right"] + 0.002, ry), (0.47, ry), lw=0.8)
    ax.text(0.455, f1["back_top"] + 0.008, "RR branch (MLP)\nFC 32 \u2192 FC 32", ha="center", va="bottom", fontsize=6.3)
    ax.text(0.255, ry + 0.02, "R-peak times\n(all annotated beats)", ha="center", va="center", fontsize=6.3)
    arrow(ax, (0.30, ry + 0.003), (0.37, ry + 0.003), lw=0.9, color=C_TEAL)

    # concatenation and head ----------------------------------------------------
    cx = 0.72
    cat = block3d(ax, cx, 0.62, 0.022, 0.035, 0.012, C_CAT, E_CAT, lw=0.8)
    arrow(ax, (gap["back_right"] + 0.002, yc), (cx + 0.004, cat["top"] + 0.002), rad=-0.25, lw=0.9)
    arrow(ax, (f2["back_right"] + 0.002, ry), (cx + 0.006, cat["bottom"] - 0.002), rad=0.25, lw=0.9)
    ax.text(cat["back_right"] + 0.004, cat["back_top"] + 0.004, "concat 160", ha="left", va="bottom", fontsize=6)
    h1 = block3d(ax, 0.775, 0.62, 0.05, 0.010, 0.008, C_FC, E_FC)
    h2 = block3d(ax, 0.84, 0.62, 0.022, 0.010, 0.008, C_FC, E_FC)
    arrow(ax, (cat["back_right"] + 0.001, 0.62), (0.775, 0.62), lw=0.8)
    arrow(ax, (h1["back_right"] + 0.001, 0.62), (0.84, 0.62), lw=0.8)
    ax.text(0.80, 0.597, "dropout 0.3\nFC 64", ha="center", va="top", fontsize=6)
    ax.text(0.851, 0.597, "FC 4", ha="center", va="top", fontsize=6)

    ax.text(0.94, 0.665, "Prediction", ha="center", fontsize=8)
    arrow(ax, (h2["back_right"] + 0.002, 0.62), (0.895, 0.62), lw=1.0)
    rbox(ax, 0.895, 0.598, 0.09, 0.045, "softmax\nN / S / V / F", fs=6.8)
    rbox(ax, 0.86, 0.47, 0.125, 0.06, "Class-weighted\ncross-entropy", fs=7.2, lw=1.1)
    arrow(ax, (0.94, 0.598), (0.94, 0.53), lw=1.0)
    ax.text(0.935, 0.395, "Label", ha="center", fontsize=8)
    arrow(ax, (0.935, 0.41), (0.935, 0.47), lw=1.0, rad=0.0)
    ax.text(0.92, 0.45, "", fontsize=6)

    # training note
    ax.text(0.64, 0.43, "AdamW, early stopping on\nheld-out DS1 patients' macro-F1\n3 seeds × 4 DS1 folds = 12 models,\nprobabilities averaged",
            ha="center", va="center", fontsize=6.2, color="0.3", style="italic", linespacing=1.3)

    # zoom lines from RR input to inset ------------------------------------------
    iy0, iy1 = 0.02, 0.335
    ax.plot([rr_in["left"], 0.03], [rr_in["bottom"], iy1], c="k", ls=(0, (5, 4)), lw=0.9)
    ax.plot([rr_in["back_right"], 0.97], [rr_in["bottom"], iy1], c="k", ls=(0, (5, 4)), lw=0.9)
    ax.add_patch(FancyBboxPatch((0.03, iy0), 0.94, iy1 - iy0, boxstyle="round,pad=0,rounding_size=0.01",
                                fc="white", ec="k", ls=(0, (5, 4)), lw=1.0, zorder=2))

    # inset left: ECG with RR intervals (record 232, real)
    t0, dur = 52.0, 6.6
    ai = fig.add_axes([0.06, 0.105, 0.36, 0.17])
    i0, i1 = int(t0 * FS), int((t0 + dur) * FS)
    tt = np.arange(i0, i1) / FS - t0
    ai.plot(tt, sig232[i0:i1], c="0.15", lw=0.6)
    m = np.flatnonzero((s232 >= i0) & (s232 < i1))
    hi = np.percentile(sig232[i0:i1], 99.7)
    lo = np.percentile(sig232[i0:i1], 0.3)
    for k in m:
        c = C_S if sym232[k] in "AaJS" else C_N
        ai.plot(s232[k] / FS - t0, sig232[s232[k]], "o", ms=2.6, c=c, mec="none", zorder=5)
    # choose target beat: an S beat in the middle
    cand = [k for k in m if sym232[k] == "A" and 2.0 < s232[k] / FS - t0 < dur - 1.5]
    kt = cand[0]
    tp, tc, tn = (s232[kt - 1] / FS - t0, s232[kt] / FS - t0, s232[kt + 1] / FS - t0)
    yb = hi + 0.25 * (hi - lo)

    def interval(a, b, y, label, col):
        ai.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle="<|-|>,head_length=0.25,head_width=0.12",
                                                                  lw=0.8, color=col, shrinkA=0, shrinkB=0))
        ai.text((a + b) / 2, y + 0.06 * (hi - lo), label, ha="center", va="bottom", fontsize=6.8, color=col)

    interval(tp, tc, yb, r"$RR_{\mathrm{pre}}$", C_S)
    interval(tc, tn, yb, r"$RR_{\mathrm{post}}$", "0.2")
    for xx in (tp, tc, tn):
        ai.plot([xx, xx], [sig232[int((xx + t0) * FS)], yb], c="0.6", lw=0.4, ls=":")
    first = m[0]
    tl0 = s232[max(kt - 9, first)] / FS - t0
    ai.annotate("", xy=(tc, lo - 0.45 * (hi - lo)), xytext=(max(tl0, 0.02), lo - 0.45 * (hi - lo)),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.25,head_width=0.12", lw=0.8, color=C_TEAL,
                                shrinkA=0, shrinkB=0))
    ai.text(0.0, lo - 0.52 * (hi - lo), r"$RR_{\mathrm{local}}$ = mean of the last 10 RR",
            ha="left", va="top", fontsize=6.5, color=C_TEAL)
    ai.text(tc, lo - 0.08 * (hi - lo), "beat $t$ (S)", fontsize=6.5, color=C_S, va="top", ha="center")
    ai.set_xlim(0, dur); ai.set_ylim(lo - 0.85 * (hi - lo), hi + 0.55 * (hi - lo))
    ai.axis("off")
    ai.plot([dur - 1.05, dur - 0.05], [lo - 0.7 * (hi - lo)] * 2, c="k", lw=1)
    ai.text(dur - 0.55, lo - 0.67 * (hi - lo), "1 s", ha="center", va="bottom", fontsize=6)
    ax.text(0.24, 0.31, "Record 232, MLII (real signal)", ha="center", fontsize=7, color="0.3")

    # middle: formulas
    ax.text(0.53, 0.30, "5 log RR ratios", ha="center", fontsize=8, weight="bold")
    eq = (r"$\log(RR_{\mathrm{pre}}/\overline{RR})$" "\n"
          r"$\log(RR_{\mathrm{post}}/\overline{RR})$" "\n"
          r"$\log(RR_{\mathrm{local}}/\overline{RR})$" "\n"
          r"$\log(RR_{\mathrm{pre}}/RR_{\mathrm{local}})$" "\n"
          r"$\log(RR_{\mathrm{post}}/RR_{\mathrm{pre}})$")
    ax.text(0.53, 0.175, eq, ha="center", va="center", fontsize=7.2, linespacing=1.55)
    ax.text(0.53, 0.05, "no absolute RR: the model sees\nhow early a beat is, not the heart rate",
            ha="center", va="center", fontsize=6.2, style="italic", color="0.3")
    arrow(ax, (0.43, 0.19), (0.455, 0.19), lw=1.0)

    # right: global vs causal averages on a timeline
    ax.text(0.81, 0.30, r"Patient average $\overline{RR}$: causal", ha="center", fontsize=8, weight="bold")
    # schematic timeline (the data version is Fig. M1b)
    x0, x1, T = 0.665, 0.95, 30.0
    X = lambda m: x0 + (x1 - x0) * m / T
    tb = 14.0
    yax = 0.085
    ax.plot([x0, x1], [yax, yax], c="k", lw=0.8)
    for m in range(0, 31, 5):
        ax.plot([X(m)] * 2, [yax, yax - 0.006], c="k", lw=0.6)
        ax.text(X(m), yax - 0.01, str(m), ha="center", va="top", fontsize=6)
    ax.text((x0 + x1) / 2, yax - 0.035, "time in recording (min)", ha="center", va="top", fontsize=6.3)
    ax.plot([X(tb)] * 2, [yax, 0.255], c="k", lw=0.8)
    ax.text(X(tb), 0.262, "beat $t$", ha="center", va="bottom", fontsize=6.5)
    ax.add_patch(Rectangle((X(0), 0.19), X(T) - X(0), 0.03, fc="#F2F2F2", ec=C_GLOBAL, lw=0.8, ls=(0, (3, 2)), hatch="////", zorder=5))
    ax.text(X(0) + 0.006, 0.205, "global (literature, NOT used): whole recording", va="center", fontsize=6.3, color="0.35", zorder=6,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    ax.add_patch(Rectangle((X(tb - 5), 0.12), X(tb) - X(tb - 5), 0.03, fc="#BFE3DF", ec=C_CAUSAL, lw=1.4, zorder=5))
    ax.text(X(tb) + 0.006, 0.135, "used by this model:\ncausal, last 5 min only", va="center", fontsize=6.3, color=C_CAUSAL, weight="bold")
    ax.text((x0 + x1) / 2, 0.168, r"$\overline{RR}$ = mean RR inside the window", ha="center", va="center",
            fontsize=6.3, color="0.3", zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    arrow(ax, (0.63, 0.19), (0.605, 0.19), lw=1.0)

    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(out / f"FigM2_model_architecture.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(ROOT / "data" / "raw" / "mitdb"))
    p.add_argument("--out", default=str(ROOT / "paper" / "latex" / "figures"))
    a = p.parse_args()
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ensure([100, 232], raw)
    assert 232 in DS2 and 100 in DS2
    fig_pipeline(raw, out)
    fig_architecture(raw, out)
    print("saved to", out)
