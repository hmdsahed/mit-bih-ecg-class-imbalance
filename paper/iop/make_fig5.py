import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
t = pd.read_csv(sys.argv[1]); t = t[(t.metric == "S_F1") & ~t.A.str.contains("XGBoost") & ~t.B.str.contains("XGBoost")]
lab = lambda m: m.replace(" · ", ", ").replace("Ours, ", "Ours: ")
pairs = list(dict.fromkeys(zip(t.A, t.B)))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
for ax, sub, col in zip(axes, ["full DS2", "without 232"], ["#1f6fd1", "#e8692a"]):
    for i, (a, b) in enumerate(pairs):
        r = t[(t.A == a) & (t.B == b) & (t.subset == sub)].iloc[0]; y = len(pairs) - 1 - i
        sig = bool(r["significant (Wilcoxon, Holm, 0.05)"])
        ax.plot([r.ci_low, r.ci_high], [y, y], c=col, lw=1.8)
        ax.scatter([r.delta], [y], s=40, zorder=3, facecolor=col if sig else "white", edgecolor=col, lw=1.4)
    ax.axvline(0, c="0.3", lw=.8); ax.axhline(len(pairs) - 3.5, c="0.6", ls="--", lw=.7)
    ax.set_title(f"Δ S-F1, {sub}"); ax.set_xlabel("Δ S-F1 (A − B)"); ax.grid(axis="x", alpha=.3)
axes[0].set_yticks(range(len(pairs))); axes[0].set_yticklabels([f"{lab(a)} − {lab(b)}" for a, b in pairs][::-1], fontsize=7.5)
axes[1].scatter([], [], facecolor="k", edgecolor="k", label="significant (Wilcoxon, Holm)"); axes[1].scatter([], [], facecolor="white", edgecolor="k", label="not significant")
fig.legend(loc="lower center", ncol=2, fontsize=7.5, frameon=False)
fig.tight_layout(rect=(0,0.05,1,1)); fig.savefig(f"{sys.argv[2]}/Fig5_delta_S_F1_forest.pdf"); fig.savefig(f"{sys.argv[2]}/Fig5_delta_S_F1_forest.png", dpi=300)
