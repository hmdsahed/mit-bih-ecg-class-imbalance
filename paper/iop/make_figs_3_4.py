import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
up, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
M = ["Mondéjar 2019 · original","Mondéjar 2019 · strict","Saenz-Cogollo 2020 · original","Saenz-Cogollo 2020 · strict",
     "Zhang 2021 · original","Zhang 2021 · strict","Ours · CNN + causal RR","Ours · XGBoost"]
# Fig 3: leave one record out
o = pd.read_csv(f"{up}/8d0b5417-25_leave_one_record_out_S_F1.csv"); o["dropped"]=o.dropped.astype(str)
full = {"Mondéjar 2019 · original":.619,"Mondéjar 2019 · strict":.590,"Saenz-Cogollo 2020 · original":.731,"Saenz-Cogollo 2020 · strict":.665,
        "Zhang 2021 · original":.739,"Zhang 2021 · strict":.736,"Ours · CNN + causal RR":.510,"Ours · XGBoost":.204}
fig, ax = plt.subplots(figsize=(6.8, 3.9))
rng = np.random.default_rng(0)
for i, m in enumerate(M):
    y = len(M)-1-i; d = o[o.method==m]
    oth = d[d.dropped!="232"].S_F1.values
    ax.scatter(oth, y+rng.uniform(-.12,.12,len(oth)), s=12, c="#8c8c8c", marker="o", zorder=2, label="any other record removed" if i==0 else None)
    ax.plot([full[m]]*2, [y-.3, y+.3], c="k", lw=2, zorder=3, label="full DS2" if i==0 else None)
    v = d[d.dropped=="232"].S_F1.values[0]
    ax.scatter([v],[y], s=60, c="#d55e00", marker="D", zorder=4, edgecolor="k", lw=.5, label="record 232 removed" if i==0 else None)
    ax.annotate("", xy=(v, y), xytext=(full[m], y), arrowprops=dict(arrowstyle="->", color="#d55e00", lw=1, alpha=.6))
ax.set_yticks(range(len(M))); ax.set_yticklabels([m.replace(" · ", ", ") for m in M[::-1]])
ax.set_xlim(0, 1); ax.set_xlabel("Pooled S-F1 on DS2"); ax.grid(axis="x", alpha=.3)
ax.legend(loc="lower right", fontsize=8, frameon=True)
fig.tight_layout(); fig.savefig(f"{out}/Fig3_leave_one_record_out.pdf"); fig.savefig(f"{out}/Fig3_leave_one_record_out.png", dpi=300)
# Fig 4: per-record S-F1 heatmap
s = pd.read_csv(f"{up}/63f8231d-25_per_record_S_F1.csv")
s = s[s["S beats"] > 0].sort_values("S beats", ascending=False)
A = s[M].values
fig, ax = plt.subplots(figsize=(7.0, 5.0))
im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        ax.text(j, i, f"{A[i,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if A[i,j] > .6 else "black")
ax.set_yticks(range(len(s))); ax.set_yticklabels([f"{r} (n = {n})" for r, n in zip(s.record, s["S beats"])], fontsize=8)
ax.set_xticks(range(len(M))); lab={"Mondéjar 2019":"Mondéjar\n2019","Saenz-Cogollo 2020":"Saenz-\nCogollo\n2020","Zhang 2021":"Zhang\n2021","Ours":"Ours"}
ax.set_xticklabels([lab[m.split(" · ")[0]]+"\n"+m.split(" · ")[1].replace("CNN + causal RR","CNN +\ncausal RR") for m in M], fontsize=7)
ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)
ax.set_ylabel("DS2 record (n = S beats)")
cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02); cb.set_label("S-F1")
fig.tight_layout(); fig.savefig(f"{out}/Fig4_per_record_S_F1.pdf"); fig.savefig(f"{out}/Fig4_per_record_S_F1.png", dpi=300)
