"""Figure 1 (extra loss against width at 488 steps; best width against epochs) and Figure 2
(best width against unique tokens for each step budget). Reads runs/best_width.json and runs/rules.json."""
import json, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
res = json.load(open(os.path.join(PACK, "runs", "best_width.json")))
# settings where every width has its best learning rate at the low edge of its grid are not tuned: left out
res = [x for x in res if not all(x["lr_edge"])]
rules = json.load(open(os.path.join(PACK, "runs", "rules.json")))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
STEP_COL = {122: "#1b9e77", 244: "#7570b3", 488: "#d95f02", 1464: "#e7298a"}


def fmt_u(u):
    return f"{u/1e6:.1f}M" if u >= 1e6 else f"{u/1e3:.0f}k"


fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [1, 1.25]})
a = ax[0]
s488 = [x for x in res if x["steps"] == 488]
cm = plt.get_cmap("viridis")
for i, x in enumerate(s488):
    col = cm(i / max(1, len(s488) - 1))
    L = np.array(x["best_loss"]); ds = np.array(x["widths"])
    a.plot(ds, L - L.min(), "-o", color=col, ms=3.5, lw=1.4,
           label=f"{fmt_u(x['unique'])} unique ({x['epochs']:.0f} ep.)")
    j = int(np.argmin(L))
    a.plot(ds[j], 0, "*", color=col, ms=11, mec="k", mew=0.5, zorder=5)
    for d, l, e in zip(ds, L - L.min(), x["lr_edge"]):
        if e:
            a.plot(d, l, "x", color="k", ms=5, mew=0.8)
a.set_xscale("log", base=2); a.set_xticks([16, 24, 32, 48, 64, 96, 128, 192]); a.set_xticklabels([16, 24, 32, 48, 64, 96, 128, 192])
a.set_xlabel("width d (each at its own best learning rate)"); a.set_ylabel("loss above the best width")
a.set_ylim(-0.01, 0.62)
a.set_title("(a) 1M tokens seen: the best width (star) moves right\nas the number of unique tokens grows", fontsize=9)
a.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.6, 1.02), ncol=2, columnspacing=0.8, handlelength=1.5)

b = ax[1]
for s, col in STEP_COL.items():
    xs = [x for x in res if x["steps"] == s and x["epochs"] > 1.5]
    for x in xs:
        if not x["edge"]:
            b.plot(x["epochs"], x["d_star"], "o", color=col, ms=7, mec="k", mew=0.5)
        else:
            mk = "^" if x["edge"] == "high" else "v"
            b.plot(x["epochs"], x["d_grid_best"], mk, color=col, ms=7, mfc="none", mew=1.4)
    b.plot([], [], "o", color=col, mec="k", mew=0.5, label=f"{s} steps ({s*2048/1e6:.2f}M tokens seen)")
er = rules["epochs_rule"]
R = np.geomspace(2, 16, 50)
b.plot(R, np.exp(er["a"] + er["b"] * np.log(R)), "k--", lw=1, label=f"fit at 488 steps: d* ∝ R^{er['b']:.1f}")
b.plot([], [], "^", color="grey", mfc="none", mew=1.4, label="best at the widest tested (lower bound)")
b.plot([], [], "v", color="grey", mfc="none", mew=1.4, label="best at the narrowest tested (upper bound)")
b.set_xscale("log", base=2); b.set_yscale("log", base=2)
b.set_xticks([2, 4, 8, 16, 32]); b.set_xticklabels([2, 4, 8, 16, 32])
b.set_yticks([16, 32, 64, 128, 256]); b.set_yticklabels([16, 32, 64, 128, 256])
b.set_xlabel("epochs R = tokens seen / unique tokens"); b.set_ylabel("best width d*")
b.set_title("(b) the best width falls with the epoch count", fontsize=9)
b.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
b.set_ylim(12, 400)
fig.tight_layout()
os.makedirs(os.path.join(PACK, "figs"), exist_ok=True)
fig.savefig(os.path.join(PACK, "figs", "fig1_best_width.png"), dpi=160)

fig, a = plt.subplots(figsize=(5, 3.2))
for s, col in STEP_COL.items():
    xs = sorted([x for x in res if x["steps"] == s and x["epochs"] > 1.5], key=lambda x: x["unique"])
    if not xs:
        continue
    a.plot([x["unique"] for x in xs], [x["d_star"] if not x["edge"] else x["d_grid_best"] for x in xs], "-", color=col, lw=1, alpha=0.6)
    for x in xs:
        if not x["edge"]:
            a.plot(x["unique"], x["d_star"], "o", color=col, ms=6, mec="k", mew=0.5)
        else:
            a.plot(x["unique"], x["d_grid_best"], "^" if x["edge"] == "high" else "v", color=col, ms=6, mfc="none", mew=1.3)
    a.plot([], [], "o", color=col, mec="k", mew=0.5, label=f"{s} steps")
a.set_xscale("log", base=2); a.set_yscale("log", base=2)
a.set_yticks([16, 32, 64, 128, 256]); a.set_yticklabels([16, 32, 64, 128, 256])
a.set_xlabel("unique tokens"); a.set_ylabel("best width d*")
a.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(PACK, "figs", "fig2_width_vs_unique.png"), dpi=160)
print("figs written")
