"""Figures 1-2 from runs/new.jsonl.

    python3 analysis/figs.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import D, ROOT, t, on, K

FD = os.path.join(ROOT, "figs"); os.makedirs(FD, exist_ok=True)
STY = [("none", "ignore staleness", "#9ca3af", "x--"), ("clip", "GRPO clip", "#1d4ed8", "o-"), ("cliphi", "clip-higher", "#60a5fa", "s:"),
       ("dec", "decoupled PPO", "#059669", "^-"), ("tis", "truncated IS", "#d97706", "D-"), ("m2", "M2PO mask", "#b91c1c", "v-")]


def panel(ax, s, lr, ks, title):
    for c, name, col, st in STY:
        xs = [k for k in ks if t(s, lr, k, c) in D]
        if not xs: continue
        pos = {k: i for i, k in enumerate((0, 1, 2, 4, 8, 16, 32))}
        ax.plot([0] + [pos[k] for k in xs], [0] + [D[t(s, lr, k, c)]["pass"] - on(s, lr) for k in xs], st, ms=3.2, lw=1.2, color=col, label=name)
    ax.axhline(0, color="#111827", lw=0.6); ax.set_xticks(range(7)); ax.set_xticklabels(["0", "1", "2", "4", "8", "16", "32"], fontsize=7)
    ax.set_title(title, fontsize=9); ax.set_xlabel("staleness (steps)")


fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
panel(ax[0], 1000, 0.0003, K, "(a) lr 3e-4")
panel(ax[1], 1000, 0.0001, (4, 16, 32), "(b) lr 1e-4")
ax[0].set_ylabel("pass minus on-policy"); ax[0].set_ylim(-0.7, 0.08); ax[1].set_ylim(-0.7, 0.08)
for c, name, col, st in STY:
    p = [(d["gap_mean"], d["pass"] - on(d["args"]["sft"], d["args"]["lr"])) for d in D.values()
         if ("cliphi" if d["args"]["clip_high"] == 0.28 else d["args"]["corr"]) == c and d["args"]["stale"] and d["args"]["sft"] >= 500
         and d["args"]["stale_mode"] == "lag"]
    ax[2].scatter(*zip(*p), s=7, color=col, marker=st[0], alpha=0.8, linewidths=0.8)
ax[2].set_xscale("log"); ax[2].axhline(0, color="#111827", lw=0.6); ax[2].axvline(0.1, color="#6b7280", lw=0.8, ls=":")
ax[2].set_title("(c) all runs: gap decides", fontsize=9); ax[2].set_xlabel("learner-sampler gap")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.5, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FD, "fig1_main.png"), dpi=150); plt.close(fig)

# Figure 2: lr 1e-3 (above the best rate) and stage refresh against fixed lag
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
panel(ax[0], 500, 0.001, K, "(a) SFT 500, lr 1e-3"); ax[0].set_ylabel("pass minus on-policy")
panel(ax[1], 2000, 0.0003, (4, 16, 32), "(b) SFT 2000, lr 3e-4")
for c, name, col, st in STY[:2] + STY[4:5]:
    for s, mk in ((500, "o"), (1000, "s")):
        for lr in (0.0003, 0.001):
            ax[2].scatter([D[t(s, lr, k, c)]["pass"] for k in (4, 8, 16, 32)], [D[t(s, lr, k, c, "stage")]["pass"] for k in (4, 8, 16, 32)], s=9, color=col, marker=mk)
ax[2].plot([0, 0.9], [0, 0.9], color="#111827", lw=0.6); ax[2].set_xlabel("pass, always k steps old"); ax[2].set_ylabel("pass, refresh every k+1")
ax[2].set_title("(c) refresh vs fixed lag", fontsize=9)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(FD, "fig2_more.png"), dpi=150); plt.close(fig)
print("figs written")
