"""Figures for the manuscript from results/e2_summary.csv and results/e2_long_1000.txt."""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
C = {"summed": "#f47230", "Hk": "#257de0", "H2k": "#00b894", "H4k": "#6b6b6b"}
TEXT, GRID = "#333333", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False})


def style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# ---- Figure 1: ratio vs moves per atom (long run, 1000 x 1000) --------------
blocks, cur = [], None
for line in open("results/e2_long_1000.txt"):
    p = line.split()
    if line.startswith("seed"):
        cur = []; blocks.append(cur)
    elif p and p[0][0].isdigit():
        cur.append([float(x) for x in p])
arr = np.array(blocks)            # seeds x points x 5
mean = arr.mean(axis=0)
x = mean[:, 0]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
series = [("summed", 1, "Summed-tail bound $B_t$", "o"),
          ("Hk", 2, r"Hybrid $H_t$, $\ell=k$", "s"),
          ("H2k", 3, r"Hybrid $H_t$, $\ell=2k$", "^")]
for key, col, lab, mk in series:
    ax.plot(x, mean[:, col], color=C[key], lw=2, marker=mk, ms=5, label=lab)
    ax.annotate(lab, (x[-1], mean[-1, col]), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=TEXT)
ax.plot(x, mean[:, 4], color=C["H2k"], lw=1.5, ls="--", marker="v", ms=4,
        label=r"Lower bound, $\ell=2k$")
ax.annotate(r"Lower bound, $\ell=2k$", (x[-1], mean[-1, 4]), xytext=(4, 0),
            textcoords="offset points", va="center", fontsize=8, color=TEXT)
ax.axhline(1.0, color="#9c9c9c", lw=1)
ax.set_yscale("log")
ax.set_xlabel("Moves per atom")
ax.set_ylabel(r"Certificate / true error $\varepsilon_t$")
ax.set_xlim(0, 10.6)
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
style(ax)
fig.tight_layout()
fig.subplots_adjust(right=0.70)
fig.savefig(f"{OUT}/fig_ratio_vs_moves.pdf")
fig.savefig(f"{OUT}/fig_ratio_vs_moves.png", dpi=200)

# ---- Figure 2: final ratio vs block size (3000 moves, 5 seeds) ---------------
rows = [r for r in csv.DictReader(open("results/e2_summary.csv")) if r["problem"] == "lj"]
g = defaultdict(list)
for r in rows:
    g[int(r["m"])].append(r)
sizes = sorted(g)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for key, col, lab, mk in [("summed", "final_B", "Summed-tail bound", "o"),
                          ("Hk", "final_H_l1", r"Hybrid, $\ell=k$", "s"),
                          ("H2k", "final_H_l2", r"Hybrid, $\ell=2k$", "^"),
                          ("H4k", "final_H_l4", r"Hybrid, $\ell=4k$", "D")]:
    v = np.array([[float(r[col]) for r in g[s]] for s in sizes])
    ax.errorbar(sizes, v.mean(1), yerr=v.std(1), color=C[key], lw=2, marker=mk, ms=5,
                capsize=2, label=lab)
ax.axhline(1.0, color="#9c9c9c", lw=1)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes])
ax.minorticks_off()
ax.set_xlabel(r"Block size $m=n$ (3000 single-atom moves)")
ax.set_ylabel(r"Certificate / true error at final step")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_ratio_vs_size.pdf")
fig.savefig(f"{OUT}/fig_ratio_vs_size.png", dpi=200)
print("ok")
