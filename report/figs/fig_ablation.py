#!/usr/bin/env python
"""Ablation bar chart: first-layer scale x preconditioner at n=4 and n=8."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

NAVY = "#1F3A5F"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
GREY = "#8D99AE"

labels = ["neither", "scale\nonly", "precond.\nonly", "both"]
n4 = [1.000, 0.6073, 1.000, 0.0871]
n4_err = [0.0, 0.0171, 0.0, 0.0062]
n8 = [1.000, 0.530, 1.000, 0.198]
colors = [GREY, ORANGE, NAVY, TEAL]

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
for ax, vals, errs, title in (
    (axes[0], n4, n4_err, r"(a) $n=4$"),
    (axes[1], n8, [0, 0, 0, 0], r"(b) $n=8$"),
):
    x = np.arange(len(vals))
    ax.bar(x, vals, color=colors, width=0.65, yerr=errs, capsize=3,
           error_kw={"lw": 0.8, "ecolor": "black"})
    for xi, v in zip(x, vals):
        ax.text(xi, v * 1.15, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 3.0)
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.axhline(1.0, color=GREY, ls="--", lw=0.7)
    ax.set_title(title)
axes[0].set_ylabel(r"final relative $L^2$")
fig.savefig(OUT / "fig_ablation.pdf")
print("wrote fig_ablation.pdf")
