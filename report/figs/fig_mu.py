#!/usr/bin/env python
"""Helmholtz multiplier for the three modes discussed in the text."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent

plt.rcParams.update({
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
})

NAVY = "#1F3A5F"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"

labels = ["(8,8) target", "(2,8) observed", "(4,7) closest"]
vals = [588.0, 16.0, 4.2]
colors = [NAVY, ORANGE, TEAL]

fig, ax = plt.subplots(figsize=(5.6, 1.9))
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=colors, height=0.55)
for yi, v in zip(y, vals):
    ax.text(v * 1.15, yi, f"{v:g}", va="center", fontsize=8)
ax.set_yticks(y, labels)
ax.set_xscale("log")
ax.set_xlim(2, 2000)
ax.set_xlabel(r"$\mu=\lambda_k+\lambda_l-k_0^2$  (log scale)")
ax.set_title("same amplitude, less residual")
ax.text(0.02, -0.42, "141x cheaper near the circle", transform=ax.transAxes,
        fontsize=7, color=TEAL)
fig.savefig(OUT / "fig_mu.pdf")
print("wrote fig_mu.pdf")
