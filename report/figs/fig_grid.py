#!/usr/bin/env python
"""Heat map of the lr x width sweep at n=2 (40 runs, 2 seeds each).

The numbers are the seed means printed by run_sweep_grid.sh; the per-run
metrics live on the cluster under runs/sweep_n*_lr*_w*_seed*/.  The n=4
grid is all 1.000 and is reported in the text instead of a figure.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

OUT = Path(__file__).resolve().parent

LRS = [1e-4, 3e-4, 1e-3, 3e-3, 5e-3]
WIDTHS = [50, 100, 150, 200]

N2 = np.array(
    [
        [6.77e-1, 5.27e-1, 4.57e-1, 3.93e-1],
        [5.13e-1, 3.41e-1, 1.68e-1, 6.10e-2],
        [2.14e-1, 1.85e-2, 4.19e-3, 3.00e-2],
        [2.08e-2, 6.89e-3, 3.32e-2, 9.76e-3],
        [1.94e-2, 1.99e-2, 5.12e-2, 1.41e-2],
    ]
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

fig, ax = plt.subplots(figsize=(4.2, 2.7))

im = ax.imshow(N2, cmap="viridis_r", norm=LogNorm(vmin=4e-3, vmax=0.7), aspect="auto")
for i in range(N2.shape[0]):
    for j in range(N2.shape[1]):
        v = N2[i, j]
        txt = f"{v:.1e}" if v < 1e-2 else f"{v:.2f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                color="white" if v < 3e-2 else "black")
ax.add_patch(plt.Rectangle((1.5, 1.5), 1, 1, fill=False, ec="red", lw=1.2))
ax.set_xticks(range(4), [str(w) for w in WIDTHS])
ax.set_yticks(range(5), [f"{lr:g}" for lr in LRS])
ax.set_xlabel("width")
ax.set_ylabel("learning rate")
ax.set_title("$n=2$: final relative $L^2$")
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.ax.tick_params(labelsize=6)

fig.savefig(OUT / "fig_grid.pdf")
print("wrote fig_grid.pdf")
