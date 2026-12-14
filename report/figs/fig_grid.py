#!/usr/bin/env python
"""Heat maps of the lr x width sweep (80 runs, 2 seeds each).

The numbers are the seed means printed by run_sweep_grid.sh; the per-run
metrics live on the cluster under runs/sweep_n*_lr*_w*_seed*/.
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
N4 = np.ones((5, 4))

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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.6))

im = ax1.imshow(N2, cmap="viridis_r", norm=LogNorm(vmin=4e-3, vmax=0.7), aspect="auto")
for i in range(N2.shape[0]):
    for j in range(N2.shape[1]):
        v = N2[i, j]
        txt = f"{v:.1e}" if v < 1e-2 else f"{v:.2f}"
        ax1.text(j, i, txt, ha="center", va="center", fontsize=6,
                 color="white" if v < 3e-2 else "black")
ax1.add_patch(plt.Rectangle((1.5, 1.5), 1, 1, fill=False, ec="red", lw=1.2))
ax1.set_xticks(range(4), [str(w) for w in WIDTHS])
ax1.set_yticks(range(5), [f"{lr:g}" for lr in LRS])
ax1.set_xlabel("width")
ax1.set_ylabel("learning rate")
ax1.set_title("(a) $n=2$: final relative $L^2$")
cb = fig.colorbar(im, ax=ax1, fraction=0.040, pad=0.02)
cb.ax.tick_params(labelsize=6)

ax2.imshow(N4, cmap="Greys", vmin=0, vmax=1.3, aspect="auto")
for i in range(5):
    for j in range(4):
        ax2.text(j, i, "1.000", ha="center", va="center", fontsize=6.5, color="black")
ax2.set_xticks(range(4), [str(w) for w in WIDTHS])
ax2.set_yticks(range(5), [f"{lr:g}" for lr in LRS])
ax2.set_xlabel("width")
ax2.set_ylabel("learning rate")
ax2.set_title("(b) $n=4$: every configuration is $1.000$")

fig.savefig(OUT / "fig_grid.pdf")
print("wrote fig_grid.pdf")
