#!/usr/bin/env python
"""Escape step against frequency at the official sampling, 50,000-step runs.

"Loss decreases at" is the first logged step (every 1,000) with rel. L2 < 0.999.
Values from the sweep-extra job summary table B (2026-12-14).
"""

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
        "legend.fontsize": 6.5,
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
ORANGE = "#E76F51"
GREY = "#8D99AE"


def main() -> None:
    ns = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0])
    esc = np.array([1000, 2000, 2000, 4000, 12000, 25000, 28000])
    res = np.array([False, True, False, False, False, True, False])

    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    ax.semilogy(ns, esc, "-", color=NAVY, lw=1.2, zorder=2)
    ax.semilogy(ns[~res], esc[~res], "o", color=NAVY, ms=4.5, zorder=3)
    ax.semilogy(ns[res], esc[res], "o", mfc="white", mec=ORANGE, mew=1.4,
                ms=5, zorder=3, label="resonant")
    ax.semilogy([8], [50000], "^", mfc="white", mec=NAVY, mew=1.4, ms=6,
                zorder=3)
    ax.annotate("still 1.000\nat 50,000", xy=(8, 50000), xytext=(8.0, 37000),
                fontsize=6.5, color=NAVY, ha="center", va="top")
    ax.axhline(5000, color=GREY, ls="--", lw=0.8)
    ax.text(7.95, 5400, "official budget", fontsize=6.5, color=GREY,
            ha="right", va="bottom")
    ax.set_xlabel("wavelengths across the domain, $n$")
    ax.set_ylabel("steps until the loss\ndecreases")
    ax.set_xlim(1.8, 8.6)
    ax.set_ylim(600, 120000)
    ax.set_xticks([2, 2.5, 3, 3.5, 4, 5, 6, 8],
                  ["2", "2.5", "3", "3.5", "4", "5", "6", "8"])
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "fig_escape.pdf")
    print("wrote fig_escape.pdf")


if __name__ == "__main__":
    main()
