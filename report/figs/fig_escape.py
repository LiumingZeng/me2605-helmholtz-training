#!/usr/bin/env python
"""Escape curves: relative L2 against training step for n=2, 4, 8.

The n=4 and n=8 series are parsed from the job log; the n=2 series comes
from the run artifacts.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
LOG = ROOT.parent / "receipt-from-trainning-pool" / "long2.txt"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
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


def parse(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    series: dict[str, list[tuple[int, float]]] = {}
    current = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"#{5,}\s+(\w+)\s+START", line)
        if m:
            current = m.group(1)
            series.setdefault(current, [])
            continue
        m = re.match(r"step\s+(\d+)\s+loss\s+[\d.e+-]+\s+relL2\s+([\d.e+-]+)", line)
        if m and current:
            series[current].append((int(m.group(1)), float(m.group(2))))
    return {k: (np.array([s for s, _ in v]), np.array([r for _, r in v]))
            for k, v in series.items()}


def main() -> None:
    data = parse(LOG)
    fig, ax = plt.subplots(figsize=(3.6, 2.5))

    n2 = list(csv.DictReader(
        (ROOT / "remote_runs" / "n2_sin_ham_lr1e-3_seed0" / "history.csv").open()))
    ax.semilogy([int(r["step"]) for r in n2], [float(r["rel_l2"]) for r in n2],
                color=TEAL, lw=1.2, label=r"$n=2$")

    for key, color, label in (("n4_30k", NAVY, r"$n=4$"),
                              ("n8_50k", ORANGE, r"$n=8$")):
        if key in data:
            s, r = data[key]
            ax.semilogy(s, r, color=color, lw=1.2, label=label)

    ax.axvline(5000, color=GREY, ls="--", lw=0.8)
    ax.text(5400, 2.2, "official\nbudget", color=GREY, fontsize=6.5)
    ax.set_xlabel("Adam step")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_xlim(0, 50000)
    ax.set_ylim(5e-4, 3)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(OUT / "fig_escape.pdf")
    print("wrote fig_escape.pdf; series:", {k: len(v[0]) for k, v in data.items()})


if __name__ == "__main__":
    main()
