#!/usr/bin/env python
"""Generate every figure in the report from remote_runs/.

Run from the report directory:  python figs/make_figs.py
Each figure is written as PDF next to this script.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "remote_runs"
OUT = Path(__file__).resolve().parent

NAVY = "#1F3A5F"
TEAL = "#2A9D8F"
ORANGE = "#E76F51"
GREY = "#8D99AE"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def history(name: str) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader((RUNS / name / "history.csv").open()))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def metrics(name: str) -> dict:
    return json.loads((RUNS / name / "metrics.json").read_text())


def fig_recipe() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    tgrid = np.arange(0, 61, 0.5)
    for tag, color, label in (
        ("lr1e-3", GREY, "baseline, lr $10^{-3}$"),
        ("cos", TEAL, "recipe, lr $5\\times10^{-3}$ + cosine"),
    ):
        curves = []
        for seed in (0, 1, 2):
            h = history(f"n2_sin_ham_{tag}_seed{seed}")
            curves.append(
                np.interp(
                    tgrid,
                    h["time_s"],
                    h["rel_l2"],
                    left=h["rel_l2"][0],
                    right=h["rel_l2"][-1],
                )
            )
        curves = np.array(curves)
        ax.semilogy(tgrid, curves.mean(0), color=color, lw=1.4, label=label)
        ax.fill_between(
            tgrid, curves.min(0), curves.max(0), color=color, alpha=0.15, lw=0
        )
    ax.axhline(1e-2, color=ORANGE, lw=0.7, ls="--")
    ax.text(1.5, 1.08e-2, r"$10^{-2}$ target", color=ORANGE, fontsize=6.5)
    ax.set_xlabel("wall-clock time (s)")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_xlim(0, 60)
    ax.set_ylim(8e-4, 3e-1)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(OUT / "fig_recipe.pdf")
    plt.close(fig)


def fig_frequency() -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.4))

    ns = [2, 4, 8, 16, 32]
    finals = [
        metrics(name)["final_rel_l2"]
        for name in (
            "n2_sin_ham_lr1e-3_seed0",
            "n4_sin_ham_seed0",
            "n8_sin_ham_seed0",
            "n16_sin_ham_seed0",
            "n32_sin_ham_seed0",
        )
    ]
    ax.semilogy(ns, finals, "o-", color=NAVY, ms=4)
    ax.axhline(1.0, color=ORANGE, lw=0.7, ls="--")
    ax.text(6.5, 1.15, "zero solution", color=ORANGE, fontsize=6.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("wavelengths across the domain, $n$")
    ax.set_ylabel(r"final relative $L^2$ error")
    ax.set_ylim(5e-4, 3)
    ax.set_title("(a) faithful configuration")

    h = history("n16_sin_ham_seed0")
    ax2.plot(h["step"], h["loss"], color=NAVY, lw=1.0)
    ax2.set_xlabel("Adam step")
    ax2.set_ylabel("training loss")
    ax2.set_title(r"(b) $n=16$: loss is constant")
    ax2.text(2200, 2.55e7, r"$=k_0^4/4=$ mean$(f^2)$", fontsize=6.5, color=GREY)
    ax2.set_ylim(2.40e7, 2.60e7)
    fig.savefig(OUT / "fig_frequency.pdf")
    plt.close(fig)


def fig_ngd() -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.4))

    h = history("n2_sin_ham_cos_seed2_ngd100")
    ax.semilogy(h["step"], h["rel_l2"], color=TEAL, lw=1.2)
    ax.set_xlabel("Gauss--Newton step")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.set_xlim(0, 100)
    ax.set_title(r"(a) $n=2$: monotone improvement")

    h4 = history("n4_sin_ham_seed0_ngd300")
    ax2.semilogy(h4["step"], h4["loss"], color=ORANGE, lw=1.2,
                 label="training loss")
    ax2.semilogy(h4["step"], h4["rel_l2"], color=NAVY, lw=1.0, ls="--",
                 label=r"test relative $L^2$")
    ax2.set_xlabel("Gauss--Newton step")
    ax2.set_ylabel("value (log scale)")
    ax2.set_ylim(0.5, 2e5)
    ax2.legend(frameon=False, loc="center right")
    ax2.set_title(r"(b) $n=4$, $m=400$: fitting the sample")
    fig.savefig(OUT / "fig_ngd.pdf")
    plt.close(fig)


def fig_spectrum() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ks, lams = [], []
    for name in ("diag_sin_n2", "diag_init_n4", "diag_init_n8", "diag_init_n16"):
        j = json.loads((RUNS / name / "diagnosis.json").read_text())
        ks.append(j["k0"])
        lams.append(j["lambda_max"])
    ks = np.array(ks)
    lams = np.array(lams)
    ax.loglog(ks, lams, "o", color=NAVY, ms=4, label="measured")
    ax.loglog(ks, lams[0] * (ks / ks[0]) ** 4, "--", color=GREY, lw=0.8,
              label=r"slope 4 ($k_0^4$)")
    ax.set_xlabel(r"$k_0$")
    ax.set_xticks(ks)
    ax.set_xticklabels([r"$4\pi$", r"$8\pi$", r"$16\pi$", r"$32\pi$"])
    ax.minorticks_off()
    ax.set_ylabel(r"$\lambda_{\max}(JJ^{\top})$")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("tangent-kernel stiffening")
    fig.savefig(OUT / "fig_spectrum.pdf")
    plt.close(fig)


def fig_reach() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    keys = {1e-12: "1e-12", 1e-10: "1e-10", 1e-8: "1e-08",
            1e-6: "1e-06", 1e-4: "0.0001"}
    ths = np.array(sorted(keys))
    rows = [
        ("diag_sin_n2", r"$n=2$, $m=400$", NAVY, "-"),
        ("diag_n4_init_mfull", r"$n=4$, $m=1760$", ORANGE, "-"),
        ("diag_n4_ckpt_m400", r"$n=4$ ckpt, $m=400$", NAVY, "--"),
        ("diag_n4_ckpt_mfull", r"$n=4$ ckpt, $m=1760$", ORANGE, "--"),
        ("diag_n4_warm_m400", r"$n=4$ warm, $m=400$", TEAL, "-."),
        ("diag_n4_warm_mfull", r"$n=4$ warm, $m=1760$", TEAL, ":"),
    ]
    for name, label, color, ls in rows:
        f = json.loads((RUNS / name / "diagnosis.json").read_text())[
            "source_reachable_fraction"
        ]
        ax.semilogx(ths, [f[keys[t]] for t in ths], marker="o", ms=3,
                    color=color, ls=ls, lw=1.1, label=label)
    ax.set_xlabel(r"relative eigenvalue threshold $\tau$")
    ax.set_ylabel(r"fraction of $\|f\|^2$ reachable")
    ax.set_ylim(-0.03, 1.12)
    ax.legend(frameon=False, loc="center right", fontsize=6.2)
    ax.set_title("state, not frequency")
    fig.savefig(OUT / "fig_reach.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_recipe()
    fig_frequency()
    fig_ngd()
    fig_spectrum()
    fig_reach()
    print("wrote:", sorted(p.name for p in OUT.glob("*.pdf")))
