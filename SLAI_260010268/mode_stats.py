#!/usr/bin/env python
"""Fourier analysis of a trained model: which modes carry the solution?

Reads runs/<name>/metrics.json and model.pt, evaluates the model on a fine
grid, and reports the largest Fourier modes with their amplitudes relative
to the target mode sin(k0 x) sin(k0 y).

    python mode_stats.py --run runs/pre_n4_s20_ppw20
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from train import (
    FourierHardModel,
    HardModel,
    exact_solution,
    make_net,
    select_device,
)


def build(ckpt_args: dict) -> torch.nn.Module:
    fourier = bool(ckpt_args.get("fourier_features", False))
    in_dim = 4 if fourier else 2
    net = make_net(
        int(ckpt_args["width"]), int(ckpt_args["depth"]),
        str(ckpt_args["activation"]), in_dim=in_dim,
    )
    hard = not bool(ckpt_args.get("soft_boundary", False))
    scale = float(ckpt_args.get("output_scale", 1.0))
    if fourier:
        return FourierHardModel(net, float(ckpt_args.get("fourier_scale", 0.0)) or 1.0,
                                hard=hard, output_scale=scale)
    return HardModel(net, hard=hard, output_scale=scale)


def top_modes(field: np.ndarray, k: int = 5):
    g = field.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2(field - field.mean()))) / field.size
    freq = np.fft.fftshift(np.fft.fftfreq(g, d=1.0 / g)).astype(int)
    out = []
    for idx in np.argsort(f.ravel())[::-1]:
        i, j = np.unravel_index(idx, f.shape)
        p = (int(freq[i]), int(freq[j]))
        if any(abs(p[0] - q[0]) <= 1 and abs(p[1] - q[1]) <= 1 for q, _ in out):
            continue
        out.append((p, float(f[i, j])))
        if len(out) >= k:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="runs/<name> directory")
    ap.add_argument("--grid", type=int, default=256)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    meta = json.loads((run / "metrics.json").read_text())
    a = meta["args"]
    n = float(a["n"])
    k0 = 2 * math.pi * n

    device, _ = select_device()
    model = build(a).to(device)
    model.load_state_dict(torch.load(run / "model.pt", map_location=device))
    model.eval()

    g = args.grid
    xs = torch.linspace(0, 1, g, device=device)
    X, Y = torch.meshgrid(xs, xs, indexing="ij")
    pts = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    with torch.no_grad():
        u = model(pts).reshape(g, g).cpu().numpy()
        ue = exact_solution(pts, k0).reshape(g, g).cpu().numpy()

    modes = top_modes(u)
    target = [m for m in modes if abs(m[0][0]) == int(n) and abs(m[0][1]) == int(n)]
    t_amp = target[0][1] if target else None
    spurious = [(p, amp, amp / t_amp) for p, amp in modes
                if abs(p[0]) != int(n) or abs(p[1]) != int(n)]
    result = {
        "run": str(run),
        "n": n,
        "rel_l2_recomputed": float(np.linalg.norm(u - ue) / np.linalg.norm(ue)),
        "target_mode": (int(n), int(n)),
        "target_amplitude": t_amp,
        "top_modes": [[list(p), amp] for p, amp in modes],
        "largest_spurious": [
            {"mode": list(p), "amplitude": amp, "relative_to_target": rel}
            for p, amp, rel in spurious[:3]
        ],
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
