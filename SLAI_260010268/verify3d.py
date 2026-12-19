#!/usr/bin/env python
"""Numerical checks for the 3D Helmholtz script (CPU, seconds).

1. The exact solution u* = sin(k0 x) sin(k0 y) sin(k0 z) has residual ~ 0.
2. On a 3D grid, the preconditioned residual of a pure sine mode
   e = sin(a pi x) sin(b pi y) sin(c pi z) is proportional to e with
   factor |mu| / sqrt(mu^2 + (eps k0^2)^2).
"""

from __future__ import annotations

import math

import torch

from train3d import (
    exact_solution,
    grid_points,
    pde_residual,
    precondition_residual,
)


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")

    # 1. residual of the exact solution
    for n in (2, 4):
        k0 = 2.0 * math.pi * n
        pts = grid_points(20, device).requires_grad_(True)
        u = exact_solution(pts, k0)
        r = pde_residual(u, pts, k0).detach()
        print(f"[1] n={n}: exact-solution residual rms {r.pow(2).mean().sqrt():.3e}")

    # 2. preconditioner on pure sine modes
    n_grid = 40
    n = n_grid - 2
    h = 1.0 / (n + 1)
    lam = 4.0 / h**2 * torch.sin(
        math.pi * torch.arange(1, n + 1, dtype=torch.float64) / (2 * (n + 1))
    ) ** 2
    idx = torch.arange(1, n + 1, dtype=torch.float64) * h
    k0 = 2.0 * math.pi * 4.0
    eps = 0.005
    for (a, b, c) in [(8, 8, 8), (4, 4, 4), (3, 4, 5)]:
        s = (
            torch.sin(math.pi * a * idx)[:, None, None]
            * torch.sin(math.pi * b * idx)[None, :, None]
            * torch.sin(math.pi * c * idx)[None, None, :]
        )
        mu = lam[a - 1] + lam[b - 1] + lam[c - 1] - k0**2
        r = torch.zeros(n_grid, n_grid, n_grid, dtype=torch.float64)
        r[1:-1, 1:-1, 1:-1] = mu * s
        rp = precondition_residual(
            r.reshape(-1, 1).float(), n_grid, k0, eps
        ).reshape(n, n, n).double()
        expected = mu / math.sqrt(mu.item() ** 2 + (eps * k0**2) ** 2)
        ratio = float((rp * s).sum() / (s * s).sum())
        print(
            f"[2] mode {(a, b, c)}: mu={mu.item():.3e}  measured ratio "
            f"{ratio:.4f}  expected {expected:.4f}"
        )


if __name__ == "__main__":
    main()
