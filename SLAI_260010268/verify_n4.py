#!/usr/bin/env python
"""Is the n=4 failure a code bug or a property of the problem?

Four checks, all independent of the training loop's bookkeeping:

1. Metric sanity: scoring the zero function must give 1.0, scoring the exact
   solution must give 0.
2. PDE consistency: the residual of the exact solution must vanish. If it
   does not, the source, the sign or k0 is wrong.
3. Supervised fit: the same network, points and optimiser, but the loss is
   mean((u - u*)^2) instead of the PDE residual. If this reaches ~1e-3 at
   n=4, the architecture can represent the solution and the failure lives in
   the residual objective.
4. The same supervised fit at n=2 as a control.
"""

from __future__ import annotations

import math
import os
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from train import (
    HardModel,
    exact_solution,
    hammersley_boundary_points,
    hammersley_points,
    make_net,
    pde_residual,
    relative_l2,
    seed_everything,
    select_device,
)


def points(n: int, device):
    n_train = 10 * n
    bc = hammersley_boundary_points(4 * n_train, device)
    train = torch.cat([bc, hammersley_points(n_train**2, device)], dim=0)
    test = torch.cat([bc, hammersley_points((30 * n) ** 2, device)], dim=0)
    return train.requires_grad_(True), test


def supervisd_fit(n: int, steps: int, device, seed: int = 0) -> float:
    seed_everything(seed, device)
    k0 = 2.0 * math.pi * n
    train, test = points(n, device)
    u_train = exact_solution(train.detach(), k0)
    u_test = exact_solution(test, k0)
    net = HardModel(make_net(150, 3, "sin")).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((net(train) - u_train) ** 2)
        loss.backward()
        opt.step()
        if step % max(1, steps // 6) == 0 or step == steps:
            with torch.no_grad():
                rel = relative_l2(net(test), u_test)
            print(f"  [n={n}] step {step:5d}  fit loss {loss.item():.3e}  "
                  f"test relL2 {rel:.3e}  t {time.perf_counter()-start:.1f}s",
                  flush=True)
    with torch.no_grad():
        return relative_l2(net(test), u_test)


def main() -> None:
    device, backend = select_device()
    print(f"device {device} ({backend})")

    # 1. metric sanity
    t = torch.linspace(0, 1, 50, device=device)
    zeros = torch.zeros_like(t)
    print("[1] relL2(zeros) =", relative_l2(zeros, torch.ones_like(t)),
          " relL2(exact,exact) =", relative_l2(torch.ones_like(t), torch.ones_like(t)))

    # 2. residual of the exact solution
    for n in (2, 4):
        k0 = 2.0 * math.pi * n
        _, test = points(n, device)
        test = test.detach().requires_grad_(True)
        u = exact_solution(test, k0)
        r = pde_residual(u, test, k0).detach()
        print(f"[2] n={n}: exact-solution residual rms {r.pow(2).mean().sqrt():.3e}")

    # 3-4. supervised fits
    for n in (4, 2):
        rel = supervisd_fit(n, 3000, device)
        print(f"[3] n={n}: supervised fit final relL2 {rel:.3e}")


if __name__ == "__main__":
    main()
