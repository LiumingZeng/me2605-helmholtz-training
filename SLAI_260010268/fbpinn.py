#!/usr/bin/env python
"""Domain-decomposed PINN (FBPINN-style) for the Helmholtz benchmark.

Each subdomain has its own small network and a smooth window.  The global
solution is a partition-of-unity sum of the windowed subdomain networks,

    u(x) = x(1-x)y(1-y) * sum_i w_i(x) NN_i(xi_i(x)),

where xi_i maps the subdomain to [-1, 1] so that every subnetwork sees a fixed
input range.  With S subdomains per dimension the same architecture that fails
at n wavelengths across the whole domain only has to represent n/S wavelengths
inside its window, which is the regime where the baseline trains.

Example:
    python fbpinn.py --n 4 --subdomains 2 --steps 5000 --lr 1e-3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch
import torch.nn as nn

from train import (
    make_net,
    precondition_residual,
    pde_residual,
    relative_l2,
    seed_everything,
    select_device,
    sync,
)


def hammersley(n_points: int, device: torch.device, skip: int = 1) -> torch.Tensor:
    """DeepXDE's default sampler (same construction as train.py)."""
    from train import hammersley_points

    return hammersley_points(n_points, device, skip=skip)


class FBPINN(nn.Module):
    def __init__(
        self,
        subdomains: int,
        width: int,
        depth: int,
        activation: str,
        overlap: float,
        local_coords: bool = True,
    ) -> None:
        super().__init__()
        self.s = subdomains
        self.overlap = overlap
        self.local_coords = local_coords
        self.nets = nn.ModuleList(
            [
                make_net(width, depth, activation)
                for _ in range(subdomains * subdomains)
            ]
        )
        h = 1.0 / subdomains
        centres = (np.arange(subdomains) + 0.5) * h
        self.register_buffer(
            "centres", torch.tensor(centres, dtype=torch.float32)
        )
        self.h = h
        self.r = 0.5 * h * (1.0 + overlap)

    def windows(self, x: torch.Tensor) -> torch.Tensor:
        """Partition-of-unity weights, shape (N, S*S)."""
        if self.s == 1:
            # S=1 must reduce exactly to the single-network baseline, so the
            # window is flat and the global coordinate is used.
            return torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)
        ws = []
        for cy in self.centres:
            for cx in self.centres:
                ux = torch.clamp((x[:, 0] - cx) / self.r, -1.0, 1.0)
                uy = torch.clamp((x[:, 1] - cy) / self.r, -1.0, 1.0)
                ws.append(torch.cos(0.5 * math.pi * ux) ** 2
                          * torch.cos(0.5 * math.pi * uy) ** 2)
        w = torch.stack(ws, dim=1)
        return w / (w.sum(dim=1, keepdim=True) + 1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.windows(x)
        outs = []
        i = 0
        for cy in self.centres:
            for cx in self.centres:
                if self.local_coords and self.s > 1:
                    xi = torch.stack(
                        [
                            (x[:, 0] - (cx - self.r)) / (2 * self.r) * 2 - 1,
                            (x[:, 1] - (cy - self.r)) / (2 * self.r) * 2 - 1,
                        ],
                        dim=1,
                    )
                else:
                    xi = x
                outs.append(self.nets[i](xi).reshape(-1))
                i += 1
        u = (w * torch.stack(outs, dim=1)).sum(dim=1, keepdim=True)
        env = x[:, 0:1] * (1 - x[:, 0:1]) * x[:, 1:2] * (1 - x[:, 1:2])
        return env * u


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--subdomains", type=int, default=2)
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--activation", choices=["sin", "tanh"], default="sin")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--scheduler", choices=["none", "cosine"], default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--train-per-wavelength", type=int, default=10)
    p.add_argument("--test-per-wavelength", type=int, default=30)
    p.add_argument("--sampling", choices=["grid", "hammersley"], default="hammersley")
    p.add_argument("--precondition", action="store_true",
                   help="Dirichlet-preconditioned residual loss (needs a grid).")
    p.add_argument("--precond-eps", type=float, default=0.1)
    p.add_argument("--first-layer-scale", type=float, default=1.0,
                   help="Scale every subnetwork's first layer after init.")
    p.add_argument("--global-coords", action="store_true",
                   help="Give every subnetwork the global x instead of local xi.")
    p.add_argument("--out", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device, backend = select_device()
    seed_everything(args.seed, device)

    n_train = args.train_per_wavelength * args.n
    n_test = args.test_per_wavelength * args.n
    if args.precondition and args.sampling != "grid":
        raise SystemExit("--precondition requires --sampling grid")
    if args.sampling == "hammersley":
        from train import hammersley_boundary_points

        bc = hammersley_boundary_points(4 * n_train, device)
        train_points = torch.cat(
            [bc, hammersley(n_train**2, device)], dim=0
        ).requires_grad_(True)
        from train import hammersley_points

        test_points = torch.cat(
            [bc, hammersley_points(n_test**2, device)], dim=0
        )
        tag = "_ham"
    else:
        from train import grid_points

        train_points = grid_points(n_train, device).requires_grad_(True)
        test_points = grid_points(n_test, device)
        tag = ""

    k0 = 2.0 * math.pi * args.n
    from train import exact_solution

    test_exact = exact_solution(test_points, k0)

    net = FBPINN(
        args.subdomains,
        args.width,
        args.depth,
        args.activation,
        args.overlap,
        local_coords=not args.global_coords,
    ).to(device)
    if args.first_layer_scale != 1.0:
        with torch.no_grad():
            for sub in net.nets:
                sub[0].weight.mul_(args.first_layer_scale)
        print(f"[init] first-layer weights scaled by {args.first_layer_scale}")
    n_params = sum(p.numel() for p in net.parameters())

    out_dir = Path(
        args.out
        or f"runs/fb_n{args.n}_s{args.subdomains}_w{args.width}_d{args.depth}{tag}_seed{args.seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = None
    if args.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.steps, eta_min=args.lr * 0.1
        )

    print(f"[fbpinn] n={args.n} S={args.subdomains} params={n_params} "
          f"device={device} ({backend}) points={train_points.shape[0]}")
    history = []
    t2 = t3 = None
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        u = net(train_points)
        r = pde_residual(u, train_points, k0)
        if args.precondition:
            r = precondition_residual(r, n_train, k0, args.precond_eps)
        loss = torch.mean(r**2)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            sync(device)
            with torch.no_grad():
                rel = relative_l2(net(test_points), test_exact)
            el = time.perf_counter() - start
            if t2 is None and rel <= 1e-2:
                t2 = el
            if t3 is None and rel <= 1e-3:
                t3 = el
            history.append({"step": step, "loss": float(loss), "rel_l2": float(rel),
                            "time_s": el})
            print(f"step {step:5d}  loss {float(loss):.3e}  relL2 {rel:.3e}  "
                  f"time {el:.1f}s", flush=True)

    total = time.perf_counter() - start
    torch.save(net.state_dict(), out_dir / "model.pt")
    result = {
        "args": vars(args),
        "n": args.n,
        "subdomains": args.subdomains,
        "final_rel_l2": history[-1]["rel_l2"],
        "total_time_s": total,
        "time_to_1e-2_s": t2,
        "time_to_1e-3_s": t3,
        "n_params": n_params,
        "env": {"device": str(device), "backend": backend},
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "loss", "rel_l2", "time_s"])
        w.writeheader()
        w.writerows(history)
    print("[result] " + json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
