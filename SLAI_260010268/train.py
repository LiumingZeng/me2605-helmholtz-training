#!/usr/bin/env python
"""Helmholtz PINN baseline for the SLAI job scheduler.

The scheduler assigns devices; this script auto-detects Ascend NPU (torch_npu)
or CUDA and uses the first visible device. It writes metrics/history under
runs/<name>/ so the results are visible on the shared filesystem.

Example startup command on the job submission page:
    cd /mnt/model/NN_Training/260010268/SLAI_260010268
    python train.py --n 2 --activation sin --steps 5000 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

# The cluster's system torch may auto-load a broken torch_npu. Import torch
# cleanly here, then load torch_npu explicitly in select_device().
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Device / environment
# ---------------------------------------------------------------------------


def select_device() -> tuple[torch.device, str]:
    """Prefer Ascend NPU if torch_npu is available, then CUDA, then CPU."""
    try:
        import torch_npu  # noqa: F401

        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu:0"), "npu"
    except Exception as exc:  # torch_npu not installed / not usable
        print(f"[device] torch_npu unavailable: {exc}")

    if torch.cuda.is_available():
        return torch.device("cuda:0"), "cuda"
    return torch.device("cpu"), "cpu"


def sync(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def seed_everything(seed: int, device: torch.device) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "npu":
        torch.npu.manual_seed_all(seed)
    elif device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def env_report(device: torch.device, backend: str) -> dict:
    report = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "backend": backend,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "ASCEND_RT_VISIBLE_DEVICES": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch_npu

        report["torch_npu"] = getattr(torch_npu, "__version__", "unknown")
        if hasattr(torch, "npu"):
            report["npu_available"] = torch.npu.is_available()
            report["npu_device_count"] = torch.npu.device_count()
    except Exception:
        report["torch_npu"] = None
    if torch.cuda.is_available():
        report["cuda_device_count"] = torch.cuda.device_count()
        report["cuda_device_name"] = torch.cuda.get_device_name(0)
    print("[env] " + json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# Model / PDE
# ---------------------------------------------------------------------------


class SinAct(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def make_net(width: int, depth: int, activation: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = 2
    for _ in range(depth):
        layers.append(nn.Linear(prev, width))
        layers.append(SinAct() if activation == "sin" else nn.Tanh())
        prev = width
    layers.append(nn.Linear(prev, 1))
    net = nn.Sequential(*layers)
    for module in net:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)  # Glorot uniform
            nn.init.zeros_(module.bias)
    return net


class HardModel(nn.Module):
    """u = x(1-x)y(1-y) * N(x,y), so u = 0 on the boundary."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        bc = x[:, 0:1] * (1.0 - x[:, 0:1]) * x[:, 1:2] * (1.0 - x[:, 1:2])
        return bc * raw


def grad_scalar(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
    )[0]


def pde_residual(u: torch.Tensor, x: torch.Tensor, k0: float) -> torch.Tensor:
    g = grad_scalar(u, x)
    u_x, u_y = g[:, 0:1], g[:, 1:2]
    u_xx = grad_scalar(u_x, x)[:, 0:1]
    u_yy = grad_scalar(u_y, x)[:, 1:2]
    f = k0**2 * torch.sin(k0 * x[:, 0:1]) * torch.sin(k0 * x[:, 1:2])
    return -(u_xx + u_yy) - k0**2 * u - f


def grid_points(n: int, device: torch.device) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, n, device=device)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)


def exact_solution(x: torch.Tensor, k0: float) -> torch.Tensor:
    return torch.sin(k0 * x[:, 0:1]) * torch.sin(k0 * x[:, 1:2])


def relative_l2(pred: torch.Tensor, true: torch.Tensor) -> float:
    return (
        torch.linalg.vector_norm(pred - true) / torch.linalg.vector_norm(true)
    ).item()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2, help="Number of wavelengths.")
    parser.add_argument("--activation", choices=["sin", "tanh"], default="sin")
    parser.add_argument("--width", type=int, default=150)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--out", default=None, help="Output directory.")
    parser.add_argument(
        "--train-per-wavelength",
        type=int,
        default=10,
        help="DeepXDE precision_train; grid points per dimension per wavelength.",
    )
    parser.add_argument(
        "--test-per-wavelength",
        type=int,
        default=30,
        help="DeepXDE precision_test; test grid points per dimension per wavelength.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device, backend = select_device()
    seed_everything(args.seed, device)
    env = env_report(device, backend)

    out_dir = Path(
        args.out
        or f"runs/n{args.n}_{args.activation}_w{args.width}_d{args.depth}_seed{args.seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    k0 = 2.0 * math.pi * args.n
    n_train = args.train_per_wavelength * args.n
    n_test = args.test_per_wavelength * args.n

    train_points = grid_points(n_train, device).requires_grad_(True)
    test_points = grid_points(n_test, device)
    test_exact = exact_solution(test_points, k0)

    net = make_net(args.width, args.depth, args.activation).to(device)
    model = HardModel(net).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history: list[dict] = []
    time_to_1e2 = None
    time_to_1e3 = None
    start = time.perf_counter()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        u = model(train_points)
        residual = pde_residual(u, train_points, k0)
        loss = torch.mean(residual**2)
        loss.backward()
        optimizer.step()

        if step % args.eval_every == 0 or step == args.steps:
            sync(device)
            with torch.no_grad():
                u_pred = model(test_points)
                rel = relative_l2(u_pred, test_exact)
            elapsed = time.perf_counter() - start
            if time_to_1e2 is None and rel <= 1e-2:
                time_to_1e2 = elapsed
            if time_to_1e3 is None and rel <= 1e-3:
                time_to_1e3 = elapsed
            history.append(
                {"step": step, "loss": loss.item(), "rel_l2": rel, "time_s": elapsed}
            )
            print(
                f"step {step:5d}  loss {loss.item():.3e}  relL2 {rel:.3e}  "
                f"time {elapsed:.1f}s",
                flush=True,
            )

    sync(device)
    total = time.perf_counter() - start
    result = {
        "args": vars(args),
        "env": env,
        "n": args.n,
        "activation": args.activation,
        "width": args.width,
        "depth": args.depth,
        "steps": args.steps,
        "lr": args.lr,
        "seed": args.seed,
        "final_rel_l2": history[-1]["rel_l2"],
        "total_time_s": total,
        "time_to_1e-2_s": time_to_1e2,
        "time_to_1e-3_s": time_to_1e3,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "loss", "rel_l2", "time_s"])
        writer.writeheader()
        writer.writerows(history)

    print("[result] " + json.dumps(result, indent=2))
    print(f"[result] written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
