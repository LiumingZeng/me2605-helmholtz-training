#!/usr/bin/env python
"""3D Helmholtz PINN: scale-up of the 2D benchmark from [0,1]^2 to [0,1]^3.

    -Delta u - k0^2 u = f   in [0,1]^3,   u = 0 on the boundary,
    u* = sin(k0 x) sin(k0 y) sin(k0 z),   k0 = 2*pi*n,
    f  = 2 k0^2 sin(k0 x) sin(k0 y) sin(k0 z)   (since -Delta u* = 3 k0^2 u*).

The network, hard boundary factor, Glorot-uniform init, Adam and the optional
Dirichlet sine-transform preconditioner are the same as in train.py.

    python3.9 train3d.py --n 4 --steps 5000 --sampling grid \
        --train-per-wavelength 10 --out runs/su3d_n4_base_ppw10_seed0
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
    except Exception as exc:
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
    """Match train.py / DeepXDE: Glorot uniform on every Linear, zero bias."""
    layers: list[nn.Module] = []
    prev = 3
    for _ in range(depth):
        linear = nn.Linear(prev, width)
        nn.init.xavier_uniform_(linear.weight)  # Glorot uniform
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        layers.append(SinAct() if activation == "sin" else nn.Tanh())
        prev = width
    linear = nn.Linear(prev, 1)
    nn.init.xavier_uniform_(linear.weight)
    nn.init.zeros_(linear.bias)
    layers.append(linear)
    return nn.Sequential(*layers)


class HardModel3D(nn.Module):
    """u = x(1-x)y(1-y)z(1-z) * N(x,y,z), so u = 0 on the boundary."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        bc = (
            x[:, 0:1] * (1.0 - x[:, 0:1])
            * x[:, 1:2] * (1.0 - x[:, 1:2])
            * x[:, 2:3] * (1.0 - x[:, 2:3])
        )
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
    u_x, u_y, u_z = g[:, 0:1], g[:, 1:2], g[:, 2:3]
    u_xx = grad_scalar(u_x, x)[:, 0:1]
    u_yy = grad_scalar(u_y, x)[:, 1:2]
    u_zz = grad_scalar(u_z, x)[:, 2:3]
    f = (
        2.0 * k0**2
        * torch.sin(k0 * x[:, 0:1])
        * torch.sin(k0 * x[:, 1:2])
        * torch.sin(k0 * x[:, 2:3])
    )
    return -(u_xx + u_yy + u_zz) - k0**2 * u - f


def _dst1(x: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    """DST-I along one dimension via the odd extension and an FFT."""
    shape = list(x.shape)
    y = x.new_zeros(shape[:dim] + [2 * (n + 1)] + shape[dim + 1:])
    idx = [slice(None)] * x.dim()
    idx[dim] = slice(1, n + 1)
    y[tuple(idx)] = x
    idx[dim] = slice(n + 2, 2 * n + 2)
    y[tuple(idx)] = -torch.flip(x, [dim])
    out = torch.fft.fft(y, dim=dim)
    idx[dim] = slice(1, n + 1)
    return -out.imag[tuple(idx)] / 2.0


def _idst1(x: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    return _dst1(x, dim, n) * (2.0 / (n + 1))


def precondition_residual(
    residual: torch.Tensor, n_grid: int, k0: float, eps_rel: float
) -> torch.Tensor:
    """3D Dirichlet preconditioner: weight each sine mode by
    1/sqrt(mu^2 + (eps k0^2)^2), mu = lam_k + lam_l + lam_m - k0^2."""
    n = n_grid - 2
    grid = residual.reshape(n_grid, n_grid, n_grid)[1:-1, 1:-1, 1:-1]
    h = 1.0 / (n + 1)
    lam = 4.0 / h**2 * torch.sin(
        math.pi * (torch.arange(1, n + 1, device=residual.device)) / (2 * (n + 1))
    ) ** 2
    mu = lam[:, None, None] + lam[None, :, None] + lam[None, None, :] - k0**2
    weight = 1.0 / torch.sqrt(mu**2 + (eps_rel * k0**2) ** 2)
    coef = _dst1(_dst1(_dst1(grid, 0, n), 1, n), 2, n)
    out = _idst1(_idst1(_idst1(weight * coef, 2, n), 1, n), 0, n)
    return out.reshape(-1, 1)


def grid_points(n: int, device: torch.device) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, n, device=device)
    xx, yy, zz = torch.meshgrid(t, t, t, indexing="ij")
    return torch.stack(
        [xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], dim=1
    )


def _van_der_corput(idx: np.ndarray, base: int = 2) -> np.ndarray:
    idx = np.asarray(idx).astype(np.int64).flatten()
    out = np.zeros(len(idx), dtype=float)
    base_f = float(base)
    active = np.ones(len(idx), dtype=bool)
    while np.any(active):
        out[active] += (idx[active] % base) / base_f
        idx //= base
        base_f *= base
        active = idx > 0
    return out


def hammersley_points(n_points: int, device: torch.device, skip: int = 1) -> torch.Tensor:
    """3D Hammersley: (vdc_2(i), vdc_3(i), i/(N+2)), i = 1..N."""
    m = n_points + skip
    idx = np.arange(1, n_points + 1)
    a = _van_der_corput(idx, 2)
    b = _van_der_corput(idx, 3)
    c = np.linspace(0.0, 1.0, m + 1)[:-1][1:]
    pts = np.stack([a, b, c], axis=1)
    return torch.tensor(pts, dtype=torch.float32, device=device)


def exact_solution(x: torch.Tensor, k0: float) -> torch.Tensor:
    return (
        torch.sin(k0 * x[:, 0:1])
        * torch.sin(k0 * x[:, 1:2])
        * torch.sin(k0 * x[:, 2:3])
    )


def relative_l2_chunked(
    model: nn.Module, pts: torch.Tensor, exact: torch.Tensor, chunk: int = 200000
) -> float:
    num = 0.0
    den = 0.0
    with torch.no_grad():
        for i in range(0, pts.shape[0], chunk):
            p = model(pts[i : i + chunk])
            e = exact[i : i + chunk]
            num += float(((p - e) ** 2).sum().item())
            den += float((e**2).sum().item())
    return math.sqrt(num / den)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=float, default=2.0)
    parser.add_argument("--activation", choices=["sin", "tanh"], default="sin")
    parser.add_argument("--width", type=int, default=150)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--out", default=None)
    parser.add_argument("--train-per-wavelength", type=int, default=10)
    parser.add_argument("--test-per-wavelength", type=int, default=20)
    parser.add_argument("--sampling", choices=["grid", "hammersley"], default="grid")
    parser.add_argument("--precondition", action="store_true")
    parser.add_argument("--precond-eps", type=float, default=0.1)
    parser.add_argument("--first-layer-scale", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device, backend = select_device()
    env = env_report(device, backend)
    seed_everything(args.seed, device)

    k0 = 2.0 * math.pi * args.n
    if abs(k0 / math.pi - round(k0 / math.pi)) > 1e-9:
        raise SystemExit(
            "--n must be a multiple of 0.5 so that sin(k0) = 0 on the boundary"
        )
    n_train = int(round(args.train_per_wavelength * args.n))
    n_test = int(round(args.test_per_wavelength * args.n))
    if args.precondition and args.sampling != "grid":
        raise SystemExit("--precondition requires --sampling grid (N x N x N grid).")

    n_points = n_train**3
    print(f"[3d] n={args.n} grid {n_train}^3 = {n_points} training points")
    if args.sampling == "hammersley":
        train_points = hammersley_points(n_points, device).requires_grad_(True)
    else:
        train_points = grid_points(n_train, device).requires_grad_(True)

    test_points = grid_points(n_test, device)
    test_exact = exact_solution(test_points, k0)

    net = make_net(args.width, args.depth, args.activation).to(device)
    if args.first_layer_scale != 1.0:
        with torch.no_grad():
            net[0].weight.mul_(args.first_layer_scale)
        print(f"[init] first-layer weights scaled by {args.first_layer_scale}")
    model = HardModel3D(net).to(device)

    suffix = "_precond" if args.precondition else ""
    if args.first_layer_scale != 1.0:
        suffix += f"_s{args.first_layer_scale:g}"
    if args.sampling == "hammersley":
        suffix += "_ham"
    out_dir = Path(
        args.out
        or f"runs3d/n{args.n:g}_{args.activation}_w{args.width}_d{args.depth}_seed{args.seed}{suffix}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history: list[dict] = []
    time_to_1e2 = None
    time_to_1e3 = None
    start = time.perf_counter()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        u = model(train_points)
        residual = pde_residual(u, train_points, k0)
        if args.precondition:
            residual = precondition_residual(
                residual, n_train, k0, args.precond_eps
            )
        loss = torch.mean(residual**2)
        loss.backward()
        optimizer.step()

        if step % args.eval_every == 0 or step == args.steps:
            sync(device)
            rel = relative_l2_chunked(model, test_points, test_exact)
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
    torch.save(model.state_dict(), out_dir / "model.pt")
    result = {
        "args": vars(args),
        "env": env,
        "dim": 3,
        "n": args.n,
        "width": args.width,
        "depth": args.depth,
        "steps": args.steps,
        "seed": args.seed,
        "train_points": n_points,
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
