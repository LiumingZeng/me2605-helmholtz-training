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


def make_net(
    width: int, depth: int, activation: str, in_dim: int = 2
) -> nn.Sequential:
    """Match DeepXDE's FNN construction and initialization order.

    DeepXDE creates each Linear layer and immediately applies Glorot uniform
    to its weight and zeros to its bias, so the RNG consumption order is
    layer-by-layer.  Doing the same here makes the initial weights match the
    official FNN for the same torch seed.
    """
    layers: list[nn.Module] = []
    prev = in_dim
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


class HardModel(nn.Module):
    """u = x(1-x)y(1-y) * N(x,y), so u = 0 on the boundary.

    With hard=False the network output is returned directly and the boundary
    condition must be imposed through a soft penalty.
    """

    def __init__(
        self, net: nn.Module, hard: bool = True, output_scale: float = 1.0
    ) -> None:
        super().__init__()
        self.net = net
        self.hard = hard
        self.output_scale = output_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x) * self.output_scale
        if not self.hard:
            return raw
        bc = x[:, 0:1] * (1.0 - x[:, 0:1]) * x[:, 1:2] * (1.0 - x[:, 1:2])
        return bc * raw


class FourierHardModel(nn.Module):
    """Fourier-feature input + hard boundary constraint.

    gamma(x) = [sin(2 pi s x), cos(2 pi s x), sin(2 pi s y), cos(2 pi s y)],
    with s chosen to match the target wavenumber k0/(2 pi) = n.
    """

    def __init__(
        self,
        net: nn.Module,
        scale: float,
        hard: bool = True,
        output_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.net = net
        self.scale = scale
        self.hard = hard
        self.output_scale = output_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fx = 2.0 * math.pi * self.scale * x[:, 0:1]
        fy = 2.0 * math.pi * self.scale * x[:, 1:2]
        features = torch.cat(
            [torch.sin(fx), torch.cos(fx), torch.sin(fy), torch.cos(fy)], dim=1
        )
        raw = self.net(features) * self.output_scale
        if not self.hard:
            return raw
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
    """Dirichlet preconditioner: weight residual modes by 1/|lambda - k0^2|.

    The residual is defined on the interior of an n_grid x n_grid grid (the
    boundary rows and columns are dropped, because the hard ansatz fixes u=0
    there).  The discrete Dirichlet Laplacian is diagonalised by the sine
    transform, so A^{-1} r is a spectral multiplier in that basis; since
    A^{-1} r = u - u*, the weighted loss approximates the L2 error and
    penalises the near-null modes that the plain residual misses.
    """
    n = n_grid - 2                      # interior points per dimension
    grid = residual.reshape(n_grid, n_grid)[1:-1, 1:-1]
    h = 1.0 / (n + 1)
    lam = 4.0 / h**2 * torch.sin(
        math.pi * (torch.arange(1, n + 1, device=residual.device)) / (2 * (n + 1))
    ) ** 2
    mu = lam[:, None] + lam[None, :] - k0**2
    weight = 1.0 / torch.sqrt(mu**2 + (eps_rel * k0**2) ** 2)
    # DST along both axes, multiply, inverse DST
    coef = _dst1(_dst1(grid, 0, n), 1, n)
    out = _idst1(_idst1(weight * coef, 1, n), 0, n)
    return out.reshape(-1, 1)


def grid_points(n: int, device: torch.device) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, n, device=device)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)


def random_points(
    n_points: int, seed: int, device: torch.device
) -> torch.Tensor:
    """Uniform pseudo-random points in [0, 1]^2."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand(n_points, 2, generator=g).to(device)


def _van_der_corput(idx: np.ndarray, base: int = 2) -> np.ndarray:
    """van der Corput sequence, matching skopt's implementation."""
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


def hammersley_points(
    n_points: int, device: torch.device, skip: int = 1
) -> torch.Tensor:
    """2D Hammersley points exactly as DeepXDE's default sampler.

    DeepXDE uses skopt.sampler.Hammersly() and then drops the first point:
    x_i = van_der_corput(i, base=2), y_i = i / (n + 2), i = 1..n.
    """
    m = n_points + skip
    idx = np.arange(1, n_points + 1)
    x = _van_der_corput(idx, 2)
    y = np.linspace(0.0, 1.0, m + 1)[:-1][1:]
    pts = np.stack([x, y], axis=1)
    return torch.tensor(pts, dtype=torch.float32, device=device)


def uniform_boundary_points(
    n_per_side: int, device: torch.device
) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, n_per_side, device=device)
    zeros = torch.zeros_like(t)
    ones = torch.ones_like(t)
    bottom = torch.stack([t, zeros], dim=1)
    top = torch.stack([t, ones], dim=1)
    left = torch.stack([zeros, t], dim=1)
    right = torch.stack([ones, t], dim=1)
    return torch.cat([bottom, top, left, right], dim=0)


def hammersley_boundary_points(
    n_points: int, device: torch.device
) -> torch.Tensor:
    """DeepXDE Rectangle.random_boundary_points(..., random='Hammersley').

    DeepXDE samples n+2 points on [0,1), removes points too close to the
    corners (1/4, 3/4 of the perimeter), keeps n, and maps the perimeter
    parameter to the four sides of the unit square.
    """
    m = n_points + 2
    idx = np.arange(1, m + 1)
    u = _van_der_corput(idx, 2)
    u = u[~np.isclose(u, 0.25)]
    u = u[~np.isclose(u, 0.75)]
    u = u[:n_points]
    u = u * 4.0
    pts = []
    for value in u:
        if value < 1.0:
            pts.append([value, 0.0])
        elif value < 2.0:
            pts.append([1.0, value - 1.0])
        elif value < 3.0:
            pts.append([3.0 - value, 1.0])
        else:
            pts.append([0.0, 4.0 - value])
    return torch.tensor(pts, dtype=torch.float32, device=device)


def boundary_points(n_per_side: int, device: torch.device) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, n_per_side, device=device)
    zeros = torch.zeros_like(t)
    ones = torch.ones_like(t)
    bottom = torch.stack([t, zeros], dim=1)
    top = torch.stack([t, ones], dim=1)
    left = torch.stack([zeros, t], dim=1)
    right = torch.stack([ones, t], dim=1)
    return torch.cat([bottom, top, left, right], dim=0)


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
    parser.add_argument("--n", type=float, default=2.0,
                        help="Wavelengths across the domain. Half-integers are "
                             "allowed: k0 = 2*pi*n must be a multiple of pi so "
                             "that the exact solution vanishes on x, y = 1.")
    parser.add_argument("--activation", choices=["sin", "tanh"], default="sin")
    parser.add_argument("--width", type=int, default=150)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--out", default=None, help="Output directory.")
    parser.add_argument(
        "--normalize-residual",
        action="store_true",
        help="Divide the PDE residual by k0^2 to keep loss/gradients O(1).",
    )
    parser.add_argument(
        "--fourier-features",
        action="store_true",
        help="Feed sin/cos(2*pi*s*x) and sin/cos(2*pi*s*y) to the network.",
    )
    parser.add_argument(
        "--fourier-scale",
        type=float,
        default=0.0,
        help="Fourier feature frequency in wavelengths; 0 uses n.",
    )
    parser.add_argument(
        "--soft-boundary",
        action="store_true",
        help="Do not use the hard x(1-x)y(1-y) factor; add a soft boundary loss.",
    )
    parser.add_argument(
        "--bc-weight",
        type=float,
        default=100.0,
        help="Weight of the soft boundary loss (used with --soft-boundary).",
    )
    parser.add_argument(
        "--output-scale",
        type=float,
        default=1.0,
        help="Multiply the network output by this constant (useful at high n).",
    )
    parser.add_argument(
        "--precondition",
        action="store_true",
        help="Weight the residual by 1/|k^2-k0^2| in Fourier space. Requires "
        "--sampling grid so that the collocation points form an N x N grid.",
    )
    parser.add_argument(
        "--precond-eps",
        type=float,
        default=0.1,
        help="Relative smoothing of the preconditioner on the circle.",
    )
    parser.add_argument(
        "--first-layer-scale",
        type=float,
        default=1.0,
        help="Multiply the first layer's weights after init, giving the "
        "initial features a higher frequency (SIREN-style omega0).",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Load a model.pt checkpoint before training (curriculum).",
    )
    parser.add_argument(
        "--scheduler",
        choices=["none", "cosine"],
        default="none",
        help="Learning-rate schedule.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=0.0,
        help="Minimum lr for cosine decay; 0 uses lr/10.",
    )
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
    parser.add_argument(
        "--sampling",
        choices=["grid", "random", "hammersley"],
        default="grid",
        help="Collocation/test points: grid, pseudo-random, or DeepXDE Hammersley.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device, backend = select_device()
    seed_everything(args.seed, device)
    env = env_report(device, backend)

    fourier_scale = args.fourier_scale if args.fourier_scale > 0 else float(args.n)
    suffix = "_norm" if args.normalize_residual else ""
    if args.fourier_features:
        suffix += f"_ff{int(fourier_scale)}"
    if args.soft_boundary:
        suffix += "_soft"
    if args.output_scale != 1.0:
        suffix += f"_os{args.output_scale:g}"
    if args.init_from:
        suffix += "_init"
    if args.scheduler == "cosine":
        suffix += "_cos"
    if args.sampling == "random":
        suffix += "_rand"
    elif args.sampling == "hammersley":
        suffix += "_ham"
    out_dir = Path(
        args.out
        or f"runs/n{args.n}_{args.activation}_w{args.width}_d{args.depth}_seed{args.seed}{suffix}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    k0 = 2.0 * math.pi * args.n
    if abs(k0 / math.pi - round(k0 / math.pi)) > 1e-9:
        raise SystemExit(
            "--n must be a multiple of 0.5 so that sin(k0) = 0 on the boundary"
        )
    n_train = int(round(args.train_per_wavelength * args.n))
    n_test = int(round(args.test_per_wavelength * args.n))

    if args.precondition and args.sampling != "grid":
        raise SystemExit("--precondition requires --sampling grid (N x N grid).")
    if args.sampling == "hammersley":
        domain_points = hammersley_points(n_train**2, device)
        bc_points = hammersley_boundary_points(4 * n_train, device)
        train_points = torch.cat([bc_points, domain_points], dim=0).requires_grad_(
            True
        )
        test_points = torch.cat(
            [bc_points, hammersley_points(n_test**2, device)], dim=0
        )
    elif args.sampling == "random":
        train_points = random_points(
            n_train**2, args.seed, device
        ).requires_grad_(True)
        test_points = random_points(n_test**2, args.seed + 1000, device)
    else:
        train_points = grid_points(n_train, device).requires_grad_(True)
        test_points = grid_points(n_test, device)
    test_exact = exact_solution(test_points, k0)
    boundary = (
        boundary_points(max(10 * args.n, 80), device)
        if args.soft_boundary
        else None
    )

    in_dim = 4 if args.fourier_features else 2
    net = make_net(
        args.width, args.depth, args.activation, in_dim=in_dim
    ).to(device)
    if args.first_layer_scale != 1.0:
        with torch.no_grad():
            net[0].weight.mul_(args.first_layer_scale)
        print(f"[init] first-layer weights scaled by {args.first_layer_scale}")
    hard = not args.soft_boundary
    if args.fourier_features:
        model = FourierHardModel(
            net,
            fourier_scale,
            hard=hard,
            output_scale=args.output_scale,
        ).to(device)
    else:
        model = HardModel(
            net, hard=hard, output_scale=args.output_scale
        ).to(device)
    if args.init_from:
        state = torch.load(args.init_from, map_location=device)
        model.load_state_dict(state)
        print(f"[init] loaded {args.init_from}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = None
    if args.scheduler == "cosine":
        min_lr = args.min_lr if args.min_lr > 0 else args.lr * 0.1
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.steps, eta_min=min_lr
        )

    history: list[dict] = []
    time_to_1e2 = None
    time_to_1e3 = None
    start = time.perf_counter()

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        u = model(train_points)
        residual = pde_residual(u, train_points, k0)
        if args.normalize_residual:
            residual = residual / (k0**2)
        if args.precondition:
            residual = precondition_residual(
                residual, n_train, k0, args.precond_eps
            )
        loss = torch.mean(residual**2)
        if boundary is not None:
            u_b = model(boundary)
            loss = loss + args.bc_weight * torch.mean(u_b**2)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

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
    torch.save(model.state_dict(), out_dir / "model.pt")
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
