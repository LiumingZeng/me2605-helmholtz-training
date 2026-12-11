#!/usr/bin/env python
"""Dual Gauss-Newton natural-gradient fine-tuning for the Helmholtz PINN.

Loads a checkpoint produced by train.py, builds the residual vector
    r(theta) = PDE residual at m collocation points,
and takes damped Gauss-Newton steps in residual space:
    delta = J^T (J J^T + lambda I)^(-1) r,
where J = d r / d theta.  This is the dual form of the natural-gradient /
Gauss-Newton update and avoids forming the n x n parameter-space matrix.

The Jacobian is built row by row with torch.autograd.grad, which is slower
than a vmap implementation but works on both CUDA and Ascend NPU.

Example:
    python ngd_finetune.py \
        --checkpoint runs/n4_sin_lr5e-3_cos_seed0/model.pt \
        --steps 30 --batch 400 --lr 0.5 --damping 1e-4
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

import torch

from train import (
    FourierHardModel,
    HardModel,
    exact_solution,
    grid_points,
    make_net,
    pde_residual,
    relative_l2,
    select_device,
    seed_everything,
    sync,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to model.pt.")
    parser.add_argument("--steps", type=int, default=30, help="NGD steps.")
    parser.add_argument("--batch", type=int, default=400, help="Residual points.")
    parser.add_argument("--lr", type=float, default=0.5, help="NGD step size.")
    parser.add_argument(
        "--damping",
        type=float,
        default=1e-4,
        help="Relative damping lambda / mean(diag(JJ^T)).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def build_model(ckpt_args: dict) -> tuple[torch.nn.Module, dict]:
    n = int(ckpt_args["n"])
    fourier = bool(ckpt_args.get("fourier_features", False))
    fourier_scale = float(ckpt_args.get("fourier_scale", 0.0) or n)
    hard = not bool(ckpt_args.get("soft_boundary", False))
    output_scale = float(ckpt_args.get("output_scale", 1.0))
    in_dim = 4 if fourier else 2
    net = make_net(
        int(ckpt_args["width"]),
        int(ckpt_args["depth"]),
        str(ckpt_args["activation"]),
        in_dim=in_dim,
    )
    if fourier:
        model = FourierHardModel(
            net,
            fourier_scale,
            hard=hard,
            output_scale=output_scale,
        )
    else:
        model = HardModel(
            net, hard=hard, output_scale=output_scale
        )
    meta = {
        "n": n,
        "k0": 2.0 * math.pi * n,
        "normalize_residual": bool(ckpt_args.get("normalize_residual", False)),
        "train_per_wavelength": int(ckpt_args.get("train_per_wavelength", 10)),
        "test_per_wavelength": int(ckpt_args.get("test_per_wavelength", 30)),
    }
    return model, meta


def residual_vector(
    model: torch.nn.Module, x: torch.Tensor, meta: dict
) -> torch.Tensor:
    u = model(x)
    r = pde_residual(u, x, meta["k0"])
    if meta["normalize_residual"]:
        r = r / (meta["k0"] ** 2)
    return r.reshape(-1)


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    metrics_path = ckpt_path.parent / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"metrics.json not found next to {ckpt_path}; cannot rebuild the model."
        )
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)
    ckpt_args = metrics["args"]
    model, meta = build_model(ckpt_args)

    device, backend = select_device()
    seed_everything(args.seed, device)
    model = model.to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.train()
    print(f"[ngd] checkpoint {ckpt_path} on {device} ({backend})")

    n = meta["n"]
    k0 = meta["k0"]
    n_train = meta["train_per_wavelength"] * n
    n_test = meta["test_per_wavelength"] * n
    train_points = grid_points(n_train, device).requires_grad_(True)
    test_points = grid_points(n_test, device)
    test_exact = exact_solution(test_points, k0)

    m = min(args.batch, train_points.shape[0])
    if m < train_points.shape[0]:
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        idx = torch.randperm(train_points.shape[0], generator=generator)[:m]
        # Keep the full graph but use a subset for the residual/Jacobian.
        train_points = train_points[idx].detach().requires_grad_(True)
    print(f"[ngd] using m={m} collocation points")

    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    print(f"[ngd] n_params={n_params}")

    out_dir = Path(args.out or (ckpt_path.parent / f"ngd_lr{args.lr:g}_m{m}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []

    def evaluate() -> tuple[float, float]:
        with torch.no_grad():
            u_pred = model(test_points)
            rel = relative_l2(u_pred, test_exact)
        return rel, 0.0

    def loss_value() -> torch.Tensor:
        r = residual_vector(model, train_points, meta)
        return torch.mean(r**2)

    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.zero_grad(set_to_none=True)
        r_graph = residual_vector(model, train_points, meta)
        r = r_graph.detach()
        r_loss = torch.mean(r**2)

        # Row-by-row Jacobian.  retain_graph is needed for all rows.
        rows: list[torch.Tensor] = []
        for i in range(m):
            grads = torch.autograd.grad(
                r_graph[i],
                params,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            flat = torch.cat(
                [
                    (g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1))
                    for g, p in zip(grads, params)
                ]
            )
            rows.append(flat)
        J = torch.stack(rows, dim=0)  # (m, n_params)

        A = J @ J.T
        diag_mean = torch.diagonal(A).mean().clamp_min(1e-12)
        A = A + (args.damping * diag_mean + 1e-12) * torch.eye(
            m, device=device
        )
        try:
            y = torch.linalg.solve(A, r)
        except Exception:
            y = torch.linalg.solve(A.cpu(), r.cpu()).to(device)
        delta = J.T @ y

        # Backtracking line search on the same residual loss.
        old_params = [p.detach().clone() for p in params]
        old_loss = float(r_loss)
        accepted = False
        trial_lr = args.lr
        for _ in range(6):
            with torch.no_grad():
                offset = 0
                for p in params:
                    num = p.numel()
                    p.add_(delta[offset : offset + num].view_as(p), alpha=-trial_lr)
                    offset += num
            new_loss = float(loss_value().detach())
            if math.isfinite(new_loss) and new_loss < old_loss:
                accepted = True
                break
            with torch.no_grad():
                for p, old in zip(params, old_params):
                    p.copy_(old)
            trial_lr *= 0.5
        if not accepted:
            trial_lr = 0.0
            with torch.no_grad():
                for p, old in zip(params, old_params):
                    p.copy_(old)

        rel, _ = evaluate()
        elapsed = time.perf_counter() - start
        history.append(
            {
                "step": step,
                "loss": float(loss_value().detach()),
                "rel_l2": rel,
                "lr_used": trial_lr,
                "time_s": elapsed,
            }
        )
        print(
            f"step {step:3d}  loss {history[-1]['loss']:.3e}  "
            f"relL2 {rel:.3e}  lr {trial_lr:.2g}  time {elapsed:.1f}s",
            flush=True,
        )

    sync(device)
    rel, _ = evaluate()
    torch.save(model.state_dict(), out_dir / "model_ngd.pt")
    result = {
        "checkpoint": str(ckpt_path),
        "args": vars(args),
        "env": {"device": str(device), "backend": backend},
        "final_rel_l2": rel,
        "final_loss": history[-1]["loss"],
        "total_time_s": time.perf_counter() - start,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["step", "loss", "rel_l2", "lr_used", "time_s"]
        )
        writer.writeheader()
        writer.writerows(history)
    print("[result] " + json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
