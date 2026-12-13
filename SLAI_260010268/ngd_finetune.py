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
    hammersley_boundary_points,
    hammersley_points,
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
    parser.add_argument(
        "--max-halvings",
        type=int,
        default=20,
        help="Backtracking levels; the trial step starts at --lr and halves "
        "each rejection, so the smallest trial is lr / 2**max_halvings.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Write model_ngd.pt and history.csv every N steps so a killed long "
        "run still leaves a usable partial trajectory. 0 disables.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Do not optimise. Measure how much of the residual the network's "
        "linearised (tangent) space can express, and save diagnosis.json.",
    )
    parser.add_argument(
        "--no-load",
        action="store_true",
        help="Ignore the checkpoint weights and analyse a fresh initialisation "
        "with the checkpoint's architecture. Used with --diagnose.",
    )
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
        "sampling": str(ckpt_args.get("sampling", "grid")),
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


def jacobian_rows(r_graph: torch.Tensor, params: list[torch.Tensor]) -> torch.Tensor:
    """Row-by-row Jacobian d r_i / d theta, shape (m, n_params)."""
    rows: list[torch.Tensor] = []
    for i in range(r_graph.shape[0]):
        grads = torch.autograd.grad(
            r_graph[i],
            params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        rows.append(
            torch.cat(
                [
                    (g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1))
                    for g, p in zip(grads, params)
                ]
            )
        )
    return torch.stack(rows, dim=0)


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

    # Seed and pick the device before building the net so that --no-load gives
    # a deterministic initialisation.
    device, backend = select_device()
    seed_everything(args.seed, device)
    model, meta = build_model(ckpt_args)
    model = model.to(device)
    if args.no_load:
        print(f"[ngd] --no-load: fresh initialisation, seed {args.seed} ({backend})")
    else:
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        print(f"[ngd] checkpoint {ckpt_path} on {device} ({backend})")
    model.train()

    n = meta["n"]
    k0 = meta["k0"]
    n_train = meta["train_per_wavelength"] * n
    n_test = meta["test_per_wavelength"] * n
    # Use the same sampler as the checkpoint, otherwise the NGD objective and
    # the reported relL2 are measured on a different point set than training.
    if meta["sampling"] == "hammersley":
        bc_points = hammersley_boundary_points(4 * n_train, device)
        train_points = torch.cat(
            [bc_points, hammersley_points(n_train**2, device)], dim=0
        )
        test_points = torch.cat(
            [bc_points, hammersley_points(n_test**2, device)], dim=0
        )
    else:
        train_points = grid_points(n_train, device)
        test_points = grid_points(n_test, device)
    train_points = train_points.requires_grad_(True)
    print(f"[ngd] sampling={meta['sampling']} train_points={train_points.shape[0]}")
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

    if args.diagnose:
        # How much of the residual lies in the range of J?  The Gauss-Newton
        # step can only remove that part; the rest is invisible to the
        # network's linearised tangent space (the spectral-bias signature).
        with torch.enable_grad():
            r_graph = residual_vector(model, train_points, meta)
            r = r_graph.detach()
            J = jacobian_rows(r_graph, params)
        with torch.no_grad():
            rel_now = relative_l2(model(test_points), test_exact)
        G = J @ J.T
        G = (0.5 * (G + G.T)).double().cpu()
        evals, evecs = torch.linalg.eigh(G)
        evals = evals.clamp_min(0.0)
        v = evecs.T @ r.double().cpu()
        energy = float((v**2).sum())
        # The failure mode is "the source is unreachable", so project the
        # source itself (the residual at u = 0) onto range(J) as well.
        src = (
            k0**2
            * torch.sin(k0 * train_points[:, 0:1])
            * torch.sin(k0 * train_points[:, 1:2])
        ).reshape(-1).detach()
        if meta["normalize_residual"]:
            src = src / (k0**2)
        vf = evecs.T @ src.double().cpu()
        src_energy = float((vf**2).sum())
        lam_max = float(evals[-1])
        lam_min = float(evals[0])
        reach = {}
        src_reach = {}
        for tol in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4):
            keep = evals > tol * lam_max
            reach[f"{tol:g}"] = (
                float((v[keep] ** 2).sum()) / energy if energy else 0.0
            )
            src_reach[f"{tol:g}"] = (
                float((vf[keep] ** 2).sum()) / src_energy if src_energy else 0.0
            )
        diag = {
            "checkpoint": str(ckpt_path),
            "no_load": bool(args.no_load),
            "n": n,
            "k0": k0,
            "sampling": meta["sampling"],
            "m": m,
            "n_params": n_params,
            "residual_energy": energy,
            "residual_rms": float(r.pow(2).mean().sqrt()),
            "source_energy": src_energy,
            "rel_l2": rel_now,
            "lambda_max": lam_max,
            "lambda_min": lam_min,
            "top_eigenvalues": [float(x) for x in evals.flip(0)[:8]],
            "reachable_fraction": reach,
            "reachable_rms_ratio": {
                k: math.sqrt(max(x, 0.0)) for k, x in reach.items()
            },
            "source_reachable_fraction": src_reach,
            "env": {"device": str(device), "backend": backend},
        }
        with open(out_dir / "diagnosis.json", "w", encoding="utf-8") as f:
            json.dump(diag, f, indent=2)
        print("[diagnose] " + json.dumps(diag, indent=2))
        print(f"[diagnose] written to {out_dir.resolve()}")
        return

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
        J = jacobian_rows(r_graph, params)  # (m, n_params)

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
        for _ in range(args.max_halvings):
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
        if args.save_every and step % args.save_every == 0:
            torch.save(model.state_dict(), out_dir / "model_ngd.pt")
            with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["step", "loss", "rel_l2", "lr_used", "time_s"]
                )
                writer.writeheader()
                writer.writerows(history)
            print(f"[save] step {step} -> {out_dir}", flush=True)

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
