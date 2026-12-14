#!/bin/bash
# Two questions about the n=8 floor near 0.2.
#
# 1. Is it the preconditioner's smoothing? At n=8, eps*k0^2 = 253 with the
#    default eps=0.1, which flattens exactly the modes we want to penalise.
#    Smaller eps should help if this is the cause.
# 2. Is the 160-grid faithful at n=8? The same test that diagnosed n=4
#    (compare rms(preconditioned residual) with rms(error) on 160 and 320
#    grids) is run on the trained reference model.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_eps.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/eps_${STAMP}.log"

run() {
  local slug="$1" marker="$2"
  shift 2
  if [ -f "$marker" ]; then
    echo "########## $slug SKIPPED (found $marker) ##########" | tee -a "$LOG"
    return 0
  fi
  {
    echo ""
    echo "########## $slug START $(date -Is) ##########"
    echo "### $*"
  } | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
  echo "########## $slug exit=${PIPESTATUS[0]} $(date -Is) ##########" | tee -a "$LOG"
}

run n8_eps002 runs/pre_n8_s40_ppw20_eps002/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --precond-eps 0.02 \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_ppw20_eps002

run n8_eps005 runs/pre_n8_s40_ppw20_eps005/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --precond-eps 0.05 \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_ppw20_eps005

run n4_eps002 runs/pre_n4_s20_ppw20_eps002/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --precond-eps 0.02 \
  --first-layer-scale 20 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n4_s20_ppw20_eps002

echo ""
echo "=== EPS END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

runs = [
    ("n=8", "eps 0.10 (reference)", "pre_n8_s40_ppw20"),
    ("n=8", "eps 0.05", "pre_n8_s40_ppw20_eps005"),
    ("n=8", "eps 0.02", "pre_n8_s40_ppw20_eps002"),
    ("n=4", "eps 0.10 (reference)", "pre_n4_s20_ppw20"),
    ("n=4", "eps 0.02", "pre_n4_s20_ppw20_eps002"),
]
print(f"{'n':<5} {'configuration':<24} {'relL2':>10}")
print("-" * 44)
for n, cfg, d in runs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{n:<5} {cfg:<24} MISSING")
        continue
    m = json.loads(p.read_text())
    print(f"{n:<5} {cfg:<24} {m['final_rel_l2']:>10.3e}")
PY

echo ""
echo "=== grid fidelity of the trained n=8 model ===" | tee -a "$LOG"
python - <<'PY' 2>&1 | tee -a "$LOG"
import math
import torch
from train import (HardModel, make_net, precondition_residual, grid_points,
                   exact_solution, select_device)

device, _ = select_device()
k0 = 2 * math.pi * 8
model = HardModel(make_net(150, 3, "sin")).to(device)
model.load_state_dict(torch.load("runs/pre_n8_s40_ppw20/model.pt",
                                 map_location=device))
model.eval()
for N in (160, 320):
    pts = grid_points(N, device).requires_grad_(True)
    u = model(pts)
    e = u - exact_solution(pts, k0)
    f = k0**2 * torch.sin(k0*pts[:, 0:1]) * torch.sin(k0*pts[:, 1:2])
    g = torch.autograd.grad(u, pts, torch.ones_like(u), create_graph=True)[0]
    ex, ey = g[:, 0:1], g[:, 1:2]
    exx = torch.autograd.grad(ex, pts, torch.ones_like(ex), create_graph=True)[0][:, 0:1]
    eyy = torch.autograd.grad(ey, pts, torch.ones_like(ey), create_graph=True)[0][:, 1:2]
    r = -(exx + eyy) - k0**2 * u - f
    rp = precondition_residual(r.detach(), N, k0, 0.1)
    print(f"N={N}: rms(e)={e.detach().pow(2).mean().sqrt():.3e} "
          f"rms(r_p)={rp.pow(2).mean().sqrt():.3e}")
PY

echo "log: $LOG"
