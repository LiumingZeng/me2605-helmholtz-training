#!/bin/bash
# Ablation of the preconditioned recipe at n=4 and n=8.
#
# The recipe has three ingredients: a first-layer scale (fast escape), a
# Dirichlet-preconditioned residual (penalises near-null modes), and a grid
# with 20 points per wavelength (resolves them). Only the full combination
# has been run. This job switches each ingredient off in turn, and adds two
# more seeds for the full recipe.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ablation.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/ablation_${STAMP}.log"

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

# n=4, grid sampling, 20 points/lambda, 5000 steps
run abl_n4_base runs/abl_n4_base/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling grid --train-per-wavelength 20 --eval-every 500 \
  --out runs/abl_n4_base

run abl_n4_scale runs/abl_n4_scale/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling grid --train-per-wavelength 20 --first-layer-scale 20 \
  --eval-every 500 --out runs/abl_n4_scale

run abl_n4_prec runs/abl_n4_prec/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling grid --train-per-wavelength 20 --precondition \
  --eval-every 500 --out runs/abl_n4_prec

run abl_n4_both_seed1 runs/abl_n4_both_seed1/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 1 \
  --sampling grid --train-per-wavelength 20 --precondition \
  --first-layer-scale 20 --eval-every 500 --out runs/abl_n4_both_seed1

run abl_n4_both_seed2 runs/abl_n4_both_seed2/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 2 \
  --sampling grid --train-per-wavelength 20 --precondition \
  --first-layer-scale 20 --eval-every 500 --out runs/abl_n4_both_seed2

# n=8, grid sampling, 20 points/lambda, 5000 steps
run abl_n8_prec runs/abl_n8_prec/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --train-per-wavelength 20 --precondition \
  --eval-every 500 --out runs/abl_n8_prec

run abl_n8_scale runs/abl_n8_scale/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --train-per-wavelength 20 --first-layer-scale 40 \
  --eval-every 500 --out runs/abl_n8_scale

echo ""
echo "=== ABLATION END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

runs = [
    ("n=4", "scale off, prec off", "abl_n4_base"),
    ("n=4", "scale 20, prec off", "abl_n4_scale"),
    ("n=4", "scale off, prec on", "abl_n4_prec"),
    ("n=4", "both, seed 0", "pre_n4_s20_ppw20"),
    ("n=4", "both, seed 1", "abl_n4_both_seed1"),
    ("n=4", "both, seed 2", "abl_n4_both_seed2"),
    ("n=8", "scale off, prec on", "abl_n8_prec"),
    ("n=8", "scale 40, prec off", "abl_n8_scale"),
    ("n=8", "both", "pre_n8_s40_ppw20"),
]
print(f"{'n':<5} {'configuration':<24} {'run':<22} {'relL2':>10}")
print("-" * 66)
for n, cfg, d in runs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{n:<5} {cfg:<24} {d:<22} MISSING")
        continue
    m = json.loads(p.read_text())
    print(f"{n:<5} {cfg:<24} {d:<22} {m['final_rel_l2']:>10.3e}")
PY

echo "log: $LOG"
