#!/bin/bash
# Seeds for the final recipe (eps = 0.005).
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_seeds.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/seeds_${STAMP}.log"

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

run n4_eps005_seed1 runs/pre_n4_s20_ppw20_eps0005_seed1/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 1 \
  --sampling grid --precondition --precond-eps 0.005 \
  --first-layer-scale 20 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n4_s20_ppw20_eps0005_seed1

run n4_eps005_seed2 runs/pre_n4_s20_ppw20_eps0005_seed2/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 2 \
  --sampling grid --precondition --precond-eps 0.005 \
  --first-layer-scale 20 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n4_s20_ppw20_eps0005_seed2

run n8_eps005_seed1 runs/pre_n8_s40_ppw20_eps0005_seed1/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 1 \
  --sampling grid --precondition --precond-eps 0.005 \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_ppw20_eps0005_seed1

run n8_eps005_seed2 runs/pre_n8_s40_ppw20_eps0005_seed2/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 2 \
  --sampling grid --precondition --precond-eps 0.005 \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_ppw20_eps0005_seed2

echo ""
echo "=== SEEDS END $(date -Is) ==="
python - <<'PY2' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

for n, tag in ((4, "pre_n4_s20_ppw20_eps0005"), (8, "pre_n8_s40_ppw20_eps0005")):
    vals = []
    for s in ("", "_seed1", "_seed2"):
        p = Path("runs") / f"{tag}{s}" / "metrics.json"
        if p.exists():
            vals.append(json.loads(p.read_text())["final_rel_l2"])
    if vals:
        mean = sum(vals) / len(vals)
        print(f"n={n}: {['%.4e' % v for v in vals]}  mean {mean:.4e}")
PY2

echo "log: $LOG"
