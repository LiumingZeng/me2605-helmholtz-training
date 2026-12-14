#!/bin/bash
# Push epsilon lower: does the n=8 error keep falling?
#
# eps 0.10 -> 0.1975, 0.05 -> 0.1263, 0.02 -> 0.1026 at n=8. The trend is
# still steep, so test 0.01 and 0.005, plus one n=4 control.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_eps2.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/eps2_${STAMP}.log"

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

run n8_eps001 runs/pre_n8_s40_ppw20_eps001/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --precond-eps 0.01 \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_ppw20_eps001

run n8_eps0005 runs/pre_n8_s40_ppw20_eps0005/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --precond-eps 0.005 \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_ppw20_eps0005

run n4_eps0005 runs/pre_n4_s20_ppw20_eps0005/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --precond-eps 0.005 \
  --first-layer-scale 20 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n4_s20_ppw20_eps0005

echo ""
echo "=== EPS2 END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

runs = [
    ("n=8", "eps 0.10", "pre_n8_s40_ppw20"),
    ("n=8", "eps 0.05", "pre_n8_s40_ppw20_eps005"),
    ("n=8", "eps 0.02", "pre_n8_s40_ppw20_eps002"),
    ("n=8", "eps 0.01", "pre_n8_s40_ppw20_eps001"),
    ("n=8", "eps 0.005", "pre_n8_s40_ppw20_eps0005"),
    ("n=4", "eps 0.10", "pre_n4_s20_ppw20"),
    ("n=4", "eps 0.02", "pre_n4_s20_ppw20_eps002"),
    ("n=4", "eps 0.005", "pre_n4_s20_ppw20_eps0005"),
]
print(f"{'n':<5} {'configuration':<14} {'relL2':>10}")
print("-" * 34)
for n, cfg, d in runs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{n:<5} {cfg:<14} MISSING")
        continue
    m = json.loads(p.read_text())
    print(f"{n:<5} {cfg:<14} {m['final_rel_l2']:>10.3e}")
PY

echo "log: $LOG"
