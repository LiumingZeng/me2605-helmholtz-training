#!/bin/bash
# Does capacity explain the n=8 floor near 0.19?
#
# At n=8 the preconditioned recipe stops at 0.193-0.202 regardless of points
# (20 vs 40 per wavelength), steps (5k vs 15k) or first-layer scale (40 vs
# 60). At n=4 doubling the points still helps by 20%, so at n=8 the limit is
# more likely width than resolution. This runs the same recipe with wider
# networks.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_width_n8.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/width_${STAMP}.log"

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

run n8_w256 runs/pre_n8_s40_w256_ppw20/metrics.json \
  python train.py --n 8 --activation sin --width 256 --depth 3 \
  --steps 5000 --seed 0 --sampling grid --precondition \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_w256_ppw20

run n8_w256_d4 runs/pre_n8_s40_w256_d4_ppw20/metrics.json \
  python train.py --n 8 --activation sin --width 256 --depth 4 \
  --steps 5000 --seed 0 --sampling grid --precondition \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_w256_d4_ppw20

echo ""
echo "=== WIDTH END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

runs = [
    ("pre_n8_s40_ppw20", "w150 d3 (reference)"),
    ("pre_n8_s40_w256_ppw20", "w256 d3"),
    ("pre_n8_s40_w256_d4_ppw20", "w256 d4"),
]
print(f"{'run':<28} {'config':<20} {'relL2':>10} {'total_s':>8}")
print("-" * 68)
for d, note in runs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{d:<28} {note:<20} MISSING")
        continue
    m = json.loads(p.read_text())
    print(f"{d:<28} {note:<20} {m['final_rel_l2']:>10.3e} {m['total_time_s']:>8.1f}")
PY

echo "log: $LOG"
