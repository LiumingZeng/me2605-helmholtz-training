#!/bin/bash
# Push the preconditioned recipe at n=8.
#
# The 20 points/lambda run reached 0.1975 in 5000 steps. Two questions:
#   1. does a 40 points/lambda grid (320x320 = 102,400 points) reach below 0.1?
#   2. is 5000 steps the limit, or does a longer run keep improving?
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_n8_ppw40.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/n8ppw40_${STAMP}.log"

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

run n8_ppw40 runs/pre_n8_s40_ppw40/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --first-layer-scale 40 \
  --train-per-wavelength 40 --eval-every 250 \
  --out runs/pre_n8_s40_ppw40

run n8_ppw20_15k runs/pre_n8_s40_ppw20_15k/metrics.json \
  python train.py --n 8 --activation sin --steps 15000 --seed 0 \
  --sampling grid --precondition --first-layer-scale 40 \
  --train-per-wavelength 20 --eval-every 500 \
  --out runs/pre_n8_s40_ppw20_15k

run n8_ppw40_scale60 runs/pre_n8_s60_ppw40/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --first-layer-scale 60 \
  --train-per-wavelength 40 --eval-every 250 \
  --out runs/pre_n8_s60_ppw40

echo ""
echo "=== N8 END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

runs = [
    ("pre_n8_s40_ppw40", "n=8 scale40 40ppw 5k"),
    ("pre_n8_s40_ppw20_15k", "n=8 scale40 20ppw 15k"),
    ("pre_n8_s60_ppw40", "n=8 scale60 40ppw 5k"),
]
print(f"{'run':<24} {'config':<24} {'relL2':>10} {'total_s':>8}")
print("-" * 70)
for d, note in runs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{d:<24} {note:<24} MISSING")
        continue
    m = json.loads(p.read_text())
    print(f"{d:<24} {note:<24} {m['final_rel_l2']:>10.3e} {m['total_time_s']:>8.1f}")

print("\nreference: n=8 single 20ppw scale40 5k -> 0.1975; "
      "baseline n=8 50k -> 1.000")
PY

echo "log: $LOG"
