#!/bin/bash
# Can a fast escape plus a denser collocation set solve n>=4?
#
# Local runs show that scaling the first layer's weights by ~20 (SIREN-style
# omega0) shortens the n=4 plateau from 12,000 steps to under 400. But the
# fast escape lands on a wrong high-frequency solution: at 10 and 20 points
# per wavelength the test error stalls around 0.6-0.7 while the training
# residual keeps falling.
#
# This job crosses the first-layer scale with collocation density:
#   n=4, scale 20, 20 and 40 points/wavelength
#   n=8, scale 40, 10 and 20 points/wavelength
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_escape.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/escape_${STAMP}.log"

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

run n4_s20_ppw20 runs/n4_s20_ppw20/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --first-layer-scale 20 --train-per-wavelength 20 --eval-every 500 \
  --sampling hammersley --out runs/n4_s20_ppw20

run n4_s20_ppw40 runs/n4_s20_ppw40/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --first-layer-scale 20 --train-per-wavelength 40 --eval-every 500 \
  --sampling hammersley --out runs/n4_s20_ppw40

run n8_s40_ppw10 runs/n8_s40_ppw10/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --first-layer-scale 40 --eval-every 500 \
  --sampling hammersley --out runs/n8_s40_ppw10

run n8_s40_ppw20 runs/n8_s40_ppw20/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --first-layer-scale 40 --train-per-wavelength 20 --eval-every 500 \
  --sampling hammersley --out runs/n8_s40_ppw20

echo ""
echo "=== ESCAPE END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

runs = [
    ("n4_s20_ppw20", "n=4 scale20 20ppw"),
    ("n4_s20_ppw40", "n=4 scale20 40ppw"),
    ("n8_s40_ppw10", "n=8 scale40 10ppw"),
    ("n8_s40_ppw20", "n=8 scale40 20ppw"),
]
print(f"{'run':<14} {'config':<22} {'relL2':>10} {'total_s':>8}")
print("-" * 58)
for d, note in runs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{d:<14} {note:<22} MISSING")
        continue
    m = json.loads(p.read_text())
    print(f"{d:<14} {note:<22} {m['final_rel_l2']:>10.3e} {m['total_time_s']:>8.1f}")

print("\nreference: n=4 baseline 1.000 (12k-step plateau), "
      "n=4 30k steps 0.169, n=8 baseline 1.000 (>50k steps)")
PY

echo "log: $LOG"
