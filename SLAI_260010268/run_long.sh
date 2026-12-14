#!/bin/bash
# Is n>=4 a wall, or a delay?
#
# A supervised fit of the exact solution at n=4 stays flat for ~12,000 steps
# and then escapes, reaching relL2 5.5e-2 by step 20,000 (local CPU). At n=2
# the escape happens around step 1,200. The official baseline trains for
# 5,000 steps, which is inside the plateau.
#
# This job runs the PDE loss itself far past the official budget:
#   n=4, 30,000 steps at lr 1e-3   (~6 min)
#   n=8, 50,000 steps at lr 1e-3   (~10 min)
# with an evaluation every 1,000 / 2,000 steps so the escape time is visible.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_long.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/long_${STAMP}.log"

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

run n4_30k runs/n4_sin_ham_30k_seed0/metrics.json \
  python train.py --n 4 --activation sin --steps 30000 --seed 0 \
  --eval-every 1000 --sampling hammersley --out runs/n4_sin_ham_30k_seed0

run n8_50k runs/n8_sin_ham_50k_seed0/metrics.json \
  python train.py --n 8 --activation sin --steps 50000 --seed 0 \
  --eval-every 2000 --sampling hammersley --out runs/n8_sin_ham_50k_seed0

echo ""
echo "=== LONG END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import csv
import json
from pathlib import Path

for d in ("n4_sin_ham_30k_seed0", "n8_sin_ham_50k_seed0"):
    p = Path("runs") / d
    if not (p / "metrics.json").exists():
        print(f"{d}: MISSING")
        continue
    m = json.loads((p / "metrics.json").read_text())
    print(f"\n--- {d}: final {m['final_rel_l2']:.3e}, "
          f"t(1e-2) {m.get('time_to_1e-2_s')}, {m['total_time_s']:.0f}s")
    rows = list(csv.DictReader((p / "history.csv").open()))
    prev = None
    for r in rows:
        rel = float(r["rel_l2"])
        if prev is None or abs(rel - prev) > 1e-3:
            print(f"  step {r['step']:>6}  loss {float(r['loss']):.3e}  relL2 {rel:.3e}")
            prev = rel
PY

echo "log: $LOG"
