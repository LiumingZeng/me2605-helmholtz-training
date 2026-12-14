#!/bin/bash
# Frequency sweep at a fixed 50,000-step budget.
#
# The scaling claim "the loss starts decreasing about 10x later per doubling"
# was supported by n=2 (supervised fit) and n=4 (30k steps), which is not
# enough. This runs intermediate frequencies at the same budget as n=8, so
# every point has a comparable measurement.
#
# Only half-integer n is admissible: k0 = 2*pi*n must be a multiple of pi so
# that the exact solution sin(k0 x) sin(k0 y) vanishes at x = 1.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_k_sweep.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/ksweep_${STAMP}.log"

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

for spec in "2 2" "2.5 2p5" "3 3" "3.5 3p5" "4 4"; do
  set -- $spec
  n="$1"; tag="$2"
  run "n${tag}_50k" "runs/n${tag}_sin_ham_50k_seed0/metrics.json" \
    python train.py --n "$n" --activation sin --steps 50000 --seed 0 \
    --eval-every 1000 --sampling hammersley \
    --out "runs/n${tag}_sin_ham_50k_seed0"
done

echo ""
echo "=== K-SWEEP END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import csv
import json
from pathlib import Path

rows = []
for tag, n in (("2", 2), ("2p5", 2.5), ("3", 3), ("3p5", 3.5),
               ("4", 4), ("8", 8)):
    d = Path("runs") / f"n{tag}_sin_ham_50k_seed0"
    p = d / "metrics.json"
    if not p.exists():
        rows.append((n, "MISSING", "", ""))
        continue
    m = json.loads(p.read_text())
    first = "never"
    hist = list(csv.DictReader((d / "history.csv").open()))
    for r in hist:
        if float(r["rel_l2"]) < 0.999:
            first = r["step"]
            break
    rows.append((n, first, f"{m['final_rel_l2']:.3e}",
                 f"{m['total_time_s']:.0f}"))

print(f"{'n':>4} {'loss<1 at step':>15} {'final relL2':>12} {'time (s)':>9}")
print("-" * 44)
for n, first, final, t in rows:
    print(f"{n:>4} {first:>15} {final:>12} {t:>9}")
PY

echo "log: $LOG"
