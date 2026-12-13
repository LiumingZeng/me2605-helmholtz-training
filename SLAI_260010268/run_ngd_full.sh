#!/bin/bash
# Does full collocation rescue n=4 under Gauss-Newton?
#
# The 300-step run optimised the residual on 400 of the 1,760 Hammersley
# points and drove the training loss down by a factor of 3.3e4, while the test
# error bottomed out at 0.734 (step 41) and then rose to 0.932. That is an
# under-constrained collocation set, not an optimizer that cannot descend.
#
# This job repeats the experiment with every collocation point (m = 1,760,
# i.e. 10 points per wavelength, the same set Adam used) for 30 steps. If the
# test error falls to ~1e-2 the n>=4 failure was an optimization problem; if it
# stalls near 0.7 with a small residual the failure is representational.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ngd_full.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/ngdfull_${STAMP}.log"

run() {
  local slug="$1" out="$2"
  shift 2
  if [ -f "$out/metrics.json" ]; then
    echo "########## $slug SKIPPED (found $out/metrics.json) ##########" | tee -a "$LOG"
    return 0
  fi
  {
    echo ""
    echo "########## $slug START $(date -Is) ##########"
    echo "### python ngd_finetune.py $*"
  } | tee -a "$LOG"
  python ngd_finetune.py "$@" 2>&1 | tee -a "$LOG"
  echo "########## $slug exit=${PIPESTATUS[0]} $(date -Is) ##########" | tee -a "$LOG"
}

# n=4 with the full Hammersley collocation set (1,760 points). The dual system
# is 1,760 x 1,760, so each step costs several times the m=400 run.
run ngd_n4_mfull runs/n4_sin_ham_seed0_ngdfull \
  --checkpoint runs/n4_sin_ham_seed0/model.pt \
  --steps 30 --batch 1760 --lr 1.0 --damping 1e-3 --max-halvings 20 \
  --save-every 5 --out runs/n4_sin_ham_seed0_ngdfull

echo ""
echo "=== NGD-FULL END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import csv
import json
from pathlib import Path

d = "n4_sin_ham_seed0_ngdfull"
out = Path("runs") / d
m = out / "metrics.json"
if not m.exists():
    print(f"{d}: MISSING (run did not finish)")
else:
    meta = json.loads(m.read_text())
    print(f"{d}: relL2 {meta['final_rel_l2']:.4e}  loss {meta['final_loss']:.4e}"
          f"  time {meta['total_time_s']:.1f}s")
    rows = list(csv.DictReader((out / "history.csv").open()))
    print(f"{'step':>5} {'loss':>10} {'relL2':>10} {'lr':>8}")
    for r in rows[:: max(1, len(rows) // 10)] + rows[-1:]:
        print(f"{r['step']:>5} {float(r['loss']):>10.3e} "
              f"{float(r['rel_l2']):>10.3e} {r['lr_used']:>8}")
PY

echo "log: $LOG"
