#!/bin/bash
# Long NGD runs: does Gauss-Newton actually solve n=4, or just leave the
# zero solution briefly?
#
# The 30-step re-run took n=4 from relL2 1.000 to 0.788 with the loss still
# falling fast at the end. This job continues the trajectory to 300 steps and
# re-runs n=2 for 100 steps as a converged reference.
#
# Each run is skipped if runs/<dir>/metrics.json already exists, so a job that
# is killed can be resubmitted unchanged.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ngd_long.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/ngdlong_${STAMP}.log"

# run <slug> <out-dir> <python args...>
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

# 1) n=4, the main question. 300 steps at ~2 s/step.
run ngd_n4_300 runs/n4_sin_ham_seed0_ngd300 \
  --checkpoint runs/n4_sin_ham_seed0/model.pt \
  --steps 300 --batch 400 --lr 1.0 --damping 1e-3 --max-halvings 20 \
  --out runs/n4_sin_ham_seed0_ngd300

# 2) n=2 reference: where does an already-working case settle?
run ngd_n2_100 runs/n2_sin_ham_cos_seed2_ngd100 \
  --checkpoint runs/n2_sin_ham_cos_seed2/model.pt \
  --steps 100 --batch 400 --lr 1.0 --damping 1e-3 --max-halvings 20 \
  --out runs/n2_sin_ham_cos_seed2_ngd100

echo ""
echo "=== NGD-LONG END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import csv
import json
from pathlib import Path

for d in ("n4_sin_ham_seed0_ngd300", "n2_sin_ham_cos_seed2_ngd100"):
    out = Path("runs") / d
    m = out / "metrics.json"
    print(f"--- {d} ---")
    if not m.exists():
        print("  MISSING (run not finished)")
        continue
    meta = json.loads(m.read_text())
    print(f"  final_rel_l2 {meta['final_rel_l2']:.4e}  loss {meta['final_loss']:.4e}"
          f"  time {meta['total_time_s']:.1f}s")
    h = out / "history.csv"
    rows = list(csv.DictReader(h.open())) if h.exists() else []
    for r in rows[:: max(1, len(rows) // 8)] + rows[-1:]:
        print(f"  step {r['step']:>4}  loss {float(r['loss']):.4e}"
              f"  relL2 {float(r['rel_l2']):.4e}  lr {r['lr_used']}")
PY

echo "log: $LOG"
