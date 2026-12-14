#!/bin/bash
# Preconditioned residual: does a Dirichlet-aware loss plus a fast escape
# solve n>=4 inside the official budget?
#
# Three ingredients, each justified by a measurement:
#   1. first-layer scale 20 (n=4) / 40 (n=8): leaves the plateau in <400 steps
#      instead of 12,000.
#   2. Dirichlet preconditioned residual, 1/|lambda - k0^2| in the sine basis:
#      turns the residual loss into (approximately) the L2 error, so the
#      near-null modes are penalised.
#   3. 20 points per wavelength: on the 10 points/lambda grid the discrete
#      operator itself has near-null modes and the preconditioned residual is
#      44x smaller than the true error; at 20 points it matches within 1.3x.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_precond.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/precond_${STAMP}.log"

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

# single network, n=4
run pre_n4_ppw20 runs/pre_n4_s20_ppw20/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --first-layer-scale 20 \
  --train-per-wavelength 20 --eval-every 250 \
  --out runs/pre_n4_s20_ppw20

run pre_n4_ppw40 runs/pre_n4_s20_ppw40/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --first-layer-scale 20 \
  --train-per-wavelength 40 --eval-every 250 \
  --out runs/pre_n4_s20_ppw40

# single network, n=8
run pre_n8_ppw20 runs/pre_n8_s40_ppw20/metrics.json \
  python train.py --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --first-layer-scale 40 \
  --train-per-wavelength 20 --eval-every 250 \
  --out runs/pre_n8_s40_ppw20

# domain decomposition + precondition, n=4
run pre_fb_n4 runs/fb_pre_n4_s2_ppw20/metrics.json \
  python fbpinn.py --n 4 --subdomains 2 --width 128 --depth 3 \
  --steps 5000 --lr 1e-3 --sampling grid --precondition \
  --first-layer-scale 20 --train-per-wavelength 20 --eval-every 250 \
  --out runs/fb_pre_n4_s2_ppw20

# domain decomposition + precondition, n=8 (10 ppw keeps the cost at 16 nets)
run pre_fb_n8 runs/fb_pre_n8_s4_ppw10/metrics.json \
  python fbpinn.py --n 8 --subdomains 4 --width 64 --depth 3 \
  --steps 5000 --lr 1e-3 --sampling grid --precondition \
  --first-layer-scale 40 --eval-every 250 \
  --out runs/fb_pre_n8_s4_ppw10

echo ""
echo "=== PRECOND END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

runs = [
    ("pre_n4_s20_ppw20", "n=4 single, 20ppw"),
    ("pre_n4_s20_ppw40", "n=4 single, 40ppw"),
    ("pre_n8_s40_ppw20", "n=8 single, 20ppw"),
    ("fb_pre_n4_s2_ppw20", "n=4 FBPINN S=2, 20ppw"),
    ("fb_pre_n8_s4_ppw10", "n=8 FBPINN S=4, 10ppw"),
]
print(f"{'run':<22} {'config':<24} {'relL2':>10} {'total_s':>8}")
print("-" * 68)
for d, note in runs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{d:<22} {note:<24} MISSING")
        continue
    m = json.loads(p.read_text())
    print(f"{d:<22} {note:<24} {m['final_rel_l2']:>10.3e} {m['total_time_s']:>8.1f}")
PY

echo "log: $LOG"
