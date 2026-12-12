#!/bin/bash
# Re-run NGD with the checkpoint's own sampler and a deeper line search,
# plus the tangent-space diagnostics at n = 2, 4, 8, 16.
#
# Why: the first NGD job used grid collocation/test points even though the
# checkpoints were trained on Hammersley, so its n=4 "lr = 0" outcome was
# measured on the wrong point set. The line search also only went down to
# lr/32, while the Gauss-Newton step scales like k0^-4 and needs ~16x smaller
# steps at n=4 than at n=2.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ngd_fix.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/ngdfix_${STAMP}.log"

run() {
  local name="$1"
  shift
  {
    echo ""
    echo "########## $name START $(date -Is) ##########"
    echo "### $*"
  } | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
  echo "########## $name exit=${PIPESTATUS[0]} $(date -Is) ##########" | tee -a "$LOG"
}

# --- diagnostics: same seed-0 initialisation, only k0 differs ----------------
run diag_init_n2 python ngd_finetune.py \
  --checkpoint runs/n2_sin_ham_lr1e-3_seed0/model.pt --no-load \
  --diagnose --batch 400 --out runs/diag_init_n2

run diag_init_n4 python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_seed0/model.pt --no-load \
  --diagnose --batch 400 --out runs/diag_init_n4

run diag_init_n8 python ngd_finetune.py \
  --checkpoint runs/n8_sin_ham_seed0/model.pt --no-load \
  --diagnose --batch 400 --out runs/diag_init_n8

run diag_init_n16 python ngd_finetune.py \
  --checkpoint runs/n16_sin_ham_seed0/model.pt --no-load \
  --diagnose --batch 400 --out runs/diag_init_n16

# --- NGD, faithful sampler, 20 backtracking levels --------------------------
run ngd_n2_fix python ngd_finetune.py \
  --checkpoint runs/n2_sin_ham_cos_seed2/model.pt \
  --steps 30 --batch 400 --lr 1.0 --damping 1e-3 --max-halvings 20 \
  --out runs/n2_sin_ham_cos_seed2_ngd2

run ngd_n4_fix python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_seed0/model.pt \
  --steps 30 --batch 400 --lr 1.0 --damping 1e-3 --max-halvings 20 \
  --out runs/n4_sin_ham_seed0_ngd2

# The k0^-4 argument says the usable step should be ~1/16 of the n=2 one;
# this second variant starts there instead of relying on backtracking.
run ngd_n4_lr1e2 python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_seed0/model.pt \
  --steps 30 --batch 400 --lr 1e-2 --damping 1e-3 --max-halvings 20 \
  --out runs/n4_sin_ham_seed0_ngd_lr1e2

# Stronger damping shrinks the minimum-norm GN step before line search.
run ngd_n4_damp01 python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_seed0/model.pt \
  --steps 30 --batch 400 --lr 1.0 --damping 0.1 --max-halvings 20 \
  --out runs/n4_sin_ham_seed0_ngd_damp01

echo ""
echo "=== NGD-FIX END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

dirs = [
    "n2_sin_ham_cos_seed2_ngd2",
    "n4_sin_ham_seed0_ngd2",
    "n4_sin_ham_seed0_ngd_lr1e2",
    "n4_sin_ham_seed0_ngd_damp01",
]
print(f"{'run':<34} {'relL2':>10} {'loss':>10} {'t_s':>7} {'lr_used':>8}")
print("-" * 74)
for d in dirs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{d:<34} MISSING")
        continue
    m = json.loads(p.read_text())
    h = Path("runs") / d / "history.csv"
    last_lr = ""
    if h.exists():
        rows = h.read_text().strip().splitlines()
        if len(rows) > 1:
            last_lr = rows[-1].split(",")[3]
    print(f"{d:<34} {m['final_rel_l2']:>10.3e} {m['final_loss']:>10.3e} "
          f"{m['total_time_s']:>7.1f} {last_lr:>8}")

print()
print(f"{'diag':<16} {'lambda_max':>12} {'src@1e-6':>10} {'src@1e-8':>10}")
print("-" * 52)
for n in (2, 4, 8, 16):
    p = Path("runs") / f"diag_init_n{n}" / "diagnosis.json"
    if not p.exists():
        print(f"diag_init_n{n:<4} MISSING")
        continue
    d = json.loads(p.read_text())
    print(f"diag_init_n{n:<4} {d['lambda_max']:>12.3e} "
          f"{d['source_reachable_fraction']['1e-06']:>10.4f} "
          f"{d['source_reachable_fraction']['1e-08']:>10.4f}")
PY

echo "log: $LOG"
