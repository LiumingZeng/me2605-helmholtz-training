#!/bin/bash
# Four diagnostics that complete the mechanism story.
#
# 1-2. Density-matched initialisation pair: same seed-0 initialisation, ten
#      points per wavelength, full collocation. This is the controlled
#      comparison between n=2 and n=4 (local CPU previews: 0.170 vs 0.000 at
#      the 1e-8 threshold; this job produces the NPU numbers).
# 3-4. The warm-start checkpoint, which is the only n=4 run that leaves the
#      zero solution (relL2 0.506). Measuring its reachable fraction at both
#      batch sizes shows whether starting from an n=2 solution raises the
#      representable part of the source.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_diag2.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/diag2_${STAMP}.log"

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

run diag_n2_init_mfull runs/diag_n2_init_mfull/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n2_sin_ham_lr1e-3_seed0/model.pt --no-load --diagnose \
  --batch 480 --out runs/diag_n2_init_mfull

run diag_n4_init_mfull runs/diag_n4_init_mfull/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_seed0/model.pt --no-load --diagnose \
  --batch 1760 --out runs/diag_n4_init_mfull

run diag_n4_warm_m400 runs/diag_n4_warm_m400/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_initn2_seed0/model.pt --diagnose \
  --batch 400 --out runs/diag_n4_warm_m400

run diag_n4_warm_mfull runs/diag_n4_warm_mfull/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_initn2_seed0/model.pt --diagnose \
  --batch 1760 --out runs/diag_n4_warm_mfull

echo ""
echo "=== DIAG2 END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

print(f"{'diag':<22} {'n':>3} {'m':>5} {'weights':>8} {'lambda_max':>11} "
      f"{'src@1e-6':>9} {'src@1e-8':>9}")
print("-" * 74)
for name in ("diag_n2_init_mfull", "diag_n4_init_mfull",
             "diag_n4_warm_m400", "diag_n4_warm_mfull"):
    p = Path("runs") / name / "diagnosis.json"
    if not p.exists():
        print(f"{name:<22} MISSING")
        continue
    d = json.loads(p.read_text())
    weights = "init" if d["no_load"] else "ckpt"
    print(f"{name:<22} {d['n']:>3} {d['m']:>5} {weights:>8} "
          f"{d['lambda_max']:>11.3e} "
          f"{d['source_reachable_fraction']['1e-06']:>9.4f} "
          f"{d['source_reachable_fraction']['1e-08']:>9.4f}")
PY

echo "log: $LOG"
