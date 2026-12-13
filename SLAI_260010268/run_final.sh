#!/bin/bash
# Final gap-filling batch. One upload, one job.
#
# RQ1 (sin vs tanh at n=2): compare the tangent-space spectrum of the two
#     activations at the same seed, and test whether Fourier features rescue
#     tanh. This is the only RQ1 mechanism evidence we are missing.
# RQ2 (why n>=4 fails): 20 points per wavelength, to rule out sampling density
#     under Hammersley (only 10/lam has been tested).
# RQ3 (which intervention reaches n=4): Fourier features, and warm-starting
#     from the trained n=2 model. Plus a second seed at n=4 so the collapse is
#     not a one-seed accident.
#
# Every step is skipped when its output marker already exists, so the job can
# be resubmitted unchanged.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_final.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/final_${STAMP}.log"

# run <slug> <marker-file> <command...>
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

# ---------------------------------------------------------------- RQ1 -------
run diag_sin_n2 runs/diag_sin_n2/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n2_sin_ham_lr1e-3_seed0/model.pt --no-load --diagnose \
  --batch 400 --out runs/diag_sin_n2

run diag_tanh_n2 runs/diag_tanh_n2/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n2_tanh_ham_seed0/model.pt --no-load --diagnose \
  --batch 400 --out runs/diag_tanh_n2

# Density-matched frequency control: 10 points per wavelength in both cases,
# full collocation (n=2: 480 points, n=4: 1,760 points) and the same seed-0
# initialisation. Comparing different m across n would be confounded, because
# the reachable fraction depends strongly on the batch size.
run diag_n2_init_mfull runs/diag_n2_init_mfull/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n2_sin_ham_lr1e-3_seed0/model.pt --no-load --diagnose \
  --batch 480 --out runs/diag_n2_init_mfull

run diag_n4_init_mfull runs/diag_n4_init_mfull/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_seed0/model.pt --no-load --diagnose \
  --batch 1760 --out runs/diag_n4_init_mfull

# Why does full-collocation Gauss-Newton reject every step at n=4 while the
# 400-point version descends? Same checkpoint, two batch sizes.
run diag_n4_ckpt_m400 runs/diag_n4_ckpt_m400/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_seed0/model.pt --diagnose \
  --batch 400 --out runs/diag_n4_ckpt_m400

run diag_n4_ckpt_mfull runs/diag_n4_ckpt_mfull/diagnosis.json \
  python ngd_finetune.py \
  --checkpoint runs/n4_sin_ham_seed0/model.pt --diagnose \
  --batch 1760 --out runs/diag_n4_ckpt_mfull

run n2_tanh_ff runs/n2_tanh_ham_ff_seed0/metrics.json \
  python train.py --n 2 --activation tanh --steps 5000 --seed 0 \
  --fourier-features --sampling hammersley \
  --out runs/n2_tanh_ham_ff_seed0

# ---------------------------------------------------------------- RQ2 -------
run n4_ppw20 runs/n4_sin_ham_ppw20_seed0/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --train-per-wavelength 20 --sampling hammersley \
  --out runs/n4_sin_ham_ppw20_seed0

# ---------------------------------------------------------------- RQ3 -------
run n4_ff runs/n4_sin_ham_ff_seed0/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --fourier-features --sampling hammersley \
  --out runs/n4_sin_ham_ff_seed0

run n4_warm_n2 runs/n4_sin_ham_initn2_seed0/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --init-from runs/n2_sin_ham_lr1e-3_seed0/model.pt --sampling hammersley \
  --out runs/n4_sin_ham_initn2_seed0

run n4_seed1 runs/n4_sin_ham_seed1/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 1 \
  --sampling hammersley --out runs/n4_sin_ham_seed1

# ---------------------------------------------------------------- report ----
echo ""
echo "=== FINAL END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

print(f"{'run':<28} {'relL2':>10} {'t(1e-2)':>9} {'total_s':>8}")
print("-" * 60)
for d in (
    "n2_tanh_ham_ff_seed0",
    "n4_sin_ham_ppw20_seed0",
    "n4_sin_ham_ff_seed0",
    "n4_sin_ham_initn2_seed0",
    "n4_sin_ham_seed1",
):
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{d:<28} {'MISSING':>10}")
        continue
    m = json.loads(p.read_text())
    t = m.get("time_to_1e-2_s")
    print(f"{d:<28} {m['final_rel_l2']:>10.3e} "
          f"{(f'{t:.1f}' if t else 'never'):>9} {m['total_time_s']:>8.1f}")

print()
print(f"{'diag':<20} {'act':>4} {'n':>3} {'m':>5} {'weights':>8} "
      f"{'lambda_max':>11} {'src@1e-6':>9} {'src@1e-8':>9}")
print("-" * 78)
for name in ("diag_sin_n2", "diag_tanh_n2", "diag_n2_init_mfull",
             "diag_n4_init_mfull", "diag_n4_ckpt_m400", "diag_n4_ckpt_mfull"):
    p = Path("runs") / name / "diagnosis.json"
    if not p.exists():
        print(f"{name:<20} MISSING")
        continue
    d = json.loads(p.read_text())
    ck = Path(d["checkpoint"]).parent / "metrics.json"
    act = json.loads(ck.read_text())["args"]["activation"] if ck.exists() else "?"
    weights = "init" if d["no_load"] else "ckpt"
    print(f"{name:<20} {act:>4} {d['n']:>3} {d['m']:>5} {weights:>8} "
          f"{d['lambda_max']:>11.3e} "
          f"{d['source_reachable_fraction']['1e-06']:>9.4f} "
          f"{d['source_reachable_fraction']['1e-08']:>9.4f}")
PY

echo "log: $LOG"
