#!/bin/bash
# One batch with every remaining check, so it can run unattended.
#
#  A. Ablation seeds: base / scale-only / preconditioner-only at seed 1 and 2
#     (seed 0 exists). Needed because "neither works alone" rested on one seed.
#  B. Frequency points n = 5 and 6 at 50,000 steps, completing the scaling
#     curve from n = 2 to n = 8.
#  C. n = 4 at 30 points per wavelength with the tuned smoothing, to see
#     whether more points still help.
#  D. FBPINN seeds 1 and 2 at n = 4, S = 2.
#  E. Fourier-mode statistics on three checkpoints of the full recipe
#     (seed 0 / 1 / 2), so the "35% spurious mode" is a distribution, not a
#     single observation.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_extra.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/extra_${STAMP}.log"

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

# A. ablation seeds ---------------------------------------------------------
for s in 1 2; do
  run "abl_base_s$s" "runs/abl_n4_base_seed$s/metrics.json" \
    python train.py --n 4 --activation sin --steps 5000 --seed "$s" \
    --sampling grid --train-per-wavelength 20 --eval-every 500 \
    --out "runs/abl_n4_base_seed$s"
  run "abl_scale_s$s" "runs/abl_n4_scale_seed$s/metrics.json" \
    python train.py --n 4 --activation sin --steps 5000 --seed "$s" \
    --sampling grid --train-per-wavelength 20 --first-layer-scale 20 \
    --eval-every 500 --out "runs/abl_n4_scale_seed$s"
  run "abl_prec_s$s" "runs/abl_n4_prec_seed$s/metrics.json" \
    python train.py --n 4 --activation sin --steps 5000 --seed "$s" \
    --sampling grid --train-per-wavelength 20 --precondition \
    --eval-every 500 --out "runs/abl_n4_prec_seed$s"
done

# B. frequency points -------------------------------------------------------
run n5_50k runs/n5_sin_ham_50k_seed0/metrics.json \
  python train.py --n 5 --activation sin --steps 50000 --seed 0 \
  --eval-every 1000 --sampling hammersley --out runs/n5_sin_ham_50k_seed0

run n6_50k runs/n6_sin_ham_50k_seed0/metrics.json \
  python train.py --n 6 --activation sin --steps 50000 --seed 0 \
  --eval-every 1000 --sampling hammersley --out runs/n6_sin_ham_50k_seed0

# C. more points ------------------------------------------------------------
run n4_ppw30 runs/pre_n4_s20_ppw30_eps0005/metrics.json \
  python train.py --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling grid --precondition --precond-eps 0.005 \
  --first-layer-scale 20 --train-per-wavelength 30 --eval-every 500 \
  --out runs/pre_n4_s20_ppw30_eps0005

# D. FBPINN seeds -----------------------------------------------------------
for s in 1 2; do
  run "fb_n4_s2_seed$s" "runs/fb_n4_s2_w128_d3_ham_seed$s/metrics.json" \
    python fbpinn.py --n 4 --subdomains 2 --width 128 --depth 3 \
    --steps 5000 --lr 5e-3 --scheduler cosine --sampling hammersley --seed "$s" \
    --out "runs/fb_n4_s2_w128_d3_ham_seed$s"
done

# E. mode statistics --------------------------------------------------------
for spec in "seed0 pre_n4_s20_ppw20" "seed1 abl_n4_both_seed1" "seed2 abl_n4_both_seed2"; do
  set -- $spec
  run "modes_$1" "runs/$2/mode_stats.json" \
    python mode_stats.py --run "runs/$2" --out "runs/$2/mode_stats.json"
done

echo ""
echo "=== EXTRA END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import csv
import json
from pathlib import Path


def final(d):
    p = Path("runs") / d / "metrics.json"
    return json.loads(p.read_text())["final_rel_l2"] if p.exists() else None


print("A. ablation at n=4, 20 points/lambda, 5000 steps")
for cfg, dirs in (
    ("base", ["abl_n4_base", "abl_n4_base_seed1", "abl_n4_base_seed2"]),
    ("scale only", ["abl_n4_scale", "abl_n4_scale_seed1", "abl_n4_scale_seed2"]),
    ("precond only", ["abl_n4_prec", "abl_n4_prec_seed1", "abl_n4_prec_seed2"]),
    ("both", ["pre_n4_s20_ppw20", "abl_n4_both_seed1", "abl_n4_both_seed2"]),
):
    vals = [final(d) for d in dirs]
    shown = ["%.4f" % v if v is not None else "--" for v in vals]
    ok = [v for v in vals if v is not None]
    mean = "%.4f" % (sum(ok) / len(ok)) if ok else "--"
    print(f"  {cfg:<14} {shown}  mean {mean}")

print("\nB. frequency sweep, 50,000 steps")
print(f"  {'n':>4} {'loss<1 at step':>15} {'final':>10}")
for tag, n in (("2", 2), ("2p5", 2.5), ("3", 3), ("3p5", 3.5), ("4", 4),
               ("5", 5), ("6", 6), ("8", 8)):
    d = Path("runs") / f"n{tag}_sin_ham_50k_seed0"
    if not (d / "metrics.json").exists():
        print(f"  {n:>4} {'MISSING':>15}")
        continue
    first = "never"
    for r in csv.DictReader((d / "history.csv").open()):
        if float(r["rel_l2"]) < 0.999:
            first = r["step"]
            break
    print(f"  {n:>4} {first:>15} {final(d.name):>10.3e}")

print("\nC. n=4 at 30 points/lambda, tuned smoothing:",
      final("pre_n4_s20_ppw30_eps0005"))
print("\nD. FBPINN n=4 S=2 seeds:",
      [final(f"fb_n4_s2_w128_d3_ham_seed{s}") for s in ("", 1, 2)])

print("\nE. spurious-mode amplitude relative to the target")
for d in ("pre_n4_s20_ppw20", "abl_n4_both_seed1", "abl_n4_both_seed2"):
    p = Path("runs") / d / "mode_stats.json"
    if not p.exists():
        print(f"  {d}: MISSING")
        continue
    m = json.loads(p.read_text())
    big = m["largest_spurious"][0] if m["largest_spurious"] else None
    print(f"  {d}: relL2 {m['rel_l2_recomputed']:.3f}, target amp "
          f"{m['target_amplitude']:.4f}, largest spurious "
          f"{big['mode']} at {big['relative_to_target']*100:.0f}%")
PY

echo "log: $LOG"
