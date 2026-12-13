#!/bin/bash
# Does domain decomposition make n>=4 trainable?
#
# The mechanism says the network is stuck in a low-reachability basin whose
# barrier grows with the number of wavelengths each subnetwork must represent.
# Splitting the domain into S x S windows gives each subnetwork n/S
# wavelengths, which is the regime where the baseline trains (n=2).
#
# The S=1 run is a control: with a flat window and global coordinates the
# model reduces exactly to the baseline, and it reproduces the baseline error
# locally (4.02e-3 vs 4.07e-3).
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_fbpinn.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/fbpinn_${STAMP}.log"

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

# Control: must reproduce the single-network baseline.
run fb_n2_s1 runs/fb_n2_s1_w150_d3_ham_seed0/metrics.json \
  python fbpinn.py --n 2 --subdomains 1 --width 150 --depth 3 \
  --steps 5000 --lr 1e-3 --sampling hammersley \
  --out runs/fb_n2_s1_w150_d3_ham_seed0

# n=4: each subnetwork sees 2 wavelengths at S=2 and 1 at S=4.
run fb_n4_s2 runs/fb_n4_s2_w128_d3_ham_seed0/metrics.json \
  python fbpinn.py --n 4 --subdomains 2 --width 128 --depth 3 \
  --steps 5000 --lr 5e-3 --scheduler cosine --sampling hammersley \
  --out runs/fb_n4_s2_w128_d3_ham_seed0

run fb_n4_s4 runs/fb_n4_s4_w64_d3_ham_seed0/metrics.json \
  python fbpinn.py --n 4 --subdomains 4 --width 64 --depth 3 \
  --steps 5000 --lr 5e-3 --scheduler cosine --sampling hammersley \
  --out runs/fb_n4_s4_w64_d3_ham_seed0

# n=8 at S=4 also gives each subnetwork 2 wavelengths.
run fb_n8_s4 runs/fb_n8_s4_w64_d3_ham_seed0/metrics.json \
  python fbpinn.py --n 8 --subdomains 4 --width 64 --depth 3 \
  --steps 5000 --lr 5e-3 --scheduler cosine --sampling hammersley \
  --out runs/fb_n8_s4_w64_d3_ham_seed0

echo ""
echo "=== FBPINN END $(date -Is) ==="
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

runs = [
    ("fb_n2_s1_w150_d3_ham_seed0", 2, 1, "baseline control"),
    ("fb_n4_s2_w128_d3_ham_seed0", 4, 2, "2 wavelengths/window"),
    ("fb_n4_s4_w64_d3_ham_seed0", 4, 4, "1 wavelength/window"),
    ("fb_n8_s4_w64_d3_ham_seed0", 8, 4, "2 wavelengths/window"),
]
print(f"{'run':<32} {'n':>2} {'S':>2} {'relL2':>10} {'t(1e-2)':>8} {'total_s':>8}")
print("-" * 68)
for d, n, s, note in runs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{d:<32} {n:>2} {s:>2} MISSING")
        continue
    m = json.loads(p.read_text())
    t = m.get("time_to_1e-2_s")
    print(f"{d:<32} {n:>2} {s:>2} {m['final_rel_l2']:>10.3e} "
          f"{(f'{t:.1f}' if t else 'never'):>8} {m['total_time_s']:>8.1f}")

print()
print("baseline reference (single network, faithful config):")
print("  n=2  4.07e-3    n=4  1.000    n=8  1.000")
PY

echo "log: $LOG"
