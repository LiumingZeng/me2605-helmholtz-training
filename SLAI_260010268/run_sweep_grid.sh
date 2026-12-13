#!/bin/bash
# Parallel hyper-parameter sweep: lr x width x n x seed.
#
# (run_sweep.sh is the older, superseded grid-sampling comparison sweep;
#  this script uses the faithful Hammersley configuration.)
#
# Two training processes run at once, one per die, by overriding
# ASCEND_RT_VISIBLE_DEVICES in each subshell. Every run writes its own
# runs/<name>/metrics.json, so the sweep is resume-safe: a run whose metrics
# already exist is skipped, and a job that is cut can be resubmitted.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_sweep_grid.sh
#
# FORCE=1 reruns configurations whose runs/<name>/metrics.json already
# exists. Needed once after fixing the missing --lr flag.
#
# 5 lr x 4 width x 2 n x 2 seeds = 80 runs, ~40 min with two dies.

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs/sweep
LOG="logs/sweep_${STAMP}.log"

# The job normally exposes devices 0,1. Fall back to a single die if the
# second one is not visible.
VIS="${ASCEND_RT_VISIBLE_DEVICES:-0,1}"
DIE0="${VIS%%,*}"
if [ "$VIS" = "$DIE0" ]; then DIE1="$DIE0"; else DIE1="${VIS#*,}"; DIE1="${DIE1%%,*}"; fi

{
  echo "=== SWEEP START $(date -Is) host=$(hostname) ==="
  echo "visible devices: $VIS  -> dies $DIE0 and $DIE1"
} | tee -a "$LOG"

LRS="0.0001 0.0003 0.001 0.003 0.005"
WIDTHS="50 100 150 200"
NS="2 4"
SEEDS="0 1"

# Build the list of pending runs.
configs=()
for n in $NS; do
  for lr in $LRS; do
    for w in $WIDTHS; do
      for s in $SEEDS; do
        lr_tag=$(printf "%g" "$lr")
        name="sweep_n${n}_lr${lr_tag}_w${w}_seed${s}"
        if [ "${FORCE:-0}" != "1" ] && [ -f "runs/$name/metrics.json" ]; then
          continue
        fi
        configs+=("$name|$n|$lr|$w|$s")
      done
    done
  done
done

echo "pending runs: ${#configs[@]}" | tee -a "$LOG"

launch() {
  local spec="$1" die="$2"
  IFS='|' read -r name n lr w s <<< "$spec"
  mkdir -p "runs/$name"
  ASCEND_RT_VISIBLE_DEVICES="$die" python train.py \
    --n "$n" --activation sin --width "$w" --depth 3 --lr "$lr" \
    --steps 5000 --seed "$s" --sampling hammersley \
    --out "runs/$name" > "logs/sweep/${name}.log" 2>&1
}

idx=0
while [ "$idx" -lt "${#configs[@]}" ]; do
  a="${configs[$idx]}"
  b=""
  if [ $((idx + 1)) -lt "${#configs[@]}" ]; then b="${configs[$((idx + 1))]}"; fi
  echo "--- pair $((idx / 2 + 1)): $a | ${b:-none} $(date -Is)" | tee -a "$LOG"
  launch "$a" "$DIE0" &
  p0=$!
  if [ -n "$b" ]; then launch "$b" "$DIE1" & p1=$!; else p1=""; fi
  wait "$p0"
  if [ -n "$p1" ]; then wait "$p1"; fi
  idx=$((idx + 2))
done

echo "" | tee -a "$LOG"
echo "=== SWEEP END $(date -Is) ===" | tee -a "$LOG"
python - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path

lrs = ["0.0001", "0.0003", "0.001", "0.003", "0.005"]
widths = [50, 100, 150, 200]
for n in (2, 4):
    print(f"\n=== n={n}: final relL2 (mean of 2 seeds) ===")
    print("lr \\ width " + " ".join(f"{w:>10}" for w in widths))
    for lr in lrs:
        row = []
        for w in widths:
            vals = []
            for s in (0, 1):
                p = Path("runs") / f"sweep_n{n}_lr{lr}_w{w}_seed{s}" / "metrics.json"
                if p.exists():
                    vals.append(json.loads(p.read_text())["final_rel_l2"])
            row.append(f"{sum(vals)/len(vals):>10.3e}" if vals else f"{'--':>10}")
        print(f"{lr:<10} " + " ".join(row))
PY

echo "log: $LOG"
