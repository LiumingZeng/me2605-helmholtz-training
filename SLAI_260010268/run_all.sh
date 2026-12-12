#!/bin/bash
# One-shot sweep: every remaining Hammersley experiment in a single job.
#
# Submit once:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_all.sh
#
# Properties
#   * resume-safe: a step whose runs/<dir>/metrics.json already exists is skipped,
#     so if the scheduler kills the job you can resubmit the same command.
#   * one log per step under logs/, plus a combined log and a summary file.
#   * per-step `timeout` so one hanging run cannot eat the whole job.
#   * FORCE=1 bash run_all.sh re-runs everything from scratch.
#
# Order matters: ngd_n4 starts from the n=4 checkpoint written by n4_faithful.

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/all_${STAMP}.log"
SUMMARY="logs/all_${STAMP}_summary.txt"
FORCE="${FORCE:-0}"

TIMEOUT_BIN="$(command -v timeout || true)"
if [ -n "$TIMEOUT_BIN" ] && ! "$TIMEOUT_BIN" --version 2>/dev/null | grep -q coreutils; then
  TIMEOUT_BIN=""
fi
if [ -z "$TIMEOUT_BIN" ]; then
  echo "[warn] GNU coreutils timeout not found; steps run without a time limit"
fi

# Build the timeout prefix for one step; empty array when timeout is missing.
tmo_prefix() {
  if [ -n "$TIMEOUT_BIN" ]; then
    TMO=("$TIMEOUT_BIN" --kill-after=30s "$1")
  else
    TMO=()
  fi
}

{
  echo "=== ALL-RUN START $(date -Is) host=$(hostname) ==="
  echo "log: $LOG"
  echo "FORCE=$FORCE"
} | tee -a "$LOG"

step_no=0

# run_step <slug> <marker-dir> <timeout-s> <python args...>
run_step() {
  local slug="$1" marker="$2" limit="$3"
  shift 3
  step_no=$((step_no + 1))
  local step_log="logs/${STAMP}_$(printf '%02d' "$step_no")_${slug}.log"

  if [ "$FORCE" != "1" ] && [ -f "$marker/metrics.json" ]; then
    echo "########## [$step_no] $slug -- SKIPPED (found $marker/metrics.json) ##########" \
      | tee -a "$LOG"
    printf "%-16s SKIPPED (already done)\n" "$slug" >>"$SUMMARY"
    return 0
  fi

  local t0 t1 dt rc
  t0=$(date +%s)
  {
    echo ""
    echo "########## [$step_no] $slug START $(date -Is) limit=${limit}s ##########"
    echo "### python train.py $*"
  } | tee -a "$LOG" "$step_log"

  tmo_prefix "$limit"
  "${TMO[@]}" python train.py "$@" 2>&1 | tee -a "$LOG" "$step_log"
  rc=${PIPESTATUS[0]}

  t1=$(date +%s)
  dt=$((t1 - t0))
  echo "########## [$step_no] $slug exit=$rc elapsed=${dt}s ##########" \
    | tee -a "$LOG" "$step_log"
  printf "%-16s exit=%-3d %5ds  %s\n" "$slug" "$rc" "$dt" "$marker" >>"$SUMMARY"
}

# --- low frequency: faithful baseline + A-type recipe -----------------------
run_step n4_faithful  runs/n4_sin_ham_seed0            900 \
  --n 4  --activation sin --steps 5000 --seed 0 --sampling hammersley \
  --out runs/n4_sin_ham_seed0

run_step n4_recipe    runs/n4_sin_ham_cos_seed0        900 \
  --n 4  --activation sin --steps 5000 --seed 0 --lr 5e-3 --scheduler cosine \
  --sampling hammersley --out runs/n4_sin_ham_cos_seed0

# --- moderate / high frequency: faithful + stress --------------------------
run_step n8_faithful  runs/n8_sin_ham_seed0           1800 \
  --n 8  --activation sin --steps 5000 --seed 0 --sampling hammersley \
  --out runs/n8_sin_ham_seed0

run_step n8_stress    runs/n8_sin_ham_w256_d4_seed0   1800 \
  --n 8  --activation sin --width 256 --depth 4 --steps 10000 \
  --sampling hammersley --normalize-residual \
  --out runs/n8_sin_ham_w256_d4_seed0

run_step n16_faithful runs/n16_sin_ham_seed0          1800 \
  --n 16 --activation sin --steps 5000 --seed 0 --sampling hammersley \
  --out runs/n16_sin_ham_seed0

run_step n16_stress   runs/n16_sin_ham_w256_d4_seed0  1800 \
  --n 16 --activation sin --width 256 --depth 4 --steps 5000 \
  --sampling hammersley --normalize-residual \
  --out runs/n16_sin_ham_w256_d4_seed0

run_step n32_faithful runs/n32_sin_ham_seed0          3600 \
  --n 32 --activation sin --steps 5000 --seed 0 --sampling hammersley \
  --out runs/n32_sin_ham_seed0

run_step n32_norm     runs/n32_sin_ham_norm_seed0     3600 \
  --n 32 --activation sin --steps 5000 --seed 0 \
  --sampling hammersley --normalize-residual \
  --out runs/n32_sin_ham_norm_seed0

# --- natural gradient ------------------------------------------------------
# ngd_finetune.py is not train.py, so these two steps are called directly.
run_ngd() {
  local slug="$1" marker="$2" limit="$3" ckpt="$4"
  shift 4
  step_no=$((step_no + 1))
  local step_log="logs/${STAMP}_$(printf '%02d' "$step_no")_${slug}.log"
  local t0 t1 dt rc

  if [ "$FORCE" != "1" ] && [ -f "$marker/metrics.json" ]; then
    echo "########## [$step_no] $slug -- SKIPPED (found $marker/metrics.json) ##########" \
      | tee -a "$LOG"
    printf "%-16s SKIPPED (already done)\n" "$slug" >>"$SUMMARY"
    return 0
  fi

  if [ ! -f "$ckpt" ]; then
    echo "########## [$step_no] $slug -- SKIPPED (missing checkpoint $ckpt) ##########" \
      | tee -a "$LOG"
    printf "%-16s SKIPPED (missing %s)\n" "$slug" "$ckpt" >>"$SUMMARY"
    return 0
  fi

  t0=$(date +%s)
  {
    echo ""
    echo "########## [$step_no] $slug START $(date -Is) limit=${limit}s ##########"
    echo "### python ngd_finetune.py --checkpoint $ckpt $*"
  } | tee -a "$LOG" "$step_log"

  tmo_prefix "$limit"
  "${TMO[@]}" python ngd_finetune.py --checkpoint "$ckpt" "$@" \
    2>&1 | tee -a "$LOG" "$step_log"
  rc=${PIPESTATUS[0]}

  t1=$(date +%s)
  dt=$((t1 - t0))
  echo "########## [$step_no] $slug exit=$rc elapsed=${dt}s ##########" \
    | tee -a "$LOG" "$step_log"
  printf "%-16s exit=%-3d %5ds  %s\n" "$slug" "$rc" "$dt" "$marker" >>"$SUMMARY"
}

run_ngd ngd_n2 runs/n2_sin_ham_cos_seed2_ngd 900 \
  runs/n2_sin_ham_cos_seed2/model.pt \
  --steps 30 --batch 400 --lr 1.0 --damping 1e-3 \
  --out runs/n2_sin_ham_cos_seed2_ngd

run_ngd ngd_n4 runs/n4_sin_ham_seed0_ngd     1800 \
  runs/n4_sin_ham_seed0/model.pt \
  --steps 30 --batch 400 --lr 1.0 --damping 1e-3 \
  --out runs/n4_sin_ham_seed0_ngd

{
  echo ""
  echo "=== ALL-RUN END $(date -Is) ==="
  echo "--- step summary ---"
  cat "$SUMMARY"
} | tee -a "$LOG"

# --- result table ----------------------------------------------------------
echo ""
echo "--- metrics table ---"
python - "$LOG" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
from pathlib import Path

dirs = [
    "n4_sin_ham_seed0",
    "n4_sin_ham_cos_seed0",
    "n8_sin_ham_seed0",
    "n8_sin_ham_w256_d4_seed0",
    "n16_sin_ham_seed0",
    "n16_sin_ham_w256_d4_seed0",
    "n32_sin_ham_seed0",
    "n32_sin_ham_norm_seed0",
    "n2_sin_ham_cos_seed2_ngd",
    "n4_sin_ham_seed0_ngd",
]
hdr = f"{'run':<34} {'relL2':>10} {'t(1e-2)':>9} {'total_s':>9}"
print(hdr)
print("-" * len(hdr))
for d in dirs:
    p = Path("runs") / d / "metrics.json"
    if not p.exists():
        print(f"{d:<34} {'MISSING':>10}")
        continue
    m = json.loads(p.read_text())
    rel = m.get("final_rel_l2")
    t2 = m.get("time_to_1e-2_s")
    tot = m.get("total_time_s")
    rel_s = f"{rel:.3e}" if isinstance(rel, (int, float)) else "nan"
    t2_s = f"{t2:.1f}" if isinstance(t2, (int, float)) else "never"
    tot_s = f"{tot:.1f}" if isinstance(tot, (int, float)) else "-"
    print(f"{d:<34} {rel_s:>10} {t2_s:>9} {tot_s:>9}")
PY

echo ""
echo "logs: $LOG"
echo "summary: $SUMMARY"
