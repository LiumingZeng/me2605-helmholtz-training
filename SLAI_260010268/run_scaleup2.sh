#!/bin/bash
# Scale-up follow-up (phase C): 3D scale/eps probes, 3D n=2 longer runs,
# n=16 on a 40 pts/lambda grid, n=32 smoothing probes.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_scaleup2.sh
#
# Resume-safe: a task whose metrics.json exists is skipped.

cd /mnt/model/NN_Training/260010268/SLAI_260010268
source ./env.sh || exit 1

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/scaleup2_${STAMP}.log"

echo "=== SCALEUP2 START $(date -Is) host=$(hostname) ===" | tee -a "$LOG"
echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset>}" | tee -a "$LOG"
"$PY" -u scaleup2.py 2>&1 | tee -a "$LOG"
echo "=== SCALEUP2 END $(date -Is) ===" | tee -a "$LOG"
echo "log: $LOG"
