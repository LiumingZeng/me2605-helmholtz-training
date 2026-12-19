#!/bin/bash
# Scale-up batch: bigger grids (40/80 pts/lambda), higher frequencies
# (n=16/32), 3D Helmholtz, wider networks.  Uses every visible device
# (up to 4 cards = 8 dies) as a worker slot.
#
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_scaleup.sh
#
# Resume-safe: a task whose metrics.json exists is skipped, so a cut job can
# be restarted by resubmitting the same command.

cd /mnt/model/NN_Training/260010268/SLAI_260010268
source ./env.sh || exit 1

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
LOG="logs/scaleup_${STAMP}.log"

echo "=== SCALEUP START $(date -Is) host=$(hostname) ===" | tee -a "$LOG"
echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset>}" | tee -a "$LOG"
"$PY" -u scaleup.py 2>&1 | tee -a "$LOG"
echo "=== SCALEUP END $(date -Is) ===" | tee -a "$LOG"
echo "log: $LOG"
