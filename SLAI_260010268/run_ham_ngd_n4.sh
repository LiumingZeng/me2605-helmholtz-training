#!/bin/bash
# Does second-order conditioning rescue the n=4 collapse?
#
# Starts from the faithful n=4 Hammersley checkpoint (relL2 ~ 1.0, output ~ 0)
# produced by run_ham_n4.sh, and applies dual Gauss-Newton steps. If NGD only
# lowers the residual on the sampled subset but relL2 stays ~1.0, the n=4
# failure is not just optimizer conditioning.
#
# Submit AFTER SLAI_260010268-ham-n4 has finished:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_ngd_n4.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

CKPT=runs/n4_sin_ham_seed0/model.pt
if [ ! -f "$CKPT" ]; then
  echo "[error] missing checkpoint: $CKPT"
  echo "[error] run run_ham_n4.sh first (job SLAI_260010268-ham-n4)."
  ls -l runs 2>/dev/null
  exit 1
fi

echo "===== NGD n=4 from $CKPT ====="
python ngd_finetune.py \
  --checkpoint "$CKPT" \
  --steps 30 \
  --batch 400 \
  --lr 1.0 \
  --damping 1e-3 \
  --out runs/n4_sin_ham_seed0_ngd
