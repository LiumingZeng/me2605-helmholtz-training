#!/bin/bash
# Faithful n=4 Hammersley baseline (failure confirmation on the NPU).
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_n4.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

python train.py \
  --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling hammersley \
  --out runs/n4_sin_ham_seed0
