#!/bin/bash
# Faithful n=32 Hammersley stress test (32 wavelengths, 102,400 points).
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_n32.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

python train.py \
  --n 32 --activation sin --width 256 --depth 4 --steps 5000 \
  --sampling hammersley --normalize-residual \
  --out runs/n32_sin_ham_w256_d4_seed0
