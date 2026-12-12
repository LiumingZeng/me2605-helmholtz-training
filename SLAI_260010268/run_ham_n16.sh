#!/bin/bash
# Faithful n=16 Hammersley stress test (16 wavelengths, 25,600 points).
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_n16.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

python train.py \
  --n 16 --activation sin --width 256 --depth 4 --steps 10000 \
  --sampling hammersley --normalize-residual \
  --out runs/n16_sin_ham_w256_d4_seed0
