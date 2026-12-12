#!/bin/bash
# n=32 Hammersley (32 wavelengths, 102,400 points): faithful + normalized.
#
# At n=32 the un-normalized residual loss is O(k0^4) ~ 4e8, so run 2 divides
# the residual by k0^2 to separate "loss scale" from "spectral bias".
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_n32.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

echo "===== n=32 faithful baseline (w150 d3, 5000 steps, lr 1e-3) ====="
python train.py \
  --n 32 --activation sin --steps 5000 --seed 0 \
  --sampling hammersley \
  --out runs/n32_sin_ham_seed0

echo "===== n=32 normalized residual (w150 d3, 5000 steps) ====="
python train.py \
  --n 32 --activation sin --steps 5000 --seed 0 \
  --sampling hammersley --normalize-residual \
  --out runs/n32_sin_ham_norm_seed0
