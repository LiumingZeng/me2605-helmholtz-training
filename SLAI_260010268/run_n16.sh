#!/bin/bash
# High-frequency stress test: n=16 (16 wavelengths, k0=32*pi ~ 100.5).
# 10 points per wavelength -> 160x160 = 25,600 collocation points.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_n16.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

python train.py \
  --n 16 --activation sin --width 256 --depth 4 \
  --steps 10000 --train-per-wavelength 10 --normalize-residual \
  --out runs/n16_sin_w256_d4_seed0
