#!/bin/bash
# High-frequency stress test: n=32 (32 wavelengths, k0=64*pi ~ 201).
# 10 points per wavelength -> 320x320 = 102,400 collocation points.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_n32.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

python train.py \
  --n 32 --activation sin --width 256 --depth 4 \
  --steps 5000 --train-per-wavelength 10 --normalize-residual \
  --out runs/n32_sin_w256_d4_seed0
