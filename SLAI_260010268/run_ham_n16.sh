#!/bin/bash
# n=16 Hammersley (16 wavelengths, 25,600 points): faithful + stress test.
#
# Run 1 is the official DeepXDE configuration; run 2 is the stronger-capacity
# variant. Both use 5000 steps to keep the job inside a reasonable wall time.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_n16.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

echo "===== n=16 faithful baseline (w150 d3, 5000 steps, lr 1e-3) ====="
python train.py \
  --n 16 --activation sin --steps 5000 --seed 0 \
  --sampling hammersley \
  --out runs/n16_sin_ham_seed0

echo "===== n=16 stress (w256 d4, 5000 steps, normalized residual) ====="
python train.py \
  --n 16 --activation sin --width 256 --depth 4 --steps 5000 \
  --sampling hammersley --normalize-residual \
  --out runs/n16_sin_ham_w256_d4_seed0
