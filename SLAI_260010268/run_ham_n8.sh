#!/bin/bash
# n=8 Hammersley: faithful baseline + a stronger-capacity stress test.
#
# Run 1 keeps the official DeepXDE configuration so n=8 is comparable with
# n=2 and n=4 in the frequency map. Run 2 adds capacity, steps and residual
# normalization; if n=8 still fails there, the collapse is not a capacity or
# loss-scale problem.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_n8.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

echo "===== n=8 faithful baseline (w150 d3, 5000 steps, lr 1e-3) ====="
python train.py \
  --n 8 --activation sin --steps 5000 --seed 0 \
  --sampling hammersley \
  --out runs/n8_sin_ham_seed0

echo "===== n=8 stress (w256 d4, 10k steps, normalized residual) ====="
python train.py \
  --n 8 --activation sin --width 256 --depth 4 --steps 10000 \
  --sampling hammersley --normalize-residual \
  --out runs/n8_sin_ham_w256_d4_seed0
