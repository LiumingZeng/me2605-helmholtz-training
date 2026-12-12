#!/bin/bash
# n=4 Hammersley: faithful baseline + A-type recipe, same NPU, same code.
#
# Run 1 is the official DeepXDE configuration (width 150, depth 3, 5000 Adam
# steps, lr 1e-3). Run 2 applies the n=2 recipe (peak lr 5e-3 + cosine decay)
# to test whether the speedup recipe rescues the n=4 collapse.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_n4.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

echo "===== n=4 faithful baseline (w150 d3, 5000 steps, lr 1e-3) ====="
python train.py \
  --n 4 --activation sin --steps 5000 --seed 0 \
  --sampling hammersley \
  --out runs/n4_sin_ham_seed0

echo "===== n=4 A-type recipe (lr 5e-3 + cosine) ====="
python train.py \
  --n 4 --activation sin --steps 5000 --seed 0 --lr 5e-3 --scheduler cosine \
  --sampling hammersley \
  --out runs/n4_sin_ham_cos_seed0
