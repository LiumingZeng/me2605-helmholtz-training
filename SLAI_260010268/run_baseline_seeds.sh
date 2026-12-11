#!/bin/bash
# Baseline seeds for the n=2 sin comparison. Seed 0 already exists from the
# first baseline job; this fills seeds 1 and 2.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_baseline_seeds.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

run() {
  echo "===== RUN: $* ====="
  python train.py "$@"
}

run --n 2 --activation sin --steps 5000 --seed 1 --lr 0.001 --out runs/n2_sin_lr1e-3_seed1
run --n 2 --activation sin --steps 5000 --seed 2 --lr 0.001 --out runs/n2_sin_lr1e-3_seed2
