#!/bin/bash
# Recipe validation: peak lr 5e-3 with cosine decay.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_recipe.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

run() {
  echo "===== RUN: $* ====="
  python train.py "$@"
}

# Primary target: n=2 sin, 3 seeds.
run --n 2 --activation sin --steps 5000 --seed 0 --lr 0.005 --scheduler cosine --out runs/n2_sin_lr5e-3_cos_seed0
run --n 2 --activation sin --steps 5000 --seed 1 --lr 0.005 --scheduler cosine --out runs/n2_sin_lr5e-3_cos_seed1
run --n 2 --activation sin --steps 5000 --seed 2 --lr 0.005 --scheduler cosine --out runs/n2_sin_lr5e-3_cos_seed2

# Does the recipe rescue the higher-frequency failure?
run --n 4 --activation sin --steps 5000 --seed 0 --lr 0.005 --scheduler cosine --out runs/n4_sin_lr5e-3_cos_seed0

# Is the tanh failure also lr-related?
run --n 2 --activation tanh --steps 5000 --seed 0 --lr 0.005 --scheduler cosine --out runs/n2_tanh_lr5e-3_cos_seed0
