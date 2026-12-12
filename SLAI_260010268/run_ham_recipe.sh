#!/bin/bash
# Faithful DeepXDE recipe on the NPU: Hammersley sampling, n=2, lr=5e-3 + cosine.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_recipe.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

run() {
  echo "===== RUN: $* ====="
  python train.py "$@"
}

run --n 2 --activation sin --steps 5000 --seed 0 --lr 0.005 --scheduler cosine --sampling hammersley --out runs/n2_sin_ham_cos_seed0
run --n 2 --activation sin --steps 5000 --seed 1 --lr 0.005 --scheduler cosine --sampling hammersley --out runs/n2_sin_ham_cos_seed1
run --n 2 --activation sin --steps 5000 --seed 2 --lr 0.005 --scheduler cosine --sampling hammersley --out runs/n2_sin_ham_cos_seed2
