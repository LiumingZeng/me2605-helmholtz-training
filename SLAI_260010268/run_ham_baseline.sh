#!/bin/bash
# Faithful DeepXDE baseline on the NPU: Hammersley sampling, n=2.
# Also runs one tanh baseline to confirm the activation gap.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_baseline.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

run() {
  echo "===== RUN: $* ====="
  python train.py "$@"
}

run --n 2 --activation sin --steps 5000 --seed 0 --sampling hammersley --out runs/n2_sin_ham_lr1e-3_seed0
run --n 2 --activation sin --steps 5000 --seed 1 --sampling hammersley --out runs/n2_sin_ham_lr1e-3_seed1
run --n 2 --activation sin --steps 5000 --seed 2 --sampling hammersley --out runs/n2_sin_ham_lr1e-3_seed2
run --n 2 --activation tanh --steps 5000 --seed 0 --sampling hammersley --out runs/n2_tanh_ham_seed0
