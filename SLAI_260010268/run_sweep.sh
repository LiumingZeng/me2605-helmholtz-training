#!/bin/bash
# Comparison sweep: n=2 vs n=4, tanh vs sin.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_sweep.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

run() {
  echo "===== RUN: $* ====="
  python train.py "$@"
}

run --n 2 --activation sin --steps 5000 --seed 0
run --n 2 --activation tanh --steps 5000 --seed 0
run --n 4 --activation sin --steps 5000 --seed 0
run --n 4 --activation tanh --steps 5000 --seed 0
