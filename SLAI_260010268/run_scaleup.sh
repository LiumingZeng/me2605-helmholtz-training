#!/bin/bash
# Scale-up: n=8 (6,400 collocation points), width 256, depth 4, 10k steps.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_scaleup.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

run() {
  echo "===== RUN: $* ====="
  python train.py "$@"
}

run --n 8 --activation sin --width 256 --depth 4 --steps 10000 --seed 0
run --n 8 --activation tanh --width 256 --depth 4 --steps 10000 --seed 0
