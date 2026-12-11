#!/bin/bash
# Launch train.py with the Ascend CANN environment loaded.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_train.sh --n 2 --activation sin --steps 5000 --seed 0

set -u

source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd /mnt/model/NN_Training/260010268/SLAI_260010268

echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset>}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"

python train.py "$@"
