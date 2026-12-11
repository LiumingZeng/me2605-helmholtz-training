#!/bin/bash
# Natural-gradient fine-tuning of the best n=2 recipe checkpoint.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ngd.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

python ngd_finetune.py \
  --checkpoint runs/n2_sin_lr5e-3_cos_seed2/model.pt \
  --steps 30 \
  --batch 400 \
  --lr 1.0 \
  --damping 1e-3 \
  --out runs/n2_sin_lr5e-3_cos_seed2_ngd
