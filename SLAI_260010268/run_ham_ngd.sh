#!/bin/bash
# Natural-gradient polish starting from the faithful Hammersley recipe seed 2.
#
# Submit as a training job with:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash run_ham_ngd.sh

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /mnt/model/NN_Training/260010268/SLAI_260010268

python ngd_finetune.py \
  --checkpoint runs/n2_sin_ham_cos_seed2/model.pt \
  --steps 30 \
  --batch 400 \
  --lr 1.0 \
  --damping 1e-3 \
  --out runs/n2_sin_ham_cos_seed2_ngd
