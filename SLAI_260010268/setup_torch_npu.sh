#!/bin/bash
# One-off setup job for the SLAI cluster.
#
# The cluster uses system Python 3.9.9 + torch 2.8.0+cpu (no conda). This
# script installs the matching cp39/aarch64 torch_npu 2.8.0 wheel into the
# user site-packages, then verifies that the assigned NPU dies are visible.
#
# Submit as a training job with startup command:
#   cd /mnt/model/NN_Training/260010268/SLAI_260010268
#   bash setup_torch_npu.sh

set -u

PROJECT=/mnt/model/NN_Training/260010268/SLAI_260010268
WHEEL="$PROJECT/wheels/torch_npu-2.8.0-cp39-cp39-manylinux_2_28_aarch64.whl"

echo "=== host ==="
hostname
whoami
pwd
python -V
which python
echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset>}"
echo "ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES:-<unset>}"

echo "=== CANN ==="
ls -la /usr/local/Ascend 2>/dev/null || true
ls -la /usr/local/Ascend/ascend-toolkit 2>/dev/null || true
find /usr/local/Ascend -maxdepth 4 -name set_env.sh 2>/dev/null || true
cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg 2>/dev/null || true

echo "=== existing torch ==="
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 || true

echo "=== install torch_npu 2.8.0 ==="
python -m pip install --user "$WHEEL"

echo "=== verify ==="
python - <<'PY'
import torch
print("torch", torch.__version__)
try:
    import torch_npu
    print("torch_npu", torch_npu.__version__)
    print("npu_available", torch.npu.is_available())
    print("npu_device_count", torch.npu.device_count())
except Exception as exc:
    print("torch_npu import failed:", repr(exc))
PY
