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

# CANN's set_env.sh references LD_LIBRARY_PATH directly, so do not use
# `set -u` here.
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"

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
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 || true

echo "=== install torch_npu 2.8.0 + importlib_metadata ==="
python -m pip install --user \
  "$PROJECT/wheels/zipp-3.21.0-py3-none-any.whl" \
  "$PROJECT/wheels/importlib_metadata-8.7.0-py3-none-any.whl" \
  "$WHEEL"

echo "=== CANN environment ==="
source /usr/local/Ascend/ascend-toolkit/set_env.sh
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"
find /usr/local/Ascend -name "libhccl.so" 2>/dev/null | head -5

echo "=== python deps ==="
python - <<'PY'
for name in ["numpy", "packaging", "psutil", "decorator", "attrs", "yaml", "google.protobuf"]:
    try:
        __import__(name)
        print(name, "ok")
    except Exception as exc:
        print(name, "missing:", type(exc).__name__, exc)
PY

echo "=== verify ==="
python - <<'PY'
import os

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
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
