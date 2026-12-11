#!/usr/bin/env python
"""Print the SLAI training environment (safe, read-only).

Run in the debug pool:
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate myenv
    python check_env.py

Or submit it as a one-off training job to see the scheduler-assigned devices.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys

# Avoid auto-loading a broken system torch_npu; torch_npu is imported
# explicitly below.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")


def run(cmd: list[str], timeout: int = 15) -> str:
    if shutil.which(cmd[0]) is None:
        return f"<{cmd[0]} not found>"
    try:
        out = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        text = (out.stdout + out.stderr).strip()
        return text if text else f"<{cmd[0]} returned no output>"
    except Exception as exc:
        return f"<{cmd[0]} failed: {exc}>"


def main() -> None:
    info = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "ASCEND_RT_VISIBLE_DEVICES": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "CONDA_DEFAULT_ENV": os.environ.get("CONDA_DEFAULT_ENV"),
    }

    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["torch_cuda_device_count"] = torch.cuda.device_count()
            info["torch_cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        info["torch"] = f"<import failed: {exc}>"

    try:
        import torch_npu

        info["torch_npu"] = getattr(torch_npu, "__version__", "unknown")
        try:
            import torch as _torch

            info["torch_npu_available"] = _torch.npu.is_available()
            info["torch_npu_device_count"] = _torch.npu.device_count()
        except Exception as exc:
            info["torch_npu_available"] = f"<check failed: {exc}>"
    except Exception as exc:
        info["torch_npu"] = f"<import failed: {exc}>"

    info["npu_smi"] = run(["npu-smi", "info"])
    info["nvidia_smi"] = run(["nvidia-smi"])

    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
