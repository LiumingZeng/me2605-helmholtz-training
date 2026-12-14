#!/bin/bash
# Resolve a working Python + Ascend environment on any node.
#
# Some nodes' default `python` does not see the user-site packages under
# /mnt/model/NN_Training/260010268/.local, so `import torch` fails. Source
# this file and use "$PY" instead of `python`.
#
#   source ./env.sh || exit 1

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh

USER_SITE=/mnt/model/NN_Training/260010268/.local/lib/python3.9/site-packages
if [ -d "$USER_SITE" ]; then
  case ":${PYTHONPATH:-}:" in
    *":$USER_SITE:"*) ;;
    *) export PYTHONPATH="$USER_SITE${PYTHONPATH:+:$PYTHONPATH}" ;;
  esac
fi

PY=""
for c in python3.9 /usr/bin/python3.9 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import torch" >/dev/null 2>&1; then
    PY="$c"
    break
  fi
done

if [ -z "$PY" ]; then
  echo "[env] ERROR: no interpreter can import torch on $(hostname)"
  echo "[env] user site: $USER_SITE"
  for c in python3.9 python3 python; do
    if command -v "$c" >/dev/null 2>&1; then
      echo "[env] $c -> $($c -V 2>&1) at $(command -v $c)"
    fi
  done
  return 1 2>/dev/null || exit 1
fi

echo "[env] using $PY ($("$PY" -V 2>&1)) on $(hostname)"
"$PY" - <<'EOF' 2>/dev/null
try:
    import torch, torch_npu
    print("[env] torch", torch.__version__, "torch_npu", torch_npu.__version__,
          "npu_available", torch.npu.is_available())
except Exception as exc:
    print("[env] torch_npu not usable:", exc)
EOF
