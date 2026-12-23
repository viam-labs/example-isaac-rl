#!/bin/bash
# The module process: the machine's Isaac Python (for torch), plus the Viam SDK first_run.sh installed.
ISAAC_PYTHON="${ISAAC_PYTHON:-/isaac-sim/python.sh}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH="/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="${VIAM_MODULE_DATA}/pydeps:$HERE/src"
exec "$ISAAC_PYTHON" "$HERE/src/main.py" "$@"
