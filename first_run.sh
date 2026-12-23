#!/bin/bash
# Runs once when viam-server first installs this module. It needs an Isaac Sim Python with Isaac Lab 3.0 and skrl 2.1:
# the Viam simulation sandbox has one at /isaac-sim/python.sh. On your own GPU machine, install the same versions and set
# ISAAC_PYTHON in the module's environment variables (see README, "Train on your own GPU": untested in this version).
set -euo pipefail
ISAAC_PYTHON="${ISAAC_PYTHON:-/isaac-sim/python.sh}"
DATA="${VIAM_MODULE_DATA:?viam-server sets VIAM_MODULE_DATA}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH="/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ ! -x "$ISAAC_PYTHON" ]; then
  echo "isaac-rl: no Isaac Sim Python at $ISAAC_PYTHON. On the Viam simulation sandbox it is /isaac-sim/python.sh; on your own machine set ISAAC_PYTHON in the module's env." >&2
  exit 1
fi
# Check the versions this repo is written for (the sandbox's): Isaac Lab 3.0 (package isaaclab 6.x) and skrl 2.1.
"$ISAAC_PYTHON" - <<'PY'
import importlib.metadata as m, sys
problems = []
for package, prefix in (("isaaclab", "6."), ("skrl", "2.1")):
    try:
        version = m.version(package)
    except m.PackageNotFoundError:
        version = "missing"
    if not version.startswith(prefix):
        problems.append(f"{package} {version} (want {prefix}x)")
if problems:
    sys.exit("isaac-rl: this Isaac Python has " + ", ".join(problems) + "; the task is written for Isaac Lab 3.0 + skrl 2.1")
print("isaac-rl: Isaac Lab", m.version("isaaclab"), "skrl", m.version("skrl"))
PY
# The module process's packages (the Viam SDK), kept apart from the Isaac Python's own site-packages.
"$ISAAC_PYTHON" -m pip install --quiet --target "$DATA/pydeps" -r "$HERE/requirements.txt"
echo "isaac-rl: ready"
