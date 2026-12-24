"""What the two models share in the one module process: where runs live, and whether the run model is playing a policy
(the train model's keep-alive pauses then, so it doesn't move the arm under the policy)."""

import os
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("VIAM_MODULE_DATA") or os.path.join(REPO, ".module-data")
RUNS = os.path.join(DATA, "runs")
PRETRAINED = os.path.join(REPO, "policies", "pretrained.pt")

playing = {"active": False}
# When the arm last moved in a way the sandbox's idle check can see (MoveToJointPositions; src/keepalive.py), shared by
# both models and kept across `run` calls, so many short runs over an hour still keep the sandbox up.
last_visible_motion = {"t": time.monotonic()}


def policy_path(name: str) -> str:
    """`pretrained`, a run name (its policy.pt), or a path to a .pt file."""
    if name in ("", "pretrained"):
        return PRETRAINED
    if name.endswith(".pt"):
        return name
    return os.path.join(RUNS, name, "policy.pt")
