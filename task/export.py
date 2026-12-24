"""Export a trained skrl agent as one TorchScript file the run model loads with `torch.jit.load`.

policy.pt = the observation normaliser skrl learned (RunningStandardScaler: mean, variance, clipped to +-5) followed by
the actor network's mean output (no noise: when the policy is played, it takes its most likely action). Input: 36
observations (docs/TASK.md); output: 8 actions. This export is this repo's own step, not an Isaac Lab or skrl tool.

What it supports (`check_agent_cfg` checks this when a run starts, so a run doesn't train for nothing): skrl's shared
GaussianMixin policy with one MLP (`network: [{layers: [...], activations: <one of ACTIVATIONS>}]`) and
`observation_preprocessor: RunningStandardScaler`. Change the export too if you change those in skrl_ppo_cfg.yaml.

TorchScript keeps debug records (`*.debug_pkl`) holding the file paths of the code it compiled, including the training
machine's Python install. `strip_debug_info` removes them after saving (torch.jit.load doesn't need them), and the Policy
code is compiled under the neutral name `isaac_rl_policy.py`, so a policy.pt carries no path from the machine that trained it.
"""

from __future__ import annotations

import linecache
import os
import textwrap
import zipfile

import torch
import torch.nn as nn

ACTIVATIONS = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh, "leaky_relu": nn.LeakyReLU, "selu": nn.SELU}
NEUTRAL_FILE = "isaac_rl_policy.py"

_POLICY_SOURCE = textwrap.dedent('''
    import torch
    import torch.nn as nn


    class Policy(nn.Module):
        def __init__(self, layers: list, obs_mean: torch.Tensor, obs_var: torch.Tensor):
            super().__init__()
            self.net = nn.Sequential(*layers)
            self.register_buffer("obs_mean", obs_mean)
            self.register_buffer("obs_var", obs_var)

        def forward(self, observation: torch.Tensor) -> torch.Tensor:
            x = torch.clamp((observation - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -5.0, 5.0)
            return self.net(x)
''')


def _policy_class():
    # Compile the class from source under a neutral file name; linecache lets TorchScript read that source back.
    linecache.cache[NEUTRAL_FILE] = (len(_POLICY_SOURCE), None, _POLICY_SOURCE.splitlines(True), NEUTRAL_FILE)
    namespace: dict = {"__name__": "isaac_rl_policy"}
    exec(compile(_POLICY_SOURCE, NEUTRAL_FILE, "exec"), namespace)
    return namespace["Policy"]


def check_agent_cfg(agent_cfg: dict) -> str:
    """Stop early (before training) if skrl_ppo_cfg.yaml asks for something export() can't write. Returns the activation."""
    networks = agent_cfg["models"]["policy"].get("network") or []
    if agent_cfg["models"].get("separate", False) or len(networks) != 1:
        raise ValueError("task/export.py supports one shared MLP (models.separate: False, one network); change the export too")
    activation = str(networks[0].get("activations", "elu")).lower()
    if activation not in ACTIVATIONS:
        raise ValueError(f"task/export.py supports activations {sorted(ACTIVATIONS)}, not {activation!r}")
    if agent_cfg["agent"].get("observation_preprocessor") != "RunningStandardScaler":
        raise ValueError("task/export.py needs agent.observation_preprocessor: RunningStandardScaler")
    return activation


def strip_debug_info(path: str) -> str:
    """Rewrite the TorchScript zip without its *.debug_pkl entries (source paths and line numbers, used only for error
    messages)."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as dst:
        for item in src.infolist():
            if not item.filename.endswith(".debug_pkl"):
                dst.writestr(item, src.read(item.filename))
    os.replace(tmp, path)
    return path


def export(checkpoint_path: str, out_path: str, activation: str = "elu") -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    weights = checkpoint["policy"]
    hidden = sorted((k[:-len(".weight")] for k in weights if k.startswith("net_container.") and k.endswith(".weight")),
                    key=lambda k: int(k.split(".")[1]))
    layers: list[nn.Module] = []
    for name in hidden + ["policy_layer"]:
        w, b = weights[name + ".weight"], weights[name + ".bias"]
        linear = nn.Linear(w.shape[1], w.shape[0])
        linear.weight.data.copy_(w)
        linear.bias.data.copy_(b)
        layers += [linear, ACTIVATIONS[activation]()]
    scaler = checkpoint["observation_preprocessor"]
    policy = _policy_class()(layers[:-1], scaler["running_mean"].float().clone(), scaler["running_variance"].float().clone())
    torch.jit.script(policy.eval()).save(out_path)
    return strip_debug_info(out_path)
