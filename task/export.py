"""Export a trained skrl agent as one TorchScript file the run model loads with `torch.jit.load`.

policy.pt = the observation normaliser skrl learned (RunningStandardScaler: mean, variance, clipped to +-5) followed by
the actor network's mean output (no noise: when the policy is played, it takes its most likely action). Input: 36
observations (docs/TASK.md); output: 8 actions. This export is this repo's own step, not an Isaac Lab or skrl tool.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Policy(nn.Module):
    def __init__(self, checkpoint: dict):
        super().__init__()
        weights = checkpoint["policy"]
        hidden = sorted((k[:-len(".weight")] for k in weights if k.startswith("net_container.") and k.endswith(".weight")),
                        key=lambda k: int(k.split(".")[1]))
        layers: list[nn.Module] = []
        for name in hidden + ["policy_layer"]:
            w, b = weights[name + ".weight"], weights[name + ".bias"]
            linear = nn.Linear(w.shape[1], w.shape[0])
            linear.weight.data.copy_(w)
            linear.bias.data.copy_(b)
            layers += [linear, nn.ELU()]
        self.net = nn.Sequential(*layers[:-1])            # no activation after the output layer
        scaler = checkpoint["observation_preprocessor"]
        self.register_buffer("obs_mean", scaler["running_mean"].float().clone())
        self.register_buffer("obs_var", scaler["running_variance"].float().clone())

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((observation - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -5.0, 5.0)
        return self.net(x)


def export(checkpoint_path: str, out_path: str) -> str:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    policy = torch.jit.script(Policy(checkpoint).eval())
    policy.save(out_path)
    return out_path
