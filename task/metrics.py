"""Success rate, for watching training: an episode succeeds if the lifted cube ever comes within 5 cm of the target.

It sits among the reward terms only so Isaac Lab calls it every step; it returns 0 (it pays nothing). About every 2,000
finished episodes it writes the success rate of those episodes to:
  - TensorBoard, as Metrics/success_rate (in <run>/logs/ppo/metrics), next to skrl's own charts;
  - <run>/metrics.json, which the train model's status reads.
train.py tells it where with the ISAAC_RL_RUN_DIR environment variable.
"""

from __future__ import annotations

import json
import os

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg
from isaaclab.utils.math import combine_frame_transforms

REPORT_EVERY = 2000   # finished episodes per report
SUCCESS_M = 0.05      # success: the lifted cube within this distance of the target (also training/evaluate.py; src/run_service.py repeats it)
LIFT_M = 0.04         # lifted: the cube center above this height (training/rewards.py LIFT_HEIGHT_M is the reward's own copy)


class success_tracker(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)
        self._succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._episodes = 0
        self._successes = 0
        self._total_episodes = 0
        self._run_dir = os.environ.get("ISAAC_RL_RUN_DIR", "")
        self._writer = None

    def reset(self, env_ids: torch.Tensor | None = None):
        ids = slice(None) if env_ids is None else env_ids
        finished = self._succeeded[ids]
        if self._env.common_step_counter > 0 and finished.numel() > 0:
            self._episodes += finished.numel()
            self._successes += int(finished.sum().item())
            if self._episodes >= REPORT_EVERY:
                self._report()
        self._succeeded[ids] = False

    def _report(self):
        rate = self._successes / self._episodes
        self._total_episodes += self._episodes
        self._episodes = self._successes = 0
        if not self._run_dir:
            return
        if self._writer is None:
            from torch.utils.tensorboard import SummaryWriter
            self._writer = SummaryWriter(os.path.join(self._run_dir, "logs", "ppo", "metrics"))
        step = int(self._env.common_step_counter)
        self._writer.add_scalar("Metrics/success_rate", rate, step)
        self._writer.flush()
        with open(os.path.join(self._run_dir, "metrics.json"), "w") as f:
            json.dump({"success_rate": round(rate, 4), "episodes": self._total_episodes, "step": step}, f)

    def __call__(self, env, threshold_m: float = SUCCESS_M, lift_height_m: float = LIFT_M) -> torch.Tensor:
        robot = env.scene["robot"].data
        target, _ = combine_frame_transforms(robot.root_pos_w.torch, robot.root_quat_w.torch,
                                             env.command_manager.get_command("target")[:, :3])
        cube = env.scene["cube"].data.root_pos_w.torch
        self._succeeded |= (cube[:, 2] > lift_height_m) & (torch.linalg.norm(target - cube, dim=1) < threshold_m)
        return torch.zeros(env.num_envs, device=env.device)
