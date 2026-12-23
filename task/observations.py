"""The task's observation helpers that Isaac Lab's mdp module doesn't provide.

Each one matches what the `run` model can read from the simulated cell through Viam APIs (see docs/CONTRACT.md):
the cell gives joint positions but no joint velocities, so velocities are a finite difference here too.
"""

from __future__ import annotations

import torch

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms


class joint_vel_from_positions(ManagerTermBase):
    """Joint velocities as (position now - position one policy step ago) / step time, per joint (rad/s; m/s for the
    fingers). The physics engine's own velocities are not used: the cell's arm API has no velocity reading, and the run
    model computes this same difference from two position reads 0.05 s apart."""

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(cfg, env)
        robot = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self._previous = robot.data.joint_pos.torch.clone()

    def reset(self, env_ids: torch.Tensor | None = None):
        robot = self._env.scene["robot"]
        if env_ids is None:
            self._previous[:] = robot.data.joint_pos.torch
        else:
            self._previous[env_ids] = robot.data.joint_pos.torch[env_ids]

    def __call__(self, env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        now = env.scene[asset_cfg.name].data.joint_pos.torch
        velocity = (now - self._previous) / env.step_dt
        self._previous = now.clone()
        return velocity


def cube_position_in_robot_frame(env, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                                 cube_cfg: SceneEntityCfg = SceneEntityCfg("cube")) -> torch.Tensor:
    """The cube's center in the robot base frame (x, y, z in metres)."""
    robot = env.scene[robot_cfg.name]
    cube = env.scene[cube_cfg.name]
    position, _ = subtract_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch,
                                            cube.data.root_pos_w.torch[:, :3])
    return position
