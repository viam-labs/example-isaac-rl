"""The rewards: what the policy is paid for, every step, in every copy of the environment.

This file is complete and trains a working policy as it is. Change a weight, a distance scale or a function, reload the
module (`viam module reload`), and start a new run to see what changes. Each function gets `env` (all the environments at
once) and returns one number per environment, as a torch tensor.

    reach        - get the fingertips close to the cube         (fingertips_to_cube)
    lift         - get the cube off the ground                 (cube_lifted)
    goal         - once lifted, bring the cube to the target   (cube_to_target)
    action_rate  - small penalty for jerky actions
    joint_vel    - small penalty for fast joints
"""

from __future__ import annotations

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import combine_frame_transforms

LIFT_HEIGHT_M = 0.04    # the cube counts as lifted once its center is this high above the ground (it rests at 0.02)


def fingertips_to_cube(env, std: float) -> torch.Tensor:
    """1.0 with the fingertips at the cube, falling toward 0 as they move away (std sets how fast, in metres)."""
    cube = env.scene["cube"].data.root_pos_w.torch
    fingertips = env.scene["ee_frame"].data.target_pos_w.torch[..., 0, :]
    distance = torch.linalg.norm(cube - fingertips, dim=1)
    return 1.0 - torch.tanh(distance / std)


def cube_lifted(env) -> torch.Tensor:
    """1.0 while the cube is above LIFT_HEIGHT_M, else 0.0."""
    return torch.where(env.scene["cube"].data.root_pos_w.torch[:, 2] > LIFT_HEIGHT_M, 1.0, 0.0)


def cube_to_target(env, std: float) -> torch.Tensor:
    """While the cube is lifted: 1.0 with the cube at the target, falling toward 0 with distance. 0.0 when not lifted."""
    robot = env.scene["robot"].data
    target_in_robot_frame = env.command_manager.get_command("target")[:, :3]
    target, _ = combine_frame_transforms(robot.root_pos_w.torch, robot.root_quat_w.torch, target_in_robot_frame)
    cube = env.scene["cube"].data.root_pos_w.torch
    distance = torch.linalg.norm(target - cube, dim=1)
    lifted = cube[:, 2] > LIFT_HEIGHT_M
    return lifted.float() * (1.0 - torch.tanh(distance / std))


@configclass
class RewardsCfg:
    """Each term: the function, its arguments, and its weight (how much it counts)."""

    reach = RewTerm(func=fingertips_to_cube, params={"std": 0.1}, weight=1.0)
    lift = RewTerm(func=cube_lifted, weight=15.0)
    goal = RewTerm(func=cube_to_target, params={"std": 0.3}, weight=16.0)
    goal_fine = RewTerm(func=cube_to_target, params={"std": 0.05}, weight=5.0)       # the same, paid only very close to the target
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)            # grows during training (task/env_cfg.py curriculum)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot")})
