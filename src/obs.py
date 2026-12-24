"""The policy's 36 inputs, built from what the simulated cell reports through Viam APIs. Shared by the run model
(src/run_service.py) and examples/run_policy.py, so the two can't drift apart.

The order and meaning match the training environment (task/env_cfg.py, ObservationsCfg); docs/CONTRACT.md lists both sides.
"""

from __future__ import annotations

import math

# The Franka's start pose (Isaac Lab's FRANKA_PANDA_CFG, the same as the cell's initial pose): 7 arm joints in radians,
# then the two fingers in metres (0.04 = open).
START_POSE = [0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741, 0.04, 0.04]
STEP_S = 0.05                 # the policy acts 20 times a second
ACTION_SCALE = 0.5            # arm actions are offsets from START_POSE, times this (task/env_cfg.py ActionsCfg)
FINGER_OPEN_M, FINGER_CLOSED_M = 0.04, 0.0


def joints_from_cell(values: list[float]) -> list[float]:
    """The cell's arm reports 9 values: 7 arm joints in degrees, then the 2 finger joints in millimetres.
    Returns them in the training units: radians, then metres."""
    return [math.radians(v) for v in values[:7]] + [v / 1000.0 for v in values[7:9]]


class Observation:
    """Builds one observation per policy step. Keeps the previous joint positions (for velocities) and the previous action."""

    def __init__(self):
        self.previous_joints: list[float] | None = None
        self.last_action = [0.0] * 8

    def build(self, joints: list[float], cube_position: list[float], target_position: list[float]) -> list[float]:
        """joints: 9 values in training units (joints_from_cell). cube_position and target_position: x, y, z in metres in
        the robot base frame (the cell's arm sits at the world origin, so the world frame is the base frame)."""
        previous = self.previous_joints if self.previous_joints is not None else joints
        joint_pos = [q - q0 for q, q0 in zip(joints, START_POSE)]                    # 9
        joint_vel = [(q - p) / STEP_S for q, p in zip(joints, previous)]             # 9: finite difference, as in training
        target = list(target_position) + [0.0, 0.0, 0.0, 1.0]                        # 7: position + identity orientation (x, y, z, w: Isaac Lab 3.0 order)
        self.previous_joints = list(joints)
        return joint_pos + joint_vel + list(cube_position) + target + list(self.last_action)   # 36


def targets_from_action(action: list[float]) -> list[float]:
    """The 8 policy outputs as the cell's 9 joint targets (radians, metres): 7 arm offsets from the start pose, and the
    gripper (a negative value closes it, as in Isaac Lab's binary gripper action)."""
    arm = [q0 + ACTION_SCALE * a for q0, a in zip(START_POSE[:7], action[:7])]
    finger = FINGER_CLOSED_M if action[7] < 0 else FINGER_OPEN_M
    return arm + [finger, finger]
