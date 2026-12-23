# The task

A Franka Panda arm stands at the world origin on a flat floor. A 4 cm, 50 g cube starts on the floor 0.4-0.6 m in front
of it (x) and up to 0.25 m to either side (y). Each episode a target point is drawn in the air in front of the arm
(x 0.4-0.6 m, y -0.25-0.25 m, z 0.25-0.5 m). In 5 s (100 policy steps at 20 Hz) the policy should pick the cube up and
hold it at the target. An episode **succeeds** if the lifted cube (center above 4 cm) comes within 5 cm of the target.

## Observations (36 numbers, in this order)

| # | Name | Count | Units | How the run model gets it from the cell |
|---|---|---|---|---|
| 1-9 | joint positions minus the start pose | 9 | rad (7 arm), m (2 fingers) | arm GetJointPositions (degrees, mm), converted |
| 10-18 | joint velocities | 9 | rad/s, m/s | (positions now - positions one step ago) / 0.05 s |
| 19-21 | cube position, robot base frame | 3 | m | sim-world DoCommand `get_prop_pose` (world frame = base frame) |
| 22-28 | target position + orientation (x, y, z, w: Isaac Lab 3.0 order) | 7 | m | the run model draws it; the orientation is always identity, (0, 0, 0, 1) |
| 29-36 | the previous action | 8 | - | the run model remembers it |

The start pose: joints 1-7 = 0, -0.569, 0, -2.810, 0, 3.037, 0.741 rad; fingers 0.04 m (open).

## Actions (8 numbers)

| # | Meaning |
|---|---|
| 1-7 | arm joint targets: start pose + 0.5 x action (rad) |
| 8 | gripper: negative closes the fingers (0 m), zero or positive opens them (0.04 m) |

## Rewards (training/rewards.py)

| Term | Weight | Pays |
|---|---|---|
| `reach` | 1 | 1 - tanh(fingertip-to-cube distance / 0.1 m) |
| `lift` | 15 | 1 while the cube is above 4 cm |
| `goal` | 16 | while lifted: 1 - tanh(cube-to-target distance / 0.3 m) |
| `goal_fine` | 5 | while lifted: 1 - tanh(cube-to-target distance / 0.05 m) |
| `action_rate` | -1e-4, growing to -0.1 | the squared change of the action |
| `joint_vel` | -1e-4, growing to -0.1 | the squared joint velocities |

The two penalties grow after 10,000 policy steps (task/env_cfg.py, CurriculumCfg), so the policy first learns the task,
then learns to move smoothly.

## The policy file

`policy.pt` is TorchScript: the observation normaliser skrl learned (mean and variance, clipped to +-5), then the actor
network (36 → 256 → 128 → 64 → 8, ELU) without noise. `torch.jit.load("policy.pt")(observations)` returns the 8 actions.
It is made by `task/export.py` at the end of training; it is this repo's export, not an Isaac Lab or skrl file format.
