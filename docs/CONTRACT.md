# What the training task and the cell must agree on

The policy is trained in `task/env_cfg.py` (Isaac Lab) and played in the cell from `config/machine-sandbox.json`
(`viam-labs:isaac-sim`). If any row below stops matching, a policy that works in training can fail in the cell.
`tests/test_contract.py` checks the rows that are plain numbers in the repo's files.

| What | Training (task/, training/) | Cell (config/, src/obs.py) |
|---|---|---|
| Robot | the same USD as the cell: `Assets/Isaac/5.0/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd`, with Isaac Lab's `FRANKA_PANDA_CFG` start pose and actuators | `viam-labs:isaac-sim:arm`, `asset: "franka"` (that USD, Isaac Sim 5.0) |
| Joint order | panda_joint1-7, panda_finger_joint1-2 | the arm's 9 joints in the same order (no `joint_names`, so the fingers are included) |
| Base position | robot root at the env origin | the arm at the world origin (no `position` attribute) |
| Start pose | 0, -0.569, 0, -2.810, 0, 3.037, 0.741 rad; fingers 0.04 m | the asset's initial pose, measured: 0, -0.5688, 0, -2.811, 0, 3.037, 0.741 rad (`obs.START_POSE`) |
| Joint units | rad; fingers m | GetJointPositions: degrees; fingers **mm**. `set_joint_targets_radians`: rad and m |
| Drive gains | stiffness 80, damping 4 (arm); 2,000 / 100 (fingers) | `drive_stiffness` / `drive_damping` set to the same values |
| Joint speed | targets jump to the new value at once; the USD's velocity limits | `max_joint_deg_s: 3600`, so latched targets also jump (a lower limit makes the cell lag the policy: at 180 the trained policy scored 0/20 in the cell, at 3600 16/20) |
| Control rate | physics 100 Hz, decimation 5 → 20 Hz | the run model steps every 0.05 s |
| Joint velocities | finite difference over 0.05 s (`task/observations.py`) | finite difference over 0.05 s (`src/obs.py`) |
| Cube | 4 cm, 50 g, friction 1.0, starts at x 0.4-0.6, y ±0.25 m, z 0.02 | prop `cube`: size 0.04, mass 0.05, friction 1.0; the run model places it in the same range |
| Cube position | cube root in the robot base frame | `get_prop_pose` position (world frame = base frame) |
| Target | x 0.4-0.6, y ±0.25, z 0.25-0.5 m, orientation identity = (0,0,0,1) in Isaac Lab 3.0's (x, y, z, w) order | the run model draws the same ranges |
| Episode | 5 s = 100 steps | 100 steps |
| Floor | ground plane at z = 0 | the world's default ground at z = 0 |
| Effort limits | 87 N·m (joints 1-4), 12 N·m (5-7), 200 N (fingers) | the module's asset defaults (not set in the config) |
