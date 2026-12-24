# CLAUDE.md

## What this repo is
A Viam module, `<namespace>:isaac-rl`, with two models: `train` launches Isaac Lab + skrl PPO training of a Franka
cube-lift task as a separate headless process; `run` plays a trained TorchScript policy on a simulated Franka cell
through Viam APIs at 20 Hz. The cell (world, arm, cube, camera) is the public `viam-labs:isaac-sim` module. Training is
meant for the Viam simulation sandbox (Isaac Sim 6.0.1-rc.7, Isaac Lab 3.0, skrl 2.1.0, torch 2.10 preinstalled at
`/isaac-sim/python.sh`).

## Layout
- `training/` — what a user edits: `rewards.py` (reward functions + `RewardsCfg`), `train.py`, `skrl_ppo_cfg.yaml`.
- `task/` — the Isaac Lab env (`env_cfg.py`), its observation helpers, the success metric, the TorchScript export.
- `src/` — the module: `main.py` (registers both models), `train_service.py`, `run_service.py`, `obs.py` (observation
  and action conversion shared with `examples/run_policy.py`), `keepalive.py`, `state.py`.
- `policies/pretrained.pt` — a policy trained with the repo's files.
- `config/` — machine configs (sandbox, local); `tools/setup.py` — writes the namespace into `meta.json` + `config/*.json`.
- `docs/TASK.md`, `docs/CONTRACT.md`, `docs/COMMANDS.md`; `tests/`.

## Train and run
1. `python tools/setup.py --org <id>`, then the printed `viam module create`.
2. Paste `config/machine-sandbox.json`, start the simulation, `viam module reload --part-id <id>`.
3. `train` DoCommand `{"command": "train"}`, then `{"command": "status"}` until `"phase": "done"`.
4. `run` DoCommand `{"command": "run", "episodes": 5, "policy": "<run name>"}`, then `{"command": "status"}`.

## Gotchas
1. Training is a separate headless Isaac Lab process beside the cell. The cell's camera doesn't show training.
2. The observation is 36 numbers in a fixed order (docs/TASK.md). Joint velocities are a finite difference of joint
   positions over the 0.05 s step, in training and at run time, because the cell's arm API reports no velocities.
   Changing the order or meaning means retraining and changing `src/obs.py` to match.
3. Units: training uses radians and metres. The cell's arm reports the 7 arm joints in degrees and the 2 finger joints in
   millimetres (0.04 m reads 40.0); `src/obs.py` converts. `set_joint_targets_radians` takes radians and metres.
4. The sandbox stops ~1 h after the arm last moved, judged by the arm's IsMoving. Only MoveToJointPositions motion shows
   there; streamed `set_joint_targets_radians` targets and training don't. Hence `src/keepalive.py`.
5. A reload never starts a run. A run snapshots `task/` and `training/` when it starts.
6. Creating a machine API key changes the machine config and restarts the cell module (the sim resets).
7. The sandbox's Isaac Lab points at an unpublished asset folder (`Assets/Isaac/6.0`, 404). `task/env_cfg.py` names
   NVIDIA's published 5.0 asset URLs explicitly (5.0 because the cell, on Isaac Sim 5.0, loads its Franka from there and
   training must use the same robot file); keep doing that for any asset you add.
8. In Isaac Lab 3.0, asset data are warp-backed: use `.torch` (e.g. `robot.data.joint_pos.torch`). Import configclass as
   `from isaaclab.utils.configclass import configclass`.
9. A reward class attribute must not reuse the name of the function it calls (the class body would see the attribute).

## Rules
- Never run `viam module upload`, `tools/setup.py --register`, or change `visibility` in `meta.json` unless the user asks.
- `arm` (run model) and `keepalive.arm` (train model) must name a SIMULATED arm: the run model streams joint targets and
  the keepalive swings the wrist ±40°.
- Creating a machine API key resets the simulation: ask before creating one while a run trains or a policy plays.
- Never invent Viam, `viam-labs:isaac-sim`, Isaac Lab or skrl APIs, DoCommands or config attributes. Check
  `docs/COMMANDS.md` (captured from live replies), the installed package's source, or a live reply.
- Run `python -m pytest tests` before a reload.
- After changing the organization, run `tools/setup.py` again.
- Keep `docs/CONTRACT.md` true: if you change something the training task and the cell must agree on, change both sides.
