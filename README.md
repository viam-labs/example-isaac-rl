# example-isaac-rl

Train a reinforcement-learning policy in [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) and run it on a simulated
Viam arm. A Franka Panda arm learns to pick up a cube and lift it to a target point. Training and playing the policy are
two models of one Viam module:

| Model | What it does |
|---|---|
| `<your-namespace>:isaac-rl:train` | Starts a training run (Isaac Lab + [skrl](https://skrl.readthedocs.io) PPO, headless, 2,048 copies of the task at once), reports its progress, stops it. The trained policy is saved as `policy.pt`. |
| `<your-namespace>:isaac-rl:run` | Plays a policy on the simulated cell, 20 steps a second, through ordinary Viam APIs: it reads the arm's joints and the cube's pose and sends the arm joint targets. |

The cell itself (the world, the arm, the cube, a camera) comes from the public
[`viam-labs:isaac-sim`](https://app.viam.com/module/viam-labs/isaac-sim) module. The repo ships complete, working rewards
and training settings and a small pretrained policy, so you can play a policy before you train anything.

**What to expect:** a trained policy succeeds in about 99% of episodes in the training environment and in roughly 80%
in the cell (the pretrained policy: 16 of 20 and 7 of 10 in two tests). The cell is a separate simulation with its own
timing, so it is a little harder than training.

Training runs in the **Viam simulation sandbox** (Simulate in the Viam app), which provides the GPU and has Isaac Lab
installed. Training on your own NVIDIA GPU is possible but untested in this version (see the end).

## What's in the repo

| Path | What it is |
|---|---|
| `training/rewards.py` | **The rewards**: reach the cube, lift it, bring it to the target, move smoothly. The file to edit. |
| `training/train.py`, `training/skrl_ppo_cfg.yaml` | The training script and the PPO settings. `training/evaluate.py` scores a policy in the training environment. |
| `task/` | The task: the scene, the 36 observations, the 8 actions, episode resets (`env_cfg.py`); the success metric (`metrics.py`); the policy export (`export.py`). |
| `src/` | The module: the train and run models, and `obs.py`, which builds the policy's inputs from the cell. |
| `policies/pretrained.pt` | A policy trained with these files. |
| `examples/run_policy.py` | The run model's loop as a script you can run from your own computer. |
| `config/` | Machine configs for the sandbox and for your own machine. |
| `tools/setup.py` | Writes your organization's namespace into `meta.json` and `config/*.json`. |
| `docs/` | The task (`TASK.md`), what the training task and the cell must agree on (`CONTRACT.md`), the DoCommands (`COMMANDS.md`). |

## Set up and play the pretrained policy

You need the [viam CLI](https://docs.viam.com/dev/tools/cli/), Python 3.10 or newer, and a Viam organization. The
module's name is `<namespace>:isaac-rl`: set a public namespace in the organization's settings in the Viam app, or pass
`--use-org-id` in step 4 to use the organization's id instead.

1. Log in: `viam login`.
2. Clone the repo: `git clone https://github.com/viam-labs/example-isaac-rl && cd example-isaac-rl`.
3. Make a virtual environment for the offline tests: `python3 -m venv .venv && . .venv/bin/activate && pip install pytest`,
   then `python -m pytest tests`.
4. Write your namespace into the module: `python tools/setup.py --org <your organization id>` (add `--url <your repo>` if
   you keep your copy in your own repository). Without `--org` it lists your organizations and their ids. It changes only
   `meta.json` and `config/*.json`, and is safe to run again.
5. Register the module in your organization (it stays private): run the `viam module create ...` command setup.py printed.
6. In [app.viam.com](https://app.viam.com), create a machine.
7. **Create the machine's API key now**, before you start the simulation: CONNECT tab → API keys, or
   `viam machines api-key create --machine-id <machine id>`. Creating a key changes the machine's configuration, which
   restarts the simulated cell and resets it, so do it first.
8. On the machine's CONFIGURE tab, switch to JSON and paste `config/machine-sandbox.json`. Save.
9. Start the simulation: in the blue banner, click **Simulate**, then **Start simulation**. The cell takes a few minutes
   to start the first time.
10. From the repo root, add the module to the machine: `viam module reload --part-id <part id>` (the part id is on the
    machine's page). This builds the module from your folder and installs it on the machine only; nothing is published.
11. Play the pretrained policy: send the `run` service the DoCommand `{"command": "run", "episodes": 3}` (CONTROL tab,
    the `run` service's DoCommand), then `{"command": "status"}` to see each episode and the success rate. To do the same
    from your own computer, use the example script, which needs `pip install viam-sdk "torch<2.16"` (2.16 removed TorchScript, which loads the policy) and the machine's address
    and API key: see the top of `examples/run_policy.py`.

## Train your own policy

1. Optionally change `training/rewards.py` or `training/skrl_ppo_cfg.yaml`, then reload: `viam module reload --part-id <part id>`.
   A reload never starts a run.
2. Start a run with the `train` service's DoCommand: `{"command": "train"}`. It answers with the run's name.
3. Watch it: `{"command": "status"}` gives the phase, the step, the time left and, once episodes finish, the success rate.
   A run (12,000 steps of 2,048 environments) takes about 35-40 minutes on the sandbox's GPU; the first run on a new machine
   also downloads the robot model (a few minutes in the `starting` phase). The success rate climbs above 95% by about 8,000 steps.
   `{"command": "stop"}` stops it early (a stopped run has no `policy.pt`); `{"command": "runs"}` lists your runs.
4. When the status says `"phase": "done"`, play it: `{"command": "run", "episodes": 5, "policy": "<run name>"}` on the `run` service.

Training files are copied when a run starts, so editing and reloading during a run doesn't change it.

**Training curves**: the `train` status includes `run_dir`, the run's folder on the machine. Copy its `logs` folder to
your computer and open it in TensorBoard:

```sh
viam machines part cp --part <part id> -r machine:<run_dir>/logs ./my-run
pip install tensorboard && tensorboard --logdir ./my-run
```

`Metrics/success_rate` is the share of episodes in which the lifted cube came within 5 cm of the target.

## Keeping the sandbox running

The sandbox stops itself about an hour after the arm last moved, and it only counts arm moves made with
MoveToJointPositions. Training doesn't move the arm (it runs in its own process), and a policy moves it with streamed joint
targets, which don't count either. So:

- while a run trains, the train model swings the arm's wrist for about 30 s every 10 minutes (the `keepalive` setting in
  the sandbox config);
- when you play a policy and more than 10 minutes have passed since the last such swing, the run model swings the wrist
  before the next episode. It does this on your own machine too (only the train model's keepalive is sandbox-only).

To end a session, click **Stop sim** on the machine's page. **Stopping the simulation deletes your runs**: the machine's
files, including the module's data folder, are not kept. Before you stop, copy what you want to keep (the `run_dir` from
the `train` status):

```sh
viam machines part cp --part <part id> machine:<run_dir>/policy.pt ./my-policy.pt
```

To play it in a later session, copy it back (`viam machines part cp --part <part id> ./my-policy.pt machine:/root/my-policy.pt`)
and send the `run` service `{"command": "run", "policy": "/root/my-policy.pt"}`.

## Change the task or the robot

Everything the training task and the cell must agree on is listed in `docs/CONTRACT.md`. When you change the task, the
cube, the robot or the observations, go through these files:

| File | What to change |
|---|---|
| `task/env_cfg.py` | The scene (robot USD, cube, floor), actions, observations, commands (target ranges), resets, episode length, rates. |
| `training/rewards.py` | The rewards, including `LIFT_HEIGHT_M`. |
| `task/metrics.py` | `SUCCESS_M` and `LIFT_M` (the success definition, also used by `training/evaluate.py`). |
| `src/obs.py` | `START_POSE`, the observation order, units and conversion, `ACTION_SCALE`, the gripper mapping. |
| `src/run_service.py` | Episode length, cube start and target ranges, `SUCCESS_M`/`LIFT_M` (its own copy). |
| `examples/run_policy.py` | Its copies of `src/run_service.py`'s values: episode length, cube start and target ranges, `SUCCESS_M`/`LIFT_M`. |
| `config/*.json` | The cell: the arm asset, drive gains, `max_joint_deg_s`, the cube prop, the world's physics settings. |
| `src/train_service.py` | The run name prefix (`lift-`). |
| `task/export.py` | Only if you change the network or the observation normaliser in `skrl_ppo_cfg.yaml`. |
| `tests/test_contract.py` | The checks of the values above. |

## Publish your own version

When you want to share your module, build and upload it from your namespace:

```sh
make module.tar.gz
viam module upload --version 0.0.1 --platform linux/amd64 --upload module.tar.gz
```

It stays private unless you change `visibility` in `meta.json`.

## Train on your own GPU (untested in this version)

The module is written for the sandbox's versions: Isaac Sim 6.0.1-rc.7, Isaac Lab 3.0 (Python package `isaaclab` 6.1),
skrl 2.1.0, PyTorch 2.10. To train on your own machine you need the same versions:

- Ubuntu 22.04 or 24.04 and an NVIDIA RTX GPU. On the sandbox a training run plus the cell used 4.9 GB of GPU memory
  with 2,048 environments; other GPU sizes are untested.
- Isaac Sim and Isaac Lab installed at those versions (a 10 GB+ download). Installing Isaac Sim asks you to accept
  NVIDIA's EULA: read it and accept it yourself, as its installer asks.
- viam-server installed and the machine online.

Before you paste `config/machine-local.json`, know what it starts: the `viam-labs:isaac-sim` module (the cell) installs
its own Isaac Sim on first start, accepts NVIDIA's EULA for it through an environment variable, and may install an NVIDIA
driver (580 branch), after which you reboot. See that module's documentation.

Then, **before** `viam module reload`, tell this module where your Isaac Python is, or its first start stops with an
error: in the machine's JSON, add the module entry yourself with an `env` and reload into it:

```json
{"type": "registry", "name": "<namespace>_isaac-rl", "module_id": "<namespace>:isaac-rl", "version": "latest-with-prerelease",
 "env": {"ISAAC_PYTHON": "<your Isaac Sim folder>/python.sh"}}
```

and set the same path as the train service's `isaac_python` in `config/machine-local.json`. The local config has no
keepalive (only the sandbox stops when idle).

## License

Apache-2.0 (`LICENSE`). The task's structure follows Isaac Lab's Lift task (BSD-3-Clause); see `NOTICE`.
