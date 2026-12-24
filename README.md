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

Training runs in the **Viam simulation sandbox** (Simulate in the Viam app), which provides the GPU and has Isaac Lab
installed. Training on your own NVIDIA GPU is possible but untested in this version (see the end).

## What's in the repo

| Path | What it is |
|---|---|
| `training/rewards.py` | **The rewards**: reach the cube, lift it, bring it to the target, move smoothly. The file to edit. |
| `training/train.py`, `training/skrl_ppo_cfg.yaml` | The training script and the PPO settings. |
| `task/` | The task: the scene, the 36 observations, the 8 actions, episode resets (`env_cfg.py`); the policy export (`export.py`). |
| `src/` | The module: the train and run models, and `obs.py`, which builds the policy's inputs from the cell. |
| `policies/pretrained.pt` | A policy trained with these files. |
| `examples/run_policy.py` | The run model's loop as a script you can run from your own computer. |
| `config/` | Machine configs for the sandbox and for your own machine. |
| `tools/setup.py` | Writes your organization's namespace into `meta.json` and `config/*.json`. |
| `docs/` | The task (`TASK.md`), what the training task and the cell must agree on (`CONTRACT.md`), the DoCommands (`COMMANDS.md`). |

## Set up and play the pretrained policy

You need the [viam CLI](https://docs.viam.com/dev/tools/cli/), Python 3.10 or newer, and a Viam organization with a public
namespace (set it in the organization's settings in the Viam app).

1. Log in: `viam login`.
2. Clone the repo: `git clone https://github.com/viam-labs/example-isaac-rl && cd example-isaac-rl`.
3. Make a virtual environment for the tools: `python3 -m venv .venv && . .venv/bin/activate && pip install viam-sdk torch`.
4. Write your namespace into the module: `python tools/setup.py --org <your organization id>`. Without `--org` it lists
   your organizations and their ids. It changes only `meta.json` and `config/*.json`, and is safe to run again.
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
11. Play the pretrained policy. On the CONTROL tab, open the `run` service's DoCommand card and send:

    ```json
    {"command": "run", "episodes": 3}
    ```

    Then send `{"command": "status"}` to see each episode and the success rate. Or from Python:

    ```python
    from viam.robot.client import RobotClient
    from viam.services.generic import Generic

    machine = await RobotClient.at_address(ADDRESS, RobotClient.Options.with_api_key(api_key=KEY, api_key_id=KEY_ID))
    run = Generic.from_robot(machine, "run")
    print(await run.do_command({"command": "run", "episodes": 3}))
    print(await run.do_command({"command": "status"}))
    ```

## Train your own policy

1. Optionally change `training/rewards.py` or `training/skrl_ppo_cfg.yaml`, then reload: `viam module reload --part-id <part id>`.
   A reload never starts a run.
2. Start a run with the `train` service's DoCommand: `{"command": "train"}`. It answers with the run's name.
3. Watch it: `{"command": "status"}` gives the phase, the step, the time left and, once episodes finish, the success rate.
   A run (12,000 steps of 2,048 environments) takes about 35-40 minutes on the sandbox's GPU; the first run on a new machine
   also downloads the robot model (a few minutes in the `starting` phase). The success rate climbs above 95% by about 8,000 steps.
   `{"command": "stop"}` stops it early; `{"command": "runs"}` lists your runs.
4. When the status says `"phase": "done"`, play it: `{"command": "run", "episodes": 5, "policy": "<run name>"}` on the `run` service.

Training files are copied when a run starts, so editing and reloading during a run doesn't change it.

**Training curves**: the run's TensorBoard logs are on the machine at
`/root/.viam/module-data/<module folder>/runs/<run name>/logs`. Copy them to your computer and open them:

```sh
viam machines part cp --part <part id> -r machine:<that path> ./my-run
pip install tensorboard && tensorboard --logdir ./my-run
```

`Metrics/success_rate` is the share of episodes in which the lifted cube came within 5 cm of the target.

## Keeping the sandbox running

The sandbox stops itself about an hour after the arm last moved. Training doesn't move the arm (it runs in its own
process), so while a run trains, the train model swings the arm's wrist for about 30 s every 10 minutes (the
`keepalive` setting in the sandbox config). Playing a policy keeps the sandbox running too: each episode starts by
moving the arm back to its start pose. To end a session, click **Stop sim** on the machine's page.

## Publish your own version

When you want to share your module, upload it from your namespace: `viam module upload --version 0.0.1 --platform linux/amd64 module.tar.gz`
(after `make module.tar.gz`). It stays private unless you change `visibility` in `meta.json`.

## Train on your own GPU (untested in this version)

The module is written for the sandbox's versions: Isaac Sim 6.0.1-rc.7, Isaac Lab 3.0 (Python package `isaaclab` 6.1),
skrl 2.1.0, PyTorch 2.10. To train on your own machine you need the same versions:

- Ubuntu 22.04 or 24.04, an NVIDIA RTX GPU (on the sandbox a training run plus the cell used 4.9 GB of GPU memory with
  2,048 environments; other GPU sizes are untested), the NVIDIA driver from the 580 branch (`sudo apt-get install -y
  nvidia-driver-580`, then a reboot).
- Isaac Sim and Isaac Lab installed at those versions (a 10 GB+ download). Installing Isaac Sim asks you to accept
  NVIDIA's EULA: read it and accept it yourself, as its installer asks.
- viam-server installed and the machine online; paste `config/machine-local.json`, then after `viam module reload`, add
  `"env": {"ISAAC_PYTHON": "<your Isaac Sim folder>/python.sh"}` to this module's entry in the machine config, and set the
  same path as the train service's `isaac_python`.

The `viam-labs:isaac-sim` module installs its own Isaac Sim for the cell; see its documentation.

## License

Apache-2.0 (`LICENSE`). The task's structure follows Isaac Lab's Lift task (BSD-3-Clause); see `NOTICE`.
