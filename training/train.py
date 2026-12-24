"""Train the policy: Isaac Lab runs many copies of the lift environment at once, skrl's PPO learns from them, and at the
end the trained policy is exported to policy.pt for the run model.

The train model runs this for you (DoCommand {"command": "train"}). To run it yourself on a machine with Isaac Lab:

    /isaac-sim/python.sh training/train.py --headless --num_envs 2048 --out runs/my-run

It writes the run into --out: skrl's TensorBoard logs and checkpoints under logs/, and policy.pt at the end.
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab_tasks.utils import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description="Train the lift-the-cube policy with skrl PPO.")
parser.add_argument("--num_envs", type=int, default=2048, help="how many copies of the environment to simulate at once")
parser.add_argument("--timesteps", type=int, default=None, help="policy steps per environment (default: skrl_ppo_cfg.yaml)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", default=os.path.join(REPO, "runs", "manual"), help="the folder this run writes into")
add_launcher_args(parser)
args = parser.parse_args()


def main():
    import yaml

    from task.env_cfg import LiftCubeEnvCfg
    from task.export import check_agent_cfg, export

    # 1. The PPO settings, from skrl_ppo_cfg.yaml; logs and checkpoints go under <out>/logs. Checked first, so a setting
    #    the export can't handle stops the run now rather than after training.
    with open(os.path.join(REPO, "training", "skrl_ppo_cfg.yaml")) as f:
        agent_cfg = yaml.safe_load(f)
    activation = check_agent_cfg(agent_cfg)
    agent_cfg["seed"] = args.seed
    if args.timesteps:
        agent_cfg["trainer"]["timesteps"] = args.timesteps
    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["directory"] = os.path.abspath(os.path.join(args.out, "logs"))
    agent_cfg["agent"]["experiment"]["experiment_name"] = "ppo"

    os.environ["ISAAC_RL_RUN_DIR"] = os.path.abspath(args.out)     # task/metrics.py writes the success rate there
    env_cfg = LiftCubeEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    with launch_simulation(env_cfg, args):
        try:
            from isaaclab.envs import ManagerBasedRLEnv
            from isaaclab_rl.skrl import SkrlVecEnvWrapper
            from skrl.utils.runner.torch import Runner

            # 2. The environments (all copies at once), wrapped for skrl.
            env = SkrlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg), ml_framework="torch")

            # 3. Train.
            runner = Runner(env, agent_cfg)
            runner.run()
            steps = agent_cfg["trainer"]["timesteps"]
            runner.agent.write_checkpoint(timestep=steps, timesteps=steps)

            # 4. Export the trained policy for the run model.
            final = os.path.join(args.out, "logs", "ppo", "checkpoints", f"agent_{steps}.pt")
            print(f"[EXPORT] {export(final, os.path.join(args.out, 'policy.pt'), activation)}", flush=True)
            # Done. Isaac Sim can hang while shutting down; the run is saved, so end the process here.
            os._exit(0)
        except BaseException:  # noqa: BLE001  Isaac Lab's launcher can swallow errors and hang: print, then end
            _fail()


def _fail():
    """Print why the run failed, then end the process: Isaac Sim can keep a failed process alive, which the train model
    would report as still training."""
    import traceback

    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


if __name__ == "__main__":
    try:
        main()
    except BaseException:  # noqa: BLE001
        _fail()
    # Isaac Sim can keep the process alive after the work is done; end it so the train model sees the run finish.
    sys.stdout.flush()
    os._exit(0)
