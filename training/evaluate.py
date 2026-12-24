"""Score a policy.pt in the training environment (not the cell): plays every environment for one 5 s episode and prints
the share that succeeded (the lifted cube came within 5 cm of the target).

    /isaac-sim/python.sh training/evaluate.py --headless --policy runs/<run>/policy.pt --num_envs 256
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from isaaclab_tasks.utils import add_launcher_args, launch_simulation  # noqa: E402

parser = argparse.ArgumentParser(description="Score a policy in the training environment.")
parser.add_argument("--policy", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=7)
add_launcher_args(parser)
args = parser.parse_args()


def main():
    import torch

    from task.env_cfg import LiftCubeEnvCfg
    from task.metrics import LIFT_M, SUCCESS_M

    cfg = LiftCubeEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    with launch_simulation(cfg, args):
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.utils.math import combine_frame_transforms

        env = ManagerBasedRLEnv(cfg=cfg)
        policy = torch.jit.load(args.policy, map_location=env.device).eval()
        obs, _ = env.reset()
        succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        max_height = torch.zeros(env.num_envs, device=env.device)
        steps = int(env.max_episode_length)
        for _ in range(steps - 1):              # one episode: stop before the time-out resets everything
            with torch.no_grad():
                action = policy(obs["policy"])
            obs, _, _, _, _ = env.step(action)
            robot = env.scene["robot"].data
            target, _ = combine_frame_transforms(robot.root_pos_w.torch, robot.root_quat_w.torch,
                                                 env.command_manager.get_command("target")[:, :3])
            cube = env.scene["cube"].data.root_pos_w.torch
            max_height = torch.maximum(max_height, cube[:, 2])
            succeeded |= (cube[:, 2] > LIFT_M) & (torch.linalg.norm(target - cube, dim=1) < SUCCESS_M)
        print(f"[EVAL] success {succeeded.float().mean().item():.3f} over {env.num_envs} episodes; "
              f"lifted {(max_height > LIFT_M).float().mean().item():.3f}", flush=True)
        os._exit(0)          # Isaac Sim can hang while shutting down; nothing is left to save


if __name__ == "__main__":
    main()
    # Isaac Sim can keep the process alive after the work is done; end it so the train model sees the run finish.
    sys.stdout.flush()
    os._exit(0)
