"""Play a trained policy on the simulated cell from your own computer, with the Viam Python SDK and PyTorch: the same loop
the run model uses (src/run_service.py), written out as one script you can read and change.

    pip install viam-sdk "torch<2.16"   # CPU torch is enough; torch 2.16 removed TorchScript (torch.jit.load)
    export VIAM_ADDRESS=<your machine's address: CONNECT tab> VIAM_API_KEY_ID=<API key id> VIAM_API_KEY=<API key>
    python examples/run_policy.py policies/pretrained.pt

Over the internet each step takes longer than on the machine, so expect fewer than 20 steps a second and a lower success
rate than the run model gets; the run model is the reference.
"""

import asyncio
import math
import os
import random
import sys
import time

import torch
from viam.components.arm import Arm
from viam.components.generic import Generic
from viam.robot.client import RobotClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import obs  # noqa: E402  the observation and action conversions shared with the run model

EPISODES = 3
# Copies of src/run_service.py's values (keep them the same):
EPISODE_STEPS = 100                     # 5 s at 20 steps a second, as in training
CUBE_X, CUBE_Y = (0.4, 0.6), (-0.25, 0.25)
TARGET_X, TARGET_Y, TARGET_Z = (0.4, 0.6), (-0.25, 0.25), (0.25, 0.5)
SUCCESS_M, LIFT_M = 0.05, 0.04          # task/metrics.py's success definition


async def main(policy_file: str):
    policy = torch.jit.load(policy_file, map_location="cpu").eval()
    options = RobotClient.Options.with_api_key(api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"])
    machine = await RobotClient.at_address(os.environ["VIAM_ADDRESS"], options)
    arm = Arm.from_robot(machine, "arm")
    world = Generic.from_robot(machine, "sim-world")
    try:
        for episode in range(1, EPISODES + 1):
            # Start of an episode, as the run model does it: the world reset puts the arm back at its start pose, then the cube
            # goes somewhere new and a new target is drawn in the air.
            await world.do_command({"command": "reset"})
            await arm.do_command({"command": "set_joint_targets_radians", "values": list(obs.START_POSE)})
            await asyncio.sleep(0.5)
            cube_start = [random.uniform(*CUBE_X), random.uniform(*CUBE_Y), 0.02]
            await world.do_command({"command": "set_prop_pose", "prop": "cube", "position": cube_start,
                                    "orientation_wxyz": [1, 0, 0, 0]})
            target = [random.uniform(*TARGET_X), random.uniform(*TARGET_Y), random.uniform(*TARGET_Z)]
            observation, closest = obs.Observation(), None
            for _ in range(EPISODE_STEPS):
                t0 = time.monotonic()
                joints = obs.joints_from_cell(list((await arm.get_joint_positions()).values))
                cube = (await world.do_command({"command": "get_prop_pose", "prop": "cube"}))["pose"]["position"]
                x = observation.build(joints, cube, target)          # the 36 inputs
                with torch.no_grad():
                    action = policy(torch.tensor([x], dtype=torch.float32))[0].tolist()   # the 8 outputs
                observation.last_action = action
                await arm.do_command({"command": "set_joint_targets_radians", "values": obs.targets_from_action(action)})
                if cube[2] > LIFT_M:
                    d = math.dist(cube, target)
                    closest = d if closest is None else min(closest, d)
                await asyncio.sleep(max(0.0, obs.STEP_S - (time.monotonic() - t0)))
            ok = closest is not None and closest < SUCCESS_M
            print(f"episode {episode}: {'success' if ok else 'no success'}"
                  + (f", closest {closest * 100:.1f} cm from the target" if closest is not None else ", cube not lifted"))
    finally:
        await machine.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "policies/pretrained.pt"))
