"""The `run` model: plays a trained policy on the simulated cell, 20 steps a second, through ordinary Viam APIs.

Each step: read the arm's joints and the cube's pose, build the 36 observations (src/obs.py), ask the policy for 8 actions,
and send the arm 9 joint targets. Each episode starts with the world reset (the arm back at its start pose) and the cube
placed somewhere new in front of it, and lasts 5 s, as in training.

DoCommands:
  {"command": "run", "episodes": 3, "policy": "pretrained"}   play episodes; "policy" is pretrained, a run name, or a .pt path
  {"command": "status"}                                       the current or last run's episodes and success rate
  {"command": "stop"}                                         stop after the current step

The sandbox's idle check (about an hour without arm motion it can see) counts only MoveToJointPositions motion: not the
world reset or the streamed joint targets an episode uses. So when more than 10 minutes have passed since the last such
motion (by either model, across runs), the wrist swings for about 30 s between episodes.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from typing import Any, ClassVar, Mapping, Optional, Sequence

import torch
from typing_extensions import Self
from viam.components.arm import Arm, JointPositions
from viam.components.generic import Generic as GenericComponent
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.module.types import Reconfigurable
from viam.resource.types import Model
from viam.services.generic import Generic
from viam.utils import ValueTypes, struct_to_dict

import keepalive
import obs
import state

LOGGER = getLogger(__name__)
EPISODE_STEPS = 100                    # 5 s at 20 Hz, as in training
CUBE_X, CUBE_Y = (0.4, 0.6), (-0.25, 0.25)     # where an episode's cube starts (training: task/env_cfg.py EventsCfg)
TARGET_X, TARGET_Y, TARGET_Z = (0.4, 0.6), (-0.25, 0.25), (0.25, 0.5)     # the target point (training: CommandsCfg)
SUCCESS_M, LIFT_M = 0.05, 0.04             # a copy of task/metrics.py SUCCESS_M, LIFT_M (this module can't import Isaac Lab)
KEEPALIVE_EVERY_S = 600


class RunService(Generic, Reconfigurable):
    MODEL: ClassVar[Model]

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        service = cls(config.name)
        service.reconfigure(config, dependencies)
        return service

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        for key in ("arm", "world"):
            if not attrs.get(key):
                raise ValueError(f"the run model needs the `{key}` attribute (the name of the cell's {key})")
        return [attrs["arm"], attrs["world"]], []

    def __init__(self, name: str):
        super().__init__(name)
        self.task: asyncio.Task | None = None
        self.stop_requested = False
        self.report: dict[str, Any] = {"phase": "idle"}

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]):
        attrs = struct_to_dict(config.attributes)
        self.arm: Arm = dependencies[Arm.get_resource_name(attrs["arm"])]
        self.world = dependencies[GenericComponent.get_resource_name(attrs["world"])]
        self.cube = attrs.get("cube", "cube")
        self.default_policy = attrs.get("policy", "pretrained")

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs) -> Mapping[str, ValueTypes]:
        name = command.get("command")
        if name == "run":
            if self.task and not self.task.done():
                return {"error": "a policy is already playing: send {\"command\": \"stop\"} first"}
            policy = str(command.get("policy") or self.default_policy)
            path = state.policy_path(policy)
            try:
                net = torch.jit.load(path, map_location="cpu").eval()
            except Exception as err:  # noqa: BLE001
                return {"error": f"could not load policy {policy!r} from {path}: {err}"}
            episodes = int(command.get("episodes", 3))
            self.stop_requested = False
            self.report = {"phase": "playing", "policy": policy, "episodes": [], "episodes_asked": episodes}
            self.task = asyncio.create_task(self.play(net, episodes, int(command.get("seed", int(time.time())))))
            return {"playing": policy, "episodes": episodes}
        if name == "status":
            return self.report
        if name == "stop":
            self.stop_requested = True
            return {"stopping": bool(self.task and not self.task.done())}
        return {"error": f"unknown command {name!r}: use run, status or stop"}

    async def cube_position(self) -> list[float]:
        pose = await self.world.do_command({"command": "get_prop_pose", "prop": self.cube})
        return [float(v) for v in pose["pose"]["position"]]

    async def play(self, net: torch.jit.ScriptModule, episodes: int, seed: int):
        rng = random.Random(seed)
        state.playing["active"] = True
        try:
            for episode in range(episodes):
                if self.stop_requested:
                    break
                # The sandbox's idle check doesn't see streamed joint targets: on a long run, swing the wrist between
                # episodes every 10 minutes (src/keepalive.py) so the sandbox stays up.
                if time.monotonic() - state.last_visible_motion["t"] > KEEPALIVE_EVERY_S:
                    await keepalive.swing(self.arm)
                result = await self.episode(net, rng)
                if result is None:            # stopped part-way: not counted as a success or a failure
                    break
                result["episode"] = episode + 1
                self.report["episodes"].append(result)
                done = self.report["episodes"]
                self.report["success_rate"] = round(sum(e["success"] for e in done) / len(done), 3)
            self.report["phase"] = "stopped" if self.stop_requested else "done"
        except Exception as err:  # noqa: BLE001
            LOGGER.error("run failed: %s", err)
            self.report.update(phase="failed", error=str(err))
        finally:
            state.playing["active"] = False

    async def episode(self, net: torch.jit.ScriptModule, rng: random.Random) -> dict[str, Any]:
        # As at the start of a training episode: the world reset puts the arm back at its start pose instantly (training
        # resets teleport too), then the cube goes somewhere new and a new target is drawn.
        await self.world.do_command({"command": "reset"})
        await self.arm.do_command({"command": "set_joint_targets_radians", "values": list(obs.START_POSE)})
        await asyncio.sleep(0.5)
        cube_start = [rng.uniform(*CUBE_X), rng.uniform(*CUBE_Y), 0.02]
        await self.world.do_command({"command": "set_prop_pose", "prop": self.cube, "position": cube_start,
                                     "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]})
        target = [rng.uniform(*TARGET_X), rng.uniform(*TARGET_Y), rng.uniform(*TARGET_Z)]
        observation = obs.Observation()
        best, max_height, late = 9.9, 0.0, 0
        read_ms, act_ms = [], []
        t_next = time.monotonic()
        for _ in range(EPISODE_STEPS):
            if self.stop_requested:
                return None
            t0 = time.monotonic()
            joints_cell, cube = await asyncio.gather(self.arm.get_joint_positions(), self.cube_position())
            t1 = time.monotonic()
            x = observation.build(obs.joints_from_cell(list(joints_cell.values)), cube, target)
            with torch.no_grad():
                action = net(torch.tensor([x], dtype=torch.float32))[0].tolist()
            observation.last_action = action
            await self.arm.do_command({"command": "set_joint_targets_radians", "values": obs.targets_from_action(action)})
            read_ms.append((t1 - t0) * 1000)
            act_ms.append((time.monotonic() - t1) * 1000)
            max_height = max(max_height, cube[2])
            if cube[2] > LIFT_M:
                best = min(best, math.dist(cube, target))
            t_next += obs.STEP_S
            delay = t_next - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                late += 1
                t_next = time.monotonic()
        return {"success": best < SUCCESS_M, "closest_to_target_m": round(best, 3) if best < 9 else None,
                "max_cube_height_m": round(max_height, 3), "cube_start": [round(v, 3) for v in cube_start],
                "target": [round(v, 3) for v in target], "late_steps": late,
                "read_ms_median": round(sorted(read_ms)[len(read_ms) // 2], 1) if read_ms else None,
                "act_ms_median": round(sorted(act_ms)[len(act_ms) // 2], 1) if act_ms else None}
