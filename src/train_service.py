"""The `train` model: starts a training run of the repo's task as a separate headless Isaac Lab process, reports how it is
going, and stops it. The trained policy ends up in <module data>/runs/<run>/policy.pt, where the run model finds it.

DoCommands:
  {"command": "train"}   start a run with the files in this module's training/ and task/ folders, as they are now
  {"command": "status"}  the latest run: name, phase, progress, success rate
  {"command": "stop"}    stop the run that is training (its checkpoints so far are kept)
  {"command": "runs"}    every run in this module's data folder, newest first, and whether it has a policy

A reload never starts a run: send "train".
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import time
from typing import Any, ClassVar, Mapping, Optional, Sequence

from typing_extensions import Self
from viam.components.arm import Arm
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.module.types import Reconfigurable
from viam.resource.types import Model
from viam.services.generic import Generic
from viam.utils import ValueTypes, struct_to_dict

import keepalive
import state

LOGGER = getLogger(__name__)
PROGRESS = re.compile(r"(\d+)/(\d+) \[[0-9:]+(?:<([0-9:]+))?")    # skrl's progress bar: "1234/36000 [01:02<29:10, 9.2it/s]"


def _seconds(text: str | None) -> int | None:
    if not text:
        return None
    parts = [int(p) for p in text.split(":")]
    total = 0
    for p in parts:
        total = total * 60 + p
    return total


class TrainService(Generic, Reconfigurable):
    MODEL: ClassVar[Model]

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        service = cls(config.name)
        service.reconfigure(config, dependencies)
        return service

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        arm = (attrs.get("keepalive") or {}).get("arm")
        return ([arm] if arm else []), []

    def __init__(self, name: str):
        super().__init__(name)
        self.process: subprocess.Popen | None = None
        self.run_name: str | None = None
        self.stopped = False
        self.pid = 0
        self.keepalive_task: asyncio.Task | None = None

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]):
        attrs = struct_to_dict(config.attributes)
        self.num_envs = int(attrs.get("num_envs", 2048))
        self.timesteps = int(attrs["timesteps"]) if attrs.get("timesteps") else None
        self.isaac_python = attrs.get("isaac_python") or os.environ.get("ISAAC_PYTHON", "/isaac-sim/python.sh")
        self.keepalive_arm = None
        arm_name = (attrs.get("keepalive") or {}).get("arm")
        if arm_name:
            self.keepalive_arm = dependencies[Arm.get_resource_name(arm_name)]
        self.keepalive_period_s = float((attrs.get("keepalive") or {}).get("period_s", 600))
        # After a reload during a run (a new module process; the run keeps going), start keeping the sandbox up again.
        if self.keepalive_arm is not None and (self.keepalive_task is None or self.keepalive_task.done()) and self.training():
            self.keepalive_task = asyncio.get_event_loop().create_task(
                keepalive.while_training(self.keepalive_arm, self.training, self.keepalive_period_s))

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs) -> Mapping[str, ValueTypes]:
        name = command.get("command")
        if name == "train":
            return self.start()
        if name == "status":
            return self.status()
        if name == "stop":
            return await self.stop()
        if name == "runs":
            return {"runs": self.runs()}
        return {"error": f"unknown command {name!r}: use train, status, stop or runs"}

    # ------------------------------------------------------------------ train
    def training(self) -> bool:
        """True while this module's training process runs. A reload restarts the module but not a run (the run is its
        own process), so after a reload the run is found again by the pid saved in run.json."""
        if self.process is not None:
            return self.process.poll() is None
        name = self.latest()
        if not name:
            return False
        try:
            with open(os.path.join(state.RUNS, name, "run.json")) as f:
                pid = int(json.load(f).get("pid", 0))
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                alive = b"train.py" in f.read()
        except (OSError, ValueError):
            return False
        if alive:
            self.run_name, self.pid = name, pid
        return alive

    def start(self) -> dict[str, Any]:
        if self.training():
            return {"error": f"already training ({self.run_name}): wait for it to finish, or send {{\"command\": \"stop\"}}"}
        name = time.strftime("lift-%Y%m%d-%H%M%S", time.gmtime())
        run = os.path.join(state.RUNS, name)
        code = os.path.join(run, "code")
        # Snapshot the files: this run trains on them as they are now, even if you edit and reload during the run.
        for folder in ("task", "training"):
            shutil.copytree(os.path.join(state.REPO, folder), os.path.join(code, folder),
                            ignore=shutil.ignore_patterns("__pycache__"))
        cmd = [self.isaac_python, os.path.join(code, "training", "train.py"), "--headless",
               "--num_envs", str(self.num_envs), "--out", run]
        if self.timesteps:
            cmd += ["--timesteps", str(self.timesteps)]
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)          # the module's own packages must not shadow Isaac Lab's
        log = open(os.path.join(run, "train.log"), "w")
        self.process = subprocess.Popen(cmd, cwd=code, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self.run_name, self.stopped = name, False
        with open(os.path.join(run, "run.json"), "w") as f:
            json.dump({"name": name, "pid": self.process.pid, "num_envs": self.num_envs, "timesteps": self.timesteps,
                       "started": time.time(), "cmd": cmd}, f)
        LOGGER.info("training run %s started (pid %s)", name, self.process.pid)
        if self.keepalive_arm is not None:
            self.keepalive_task = asyncio.create_task(keepalive.while_training(self.keepalive_arm, self.training, self.keepalive_period_s))
        return {"started": name}

    async def stop(self) -> dict[str, Any]:
        if not self.training():
            return {"stopped": None, "message": "no run is training"}
        self.stopped = True
        pid = self.process.pid if self.process is not None else self.pid
        os.killpg(pid, signal.SIGINT)
        for _ in range(40):
            if not self.training():
                break
            await asyncio.sleep(0.5)
        if self.training():
            os.killpg(pid, signal.SIGKILL)
        return {"stopped": self.run_name}

    # ----------------------------------------------------------------- status
    def latest(self) -> str | None:
        if self.run_name:
            return self.run_name
        runs = self.runs()
        return runs[0]["name"] if runs else None

    def status(self) -> dict[str, Any]:
        name = self.latest()
        if not name:
            return {"name": None, "phase": "no run yet", "message": "send {\"command\": \"train\"} to start one"}
        run = os.path.join(state.RUNS, name)
        out: dict[str, Any] = {"name": name, "run_dir": run}   # copy logs/ from here for TensorBoard
        tail = ""
        try:
            with open(os.path.join(run, "train.log"), errors="replace") as f:
                f.seek(max(0, os.path.getsize(f.name) - 20000))
                tail = f.read()
        except OSError:
            pass
        bars = PROGRESS.findall(tail)
        if bars:
            done, total, left = bars[-1]
            out.update(step=int(done), total_steps=int(total), percent=round(100 * int(done) / int(total), 1))
            if _seconds(left) is not None:
                out["eta_s"] = _seconds(left)
        try:
            with open(os.path.join(run, "metrics.json")) as f:
                out["success_rate"] = json.load(f)["success_rate"]
        except (OSError, ValueError, KeyError):
            pass
        has_policy = os.path.exists(os.path.join(run, "policy.pt"))
        if self.training() and name == self.run_name:
            out["phase"] = "training" if bars else "starting"
        elif has_policy:
            out["phase"], out["policy"] = "done", name
        elif name == self.run_name and self.stopped:
            out["phase"] = "stopped"
        elif name == self.run_name:
            out["phase"] = "failed"
            out["error"] = "the training process ended without a policy: see the end of " + os.path.join(run, "train.log")
        else:
            out["phase"] = "ended"
        return out

    def runs(self) -> list[dict[str, Any]]:
        if not os.path.isdir(state.RUNS):
            return []
        names = sorted((n for n in os.listdir(state.RUNS) if os.path.isdir(os.path.join(state.RUNS, n))), reverse=True)
        return [{"name": n, "policy": os.path.exists(os.path.join(state.RUNS, n, "policy.pt"))} for n in names]

    async def close(self):
        if self.keepalive_task:
            self.keepalive_task.cancel()
