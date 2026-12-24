"""Keep the Viam simulation sandbox running while a policy trains (sandbox configs only).

The sandbox stops itself about an hour after the cell's arm last moved. It checks the arm with IsMoving every 17 s or
more, and only MoveToJointPositions motion shows as moving there (joint targets streamed with the arm's
set_joint_targets_radians command do not; neither does training, which runs in its own process). So while a run trains,
every `period_s` (default 10 minutes) this swings the wrist back and forth with MoveToJointPositions for about 30 s, which
the sandbox is sure to see, then puts it back. It waits while the run model is playing a policy.
"""

from __future__ import annotations

import asyncio
import time
from typing import Callable

from viam.components.arm import Arm, JointPositions
from viam.logging import getLogger

import state

LOGGER = getLogger(__name__)
SWING_S = 30.0
WRIST = 6               # the 7th joint (index 6), the wrist roll
SWING_DEG = (40.0, -40.0)


async def swing(arm: Arm, seconds: float = SWING_S) -> int:
    home = list((await arm.get_joint_positions()).values)
    t0, moves = time.monotonic(), 0
    while time.monotonic() - t0 < seconds:
        pose = list(home)
        pose[WRIST] = SWING_DEG[moves % 2]
        try:
            await arm.move_to_joint_positions(JointPositions(values=pose))
        except Exception as err:   # noqa: BLE001  a move that stops a little short still counted as motion; carry on
            LOGGER.debug("keepalive move: %s", err)
        moves += 1
    try:
        await arm.move_to_joint_positions(JointPositions(values=home))
    except Exception as err:  # noqa: BLE001
        LOGGER.debug("keepalive return: %s", err)
    state.last_visible_motion["t"] = time.monotonic()
    return moves


async def while_training(arm: Arm, training: Callable[[], bool], period_s: float = 600.0):
    try:
        while training():
            if not state.playing["active"]:
                moves = await swing(arm)
                LOGGER.info("keepalive: %d wrist swings so the sandbox stays up while training", moves)
            deadline = time.monotonic() + period_s
            while training() and time.monotonic() < deadline:
                await asyncio.sleep(5)
    except asyncio.CancelledError:
        pass
