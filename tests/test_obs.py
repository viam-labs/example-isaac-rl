"""Offline checks of the observation and action conversion the run model uses (no machine, no Isaac Lab)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import obs  # noqa: E402


def test_joints_from_cell_units():
    cell = [math.degrees(q) for q in obs.START_POSE[:7]] + [40.0, 40.0]       # degrees, then mm
    assert [round(v, 6) for v in obs.joints_from_cell(cell)] == [round(v, 6) for v in obs.START_POSE]


def test_observation_layout_and_velocity():
    o = obs.Observation()
    first = o.build(list(obs.START_POSE), [0.5, 0.0, 0.02], [0.5, 0.0, 0.3])
    assert len(first) == 36
    assert first[:18] == [0.0] * 18                       # at the start pose, nothing has moved yet
    assert first[18:21] == [0.5, 0.0, 0.02]
    assert first[21:28] == [0.5, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0]       # Isaac Lab 3.0 quaternions are (x, y, z, w)
    moved = list(obs.START_POSE)
    moved[0] += 0.01
    second = o.build(moved, [0.5, 0.0, 0.02], [0.5, 0.0, 0.3])
    assert abs(second[0] - 0.01) < 1e-9
    assert abs(second[9] - 0.01 / obs.STEP_S) < 1e-9      # finite difference over one 0.05 s step


def test_targets_from_action():
    zero = obs.targets_from_action([0.0] * 7 + [1.0])
    assert zero[:7] == obs.START_POSE[:7] and zero[7:] == [0.04, 0.04]
    closed = obs.targets_from_action([0.2] + [0.0] * 6 + [-1.0])
    assert abs(closed[0] - (obs.START_POSE[0] + 0.1)) < 1e-12 and closed[7:] == [0.0, 0.0]
