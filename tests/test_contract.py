"""Checks that the plain-number rows of docs/CONTRACT.md agree between the training task and the cell config."""
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import obs  # noqa: E402

ENV = open(os.path.join(REPO, "task", "env_cfg.py")).read()


def config(name):
    return json.load(open(os.path.join(REPO, "config", name)))


def find(items, name):
    return next(i for i in items if i["name"] == name)


def test_cube_matches():
    for name in ("machine-sandbox.json", "machine-local.json"):
        cube = find(find(config(name)["components"], "sim-world")["attributes"]["props"], "cube")
        assert f"CUBE_SIZE_M = {cube['size']}" in ENV
        assert f"CUBE_MASS_KG = {cube['mass']}" in ENV
        assert cube["static_friction"] == cube["dynamic_friction"] == 1.0
        assert "static_friction=1.0, dynamic_friction=1.0" in ENV


def test_drive_gains_match_isaac_lab_franka():
    arm = find(config("machine-sandbox.json")["components"], "arm")["attributes"]
    assert arm["asset"] == "franka"
    assert arm["drive_stiffness"] == [80] * 7 + [2000] * 2
    assert arm["drive_damping"] == [4] * 7 + [100] * 2


def test_control_rate():
    assert "PHYSICS_DT_S = 0.01" in ENV and "DECIMATION = 5" in ENV
    assert abs(obs.STEP_S - 0.05) < 1e-12


def test_models_use_one_namespace():
    meta = json.load(open(os.path.join(REPO, "meta.json")))
    ns = meta["module_id"].split(":")[0]
    assert meta["visibility"] in ("private", "public", "public_unlisted")     # private in this repo; yours may differ
    for m in meta["models"]:
        assert m["model"].startswith(f"{ns}:isaac-rl:")
    for name in ("machine-sandbox.json", "machine-local.json"):
        for s in config(name)["services"]:
            if ":isaac-rl:" in s["model"]:
                assert s["model"].startswith(f"{ns}:isaac-rl:"), (name, s["model"])
        assert not any(m.get("module_id", "").endswith(":isaac-rl") for m in config(name)["modules"]), \
            "the configs must not list this module: `viam module reload` adds it"
