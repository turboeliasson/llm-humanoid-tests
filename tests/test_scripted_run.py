"""A real scripted episode on a local plant: its run folder matches the schema, provenance included, the seed is
recorded, the same seed gives the same run and another seed gives other sensor noise.

Needs MuJoCo 4.0.1, onnxruntime and the two built model files (plant/export_model.py --mjb-only), so it is skipped
on CI. It uses the Python running pytest if that has MuJoCo, otherwise the one in TEST2_SIM_PYTHON, for example:

    TEST2_SIM_PYTHON=.venv/bin/python python -m pytest tests/test_scripted_run.py

Three episodes of 0.3 s robot time each, one plant at a time, in a private ROBOT_LOCAL_DIR.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest
from _repo import ROOT, SCHEMAS, TEST2, load_module
from jsonschema import Draft202012Validator

PROGRAM = """\
from robot_sdk import robot
print("odometry", robot.observe()["odometry"])
for _ in range(3):
    o = robot.step(5)
    print("odometry", o["time"], o["odometry"], "pitch", o["imu"]["pitch"])
"""
TIMING = {"id", "started", "finished", "last_tool_return", "llm_wall_s", "exec_wall_s", "total_wall_s", "t_start", "provenance"}


def simulator_python() -> str | None:
    if importlib.util.find_spec("mujoco") and importlib.util.find_spec("onnxruntime"):
        return sys.executable
    return os.environ.get("TEST2_SIM_PYTHON") or None


SIM = simulator_python()
MODELS = [TEST2 / "model" / f for f in ("scene.mjb", "robot_only.mjb")]
pytestmark = [
    pytest.mark.skipif(SIM is None, reason="needs MuJoCo and onnxruntime: run pytest with a Python that has them, or set TEST2_SIM_PYTHON"),
    pytest.mark.skipif(not all(p.exists() for p in MODELS), reason="model/scene.mjb and robot_only.mjb are not built "
                                                                    "(python test2-freestanding-mujoco/plant/export_model.py --mjb-only)"),
]


def without_timing(o):
    if isinstance(o, dict):
        return {k: without_timing(v) for k, v in o.items() if k not in TIMING}
    if isinstance(o, list):
        return [without_timing(v) for v in o]
    return o


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Three scripted episodes of the same program: seed 0, seed 0 again, seed 5. Returns {label: run folder}."""
    work = tmp_path_factory.mktemp("scripted")
    program = work / "noise.py"
    program.write_text(PROGRAM)
    out, folders = work / "out", {}
    # a short, private state folder: Unix socket paths are limited to about 100 bytes, and no other plant is touched
    with tempfile.TemporaryDirectory(prefix="llmh") as state:
        env = dict(os.environ, ROBOT_LOCAL_DIR=state)
        for label, seed in (("seed0a", 0), ("seed0b", 0), ("seed5", 5)):
            p = subprocess.run([SIM, str(TEST2 / "controller" / "run_scripted.py"), "--cond", "bare", "--scenario", "stand",
                                "--seed", str(seed), "--label", label, "--out", str(out), str(program)],
                               capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=300)
            assert p.returncode in (0, 1), p.stdout[-2000:] + p.stderr[-2000:]      # 0 pass, 1 fail, 2 harness error
            folders[label] = next(out.glob(f"*-{label}"))
    return folders


def test_run_folder_matches_the_schema_with_provenance(runs):
    schema = json.loads((SCHEMAS / "run-test2.schema.json").read_text())
    for label, folder in runs.items():
        data = json.loads((folder / "run.json").read_text())
        errs = [f"{'/'.join(map(str, e.absolute_path))}: {e.message[:200]}" for e in Draft202012Validator(schema).iter_errors(data)]
        assert errs == [], label
        p = data["provenance"]
        assert p["entry_point"] == "run_scripted.py" and p["plant_side"] == "local"
        assert p["seed"] == p["seed_plant_reported"] == (5 if label == "seed5" else 0)
        assert p["plant_mujoco"] and p["plant_numpy"] and p["plant_python"]
        assert p["sha256"]["model/scene.mjb"] and p["sha256"]["plant/server.py"] and p["sha256"]["plant/setups.py"]
        assert p["walking_policy_allowed"] is False and p["program_robot_s"] and p["program_wall_s"]   # bare
        nulls = [k for k, v in p.items() if v is None] + [k for k, v in p["sha256"].items() if v is None]
        assert all(p["null_reasons"].get(k) for k in nulls)


def test_same_seed_same_run_other_seed_other_noise(runs):
    data = {k: json.loads((f / "run.json").read_text()) for k, f in runs.items()}
    output = {k: (f / "step-001" / "output.txt").read_text() for k, f in runs.items()}
    assert without_timing(data["seed0a"]) == without_timing(data["seed0b"])
    assert output["seed0a"] == output["seed0b"]
    assert "odometry" in output["seed5"] and output["seed5"] != output["seed0a"]
    # the noise is on the odometry reading only: the robot itself moved the same way
    assert data["seed5"]["referee"] == data["seed0a"]["referee"]
    assert (runs["seed5"] / "traj.npz").read_bytes() == (runs["seed0a"] / "traj.npz").read_bytes()


def test_verify_run_finds_the_checkout_unchanged(runs):
    verify_run = load_module(ROOT / "tools" / "verify_run.py", "_bench_verify_run_sim")
    res = verify_run.verify(runs["seed0a"], ROOT)
    assert res["provenance"] and res["ok"], [r for r in res["rows"] if r[0] != "same"]
