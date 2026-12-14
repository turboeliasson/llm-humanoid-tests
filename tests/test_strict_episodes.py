"""Real test 2 episodes judged by the original and the strict referee (docs/strict-referee.md).

These run the MuJoCo plant, so they need a Python with the simulator installed (docs/quickstart-local.md) and the
built model files. They are skipped unless LLMH_SIM_PYTHON points at that Python, for example

    LLMH_SIM_PYTHON=.venv/bin/python python -m pytest tests/test_strict_episodes.py

Each episode goes through controller/run_scripted.py, the same path a model's program takes, and takes 5 to 20 seconds
of wall time here. One plant runs at a time.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest
from _repo import ROOT, TEST2

SIM = os.environ.get("LLMH_SIM_PYTHON")
pytestmark = [
    pytest.mark.skipif(not SIM, reason="needs LLMH_SIM_PYTHON: a Python with MuJoCo (docs/quickstart-local.md)"),
    pytest.mark.skipif(not (TEST2 / "model" / "scene.mjb").exists(),
                       reason="model/scene.mjb is not built: python test2-freestanding-mujoco/plant/export_model.py --mjb-only"),
]


def episode(cond: str, scenario: str, program: str) -> dict:
    """Run one program as one episode and return the referee block of its run.json."""
    # Unix socket paths are short (about 100 bytes), so the plant's state goes in a short temporary folder.
    with tempfile.TemporaryDirectory(prefix="llmh-", dir="/tmp" if os.name == "posix" else None) as tmp:
        env = dict(os.environ, ROBOT_LOCAL_DIR=tmp)
        p = subprocess.run([str(Path(SIM).absolute()), str(TEST2 / "controller" / "run_scripted.py"), "--cond", cond,
                            "--scenario", scenario, "--out", str(Path(tmp) / "runs"), str(TEST2 / "tests" / program)],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode in (0, 1), p.stdout[-2000:] + p.stderr[-2000:]       # 0 pass, 1 fail, 2 harness error
        (run,) = (Path(tmp) / "runs").iterdir()
        return json.loads((run / "run.json").read_text())["referee"]


def test_a_pick_that_passes_the_original_referee_is_also_judged_strictly():
    """tests/pick2.py picks the cube with the right hand and holds it: it passes both verdicts."""
    r = episode("harness2", "pick", "pick2.py")
    s = r["strict"]
    assert r["success"] is True and s["success"] is True
    assert s["rules"]["held_in_right_hand"]["value"] >= 2.0
    assert s["rules"]["held_in_right_hand"]["value"] <= r["max_lift_hold_s"]       # the strict hold is part of the lift hold
    assert s["rules"]["no_hand_on_furniture"]["value"] == 0.0


def test_a_walk_that_ends_while_walking_fails_only_the_strict_referee():
    """tests/strict_walk_no_stop.py ends the program while the robot still walks, inside the target area."""
    r = episode("harness2", "walk", "strict_walk_no_stop.py")
    s = r["strict"]
    assert r["success"] is True and s["success"] is False
    assert s["rules"]["still_at_end"]["ok"] is False and s["rules"]["still_at_end"]["value"] < 1.0


def test_a_walk_that_then_stands_still_passes_both_referees():
    """tests/strict_walk_stop.py walks to the spot with walk_to and then stands for 10 s."""
    r = episode("harness2", "walk", "strict_walk_stop.py")
    s = r["strict"]
    assert r["success"] is True and s["success"] is True
    assert s["rules"]["still_at_end"]["value"] >= 3.0
