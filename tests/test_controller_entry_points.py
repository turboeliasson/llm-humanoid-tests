"""The test 2 entry points load without any agent CLI, simulator or network, and they share one referee.

run.py and run_scripted.py parse their arguments when they start, so they are run as programs here (--help) in a
clean environment: PATH points at an empty folder, so neither codex nor claude can be found.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
from _repo import TEST2

CONTROLLER = TEST2 / "controller"


@pytest.fixture(scope="module")
def bare_env(tmp_path_factory):
    empty = tmp_path_factory.mktemp("empty-path")
    env = {"PATH": str(empty), "HOME": str(tmp_path_factory.mktemp("home")), "LANG": "C.UTF-8"}
    for k in ("SYSTEMROOT", "TMPDIR"):          # what Python itself needs on some systems
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def run(args, env, **kw):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, timeout=60, **kw)


@pytest.mark.parametrize("script", ["run.py", "run_scripted.py"])
def test_help_works_without_agent_clis(script, bare_env):
    p = run([str(CONTROLLER / script), "--help"], bare_env, cwd=str(TEST2.parent))
    assert p.returncode == 0, p.stderr
    assert "--scenario" in p.stdout and "--cond" in p.stdout and "--seed" in p.stdout
    if script == "run.py":
        assert "--model" in p.stdout and "--effort" in p.stdout and "local" in p.stdout


def test_controller_modules_import_with_the_standard_library_only(bare_env):
    """core, referee, provenance and the adapters import nothing outside the standard library, so the Mac side needs no
    installs (localplant, which needs MuJoCo, is only imported for --pod local)."""
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(CONTROLLER)!r})
        before = set(sys.modules)
        import core, referee, provenance, adapters, adapters.codex, adapters.claude_code, adapters.openai_compat
        from adapters import for_model
        assert for_model("gpt-6.3-astra").__name__ == "adapters.codex"
        assert for_model("opus").__name__ == "adapters.claude_code"
        assert for_model("claude-fable-5-2").__name__ == "adapters.claude_code"
        assert for_model("openai-compat:some/model:q4").__name__ == "adapters.openai_compat"
        assert adapters.openai_compat.tool_definition()["function"]["parameters"] is core.TOOL_INPUT_SCHEMA
        assert core.referee.__module__ == "core" and core.referee_record is referee.referee_record
        local = {{"core", "referee", "provenance", "adapters"}}
        extra = sorted(m for m in set(sys.modules) - before
                       if m.split(".")[0] not in sys.stdlib_module_names and m.split(".")[0] not in local)
        print(extra)
        assert not extra, extra
    """)
    p = run(["-c", code], bare_env)
    assert p.returncode == 0, p.stdout + p.stderr


def test_core_referee_is_the_referee_module():
    """run_scripted.py scores with core.referee; it must give exactly referee.referee_record's result."""
    sys.path.insert(0, str(CONTROLLER))
    try:
        import core
        import referee
    finally:
        sys.path.remove(str(CONTROLLER))
    truth = {"fallen_now": False, "pelvis_up": 0.99, "pelvis": [0.0, 1.0, 1.0], "leaning": [], "cube": [0.0, 1.3, 0.85],
             "cube_in_bin": True, "time": 12.0, "stats": {"resets": 0, "falls": 1, "ticks": 600, "camera": 0,
                                                          "first_fall_t": 3.0, "max_cube_lift": 0.2, "max_lift_hold_s": 3.0}}
    for scenario in ("pick", "walk", "carry", "stand"):
        assert core.referee(scenario, truth, {"frames": 602}, "complete") == \
            referee.referee_record(scenario, truth, "complete", 602)


def test_only_referee_py_holds_the_decision():
    """One implementation: the pass rules (upright check, carry rule) appear in controller/referee.py only."""
    rules = ('truth["pelvis_up"] > 0.95', 'truth["cube_in_bin"] and upright')
    offenders = []
    for path in sorted((TEST2 / "controller").rglob("*.py")) + sorted((TEST2 / "plant").rglob("*.py")):
        if path.name == "referee.py":
            continue
        text = path.read_text()
        offenders += [f"{path.relative_to(TEST2)}: {r}" for r in rules if r in text]
    assert offenders == []


def test_run_py_uses_the_local_aware_helpers():
    """run.py starts the robot, places the trajectory dump and stops the robot through core, which is what makes
    --pod local work; on a pod these do exactly what run.py used to do inline."""
    src = (CONTROLLER / "run.py").read_text()
    for call in ("start_robot(a.pod, name, a.scenario, seed=a.seed)", "traj_path(a.pod, run_id, run)", "stop_robot(a.pod, name)",
                 'referee_record(a.scenario, truth, data["status"], dump.get("frames"), cond=a.cond)'):
        assert call in src, call
    assert "pod/start_robot.sh" not in src and "/srv/out/" not in src and "TASKS = {" not in src
