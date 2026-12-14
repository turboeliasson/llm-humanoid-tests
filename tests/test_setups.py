"""Test 2 setup rules (plant/setups.py): what the plant lets a program do, checked against the prompts and the logs.

Issue #16: the bare prompt said 180 s of robot time per program while the code gave every setup 300 s, and the plant
ran the trained walking policy for any setup that asked. plant/setups.py now holds the limits of every setup,
plant/exec_code.py sends them to the plant over the operator socket before each program, and the plant applies them.
Nothing here needs a simulator: plant/server.py imports MuJoCo, so its use of setups.py is checked in its source.
"""
from __future__ import annotations

import re

import pytest
from _repo import RUN_DIRS2, TEST2, load_run, module

setups = module("setups")
PROMPTS = TEST2 / "prompts"
LIMITS = re.compile(r"One program may use at most (\d+) seconds of robot time and (\d+) minutes of computing time\.")
SETUPS = sorted(setups.ROBOT_TIME_S)


def walking_policy(cond: str) -> bool:
    return setups.rules(cond)["walking_policy"]


# ---- the rules ------------------------------------------------------------------------------------------------------

def test_rules_per_setup():
    assert setups.rules("bare") == {"robot_time_s": 180.0, "walking_policy": False}
    assert setups.rules("harness") == {"robot_time_s": 300.0, "walking_policy": False}
    assert setups.rules("harness2") == {"robot_time_s": 300.0, "walking_policy": True}
    assert setups.rules("harness2dev") == setups.rules("harness2")      # the developer copy pod/dev2.sh runs


@pytest.mark.parametrize("cond", ["", "Bare", "sdk", "harness3", "harnessdev"])
def test_an_unknown_setup_is_an_error(cond):
    with pytest.raises(ValueError, match="unknown setup"):
        setups.rules(cond)


@pytest.mark.parametrize("loco", [True, 1, "yes", "false", [0]])
def test_switching_the_walking_policy_on_is_refused_without_it(loco):
    """Any value the plant would read as true (it uses bool()), sent with other commands in the same request."""
    req = {"op": "step", "n": 50, "loco": loco, "vel": [0.3, 0.0, 0.0], "q": {"left_knee_joint": 0.3}, "kp": {}}
    assert setups.step_refusal(req, walking_policy("bare")) == setups.LOCOMOTION_REFUSED
    assert setups.step_refusal(req, walking_policy("harness")) == setups.LOCOMOTION_REFUSED
    assert setups.step_refusal(req, walking_policy("harness2")) is None


@pytest.mark.parametrize("req", [{"op": "step"}, {"op": "step", "n": 50, "q": {"left_knee_joint": 0.3}},
                                 {"op": "step", "loco": False}, {"op": "step", "loco": 0},
                                 {"op": "step", "vel": [0.0, 0.0, 0.0]}])
def test_every_other_step_goes_through(req):
    for cond in SETUPS:
        assert setups.step_refusal(req, walking_policy(cond)) is None, cond


def test_the_refusal_tells_the_program_what_happened():
    text = setups.LOCOMOTION_REFUSED
    assert "robot.locomotion() was refused" in text
    assert "Nothing in this step request was applied and no time passed." in text
    assert not re.search(r"bare|harness|setups\.py", text, re.I)      # nothing about other setups or the plant's files


# ---- the prompts say the same ---------------------------------------------------------------------------------------

def test_every_prompt_has_a_setup_and_every_setup_a_prompt():
    """controller/run.py gives a run in setup X the system prompt prompts/X.md."""
    assert {p.stem for p in PROMPTS.glob("*.md")} == set(SETUPS)


@pytest.mark.parametrize("setup", SETUPS)
def test_the_prompt_states_the_limits_the_plant_enforces(setup):
    text = " ".join((PROMPTS / f"{setup}.md").read_text().split())
    found = LIMITS.findall(text)
    assert len(found) == 1, f"prompts/{setup}.md should state the per-program limits once, in the usual sentence"
    robot_s, wall_min = found[0]
    assert float(robot_s) == setups.ROBOT_TIME_S[setup], \
        f"prompts/{setup}.md says {robot_s} s of robot time per program, plant/setups.py {setups.ROBOT_TIME_S[setup]} s"
    assert int(wall_min) * 60 == setups.WALL_S, f"prompts/{setup}.md says {wall_min} minutes, plant/setups.py {setups.WALL_S} s"


@pytest.mark.parametrize("setup", SETUPS)
def test_the_prompt_says_nothing_is_trained_only_where_the_plant_refuses_the_walking_policy(setup):
    text = (PROMPTS / f"{setup}.md").read_text()
    assert ("Nothing on this robot is trained" in text) == (not walking_policy(setup))
    if walking_policy(setup):
        assert "Walking and balance are the only trained parts." in text


# ---- the published runs are not affected ----------------------------------------------------------------------------

def test_no_published_program_would_have_been_stopped_or_refused():
    """Under these rules every published test 2 program would have run exactly as it did: each stayed inside its setup's
    robot-time budget (the longest bare program used 49.84 s, bare-carry-opus-1 step 47), and no bare or Harness 1
    program mentions locomotion."""
    for d in RUN_DIRS2:
        run = load_run(d)
        rule = setups.rules(run["cond"])
        for s in run["steps"]:
            if s.get("robot_time_before") is not None:
                assert s["robot_time_after"] - s["robot_time_before"] <= rule["robot_time_s"], (d.name, s["n"])
        if not rule["walking_policy"]:
            assert [p.name for p in d.glob("step-*/code.py") if "locomotion" in p.read_text()] == [], d.name
    longest_bare = max(s["robot_time_after"] - s["robot_time_before"] for d in RUN_DIRS2 if load_run(d)["cond"] == "bare"
                       for s in load_run(d)["steps"])
    assert round(longest_bare, 2) == 49.84


# ---- the plant and the executor use these rules ---------------------------------------------------------------------

def test_the_plant_checks_a_step_before_it_applies_anything():
    src = (TEST2 / "plant" / "server.py").read_text()
    assert "from setups import step_refusal" in src
    after = src[src.index('if o == "step":'):].splitlines()
    assert after[1].strip().startswith("if refused := step_refusal(r, self.walking_policy):")
    assert after[2].strip() == 'return {"error": refused}'
    # refused until the operator allows it, and only the operator socket can: "budget" comes after the cut-off for
    # requests from the robot socket
    assert "self.budget, self.walking_policy = 1e9, False" in src
    assert src.index("if not op:") < src.index('if o == "budget":')
    assert 'self.budget, self.walking_policy = float(r["seconds"]), bool(r.get("walking_policy", False))' in src
    assert src.count("self.walking_policy =") == 2


def test_the_executor_sends_the_setups_rules_before_the_program_runs():
    src = (TEST2 / "plant" / "exec_code.py").read_text()
    assert "from setups import WALL_S as WALL, rules" in src and "rule = rules(cond)" in src
    send = 'op(name, {"op": "budget", "seconds": rule["robot_time_s"], "walking_policy": rule["walking_policy"]})'
    assert send in src and src.index(send) < src.index("subprocess.run(cmd")
    assert "BUDGET" not in src and not re.search(r"\b(180|300)(\.0)?\b", src)      # no second copy of a limit
