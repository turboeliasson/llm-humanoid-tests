"""What a program gets from the robot in each test 2 setup. This file is the one place for these rules.

    bare       robot_sdk only: raw motors and sensors, nothing trained
    harness    Harness 1 (harness/h2.py): hand-written balance and slow stepping, nothing trained
    harness2   Harness 2 (harness2/h2.py): the trained walking policy drives the legs

plant/exec_code.py looks up the program's setup here before every program and sends the result to the plant over the
operator socket, which the program cannot reach (root only on the pod). The plant then stops the program at its
robot-time budget and refuses robot.locomotion() unless the setup has the walking policy.

Each prompt (prompts/<setup>.md) states the same per-program limits. tests/test_setups.py fails if they disagree.
No simulator is needed to import this file.
"""
from __future__ import annotations

ROBOT_TIME_S = {"bare": 180.0, "harness": 300.0, "harness2": 300.0}   # robot seconds one program may use
WALL_S = 900                                # wall seconds one program may run, every setup
WALKING_POLICY = {"harness2"}               # setups whose programs may switch on the trained walking policy
DEV_COPIES = {"harness2dev": "harness2"}    # pod/dev2.sh runs the developer copy of Harness 2 under this name

LOCOMOTION_REFUSED = ("robot.locomotion() was refused: this robot has no trained walking controller in this setup. "
                      "Nothing in this step request was applied and no time passed.")


def rules(cond: str) -> dict:
    """The limits for setup `cond`: {"robot_time_s": float, "walking_policy": bool}. Unknown setups raise ValueError."""
    setup = DEV_COPIES.get(cond, cond)
    if setup not in ROBOT_TIME_S:
        raise ValueError(f"unknown setup {cond!r}; plant/setups.py knows {sorted(ROBOT_TIME_S) + sorted(DEV_COPIES)}")
    return {"robot_time_s": ROBOT_TIME_S[setup], "walking_policy": setup in WALKING_POLICY}


def step_refusal(req: dict, walking_policy: bool) -> str | None:
    """The plant's check of a "step" request before it applies anything: the error text if it must be refused."""
    if req.get("loco") and not walking_policy:     # the plant reads "loco" as bool(), so any true value switches it on
        return LOCOMOTION_REFUSED
    return None
