"""The test 2 referee: the pass or fail decision as pure functions of the plant's ground truth.

The plant (plant/server.py) keeps the ground truth: where the pelvis and the cube are, whether the robot has
fallen or leans on something, and counters such as falls, resets and the longest lift hold. When the model's
session ends, controller/run.py asks the plant for that truth once (the "truth" op) and the functions here
turn it into the verdict stored under "referee" in runs/<id>/run.json.

Nothing here talks to the simulator, so every verdict can be checked again from the logs.
tests/test_referee.py does that for every published run.

The plant's own per-tick rules (what counts as a fall, when the cube counts as held, when it is in the bin) are
repeated at the bottom so the whole definition of a pass can be read in one file. They must stay in step with
plant/server.py; a test compares them with that file's source.
"""
from __future__ import annotations

# Upright at the end: not fallen, pelvis z axis within about 18 degrees of vertical, pelvis above 0.85 m.
UPRIGHT_MIN_PELVIS_UP = 0.95
UPRIGHT_MIN_PELVIS_Z = 0.85
# pick: the cube was held 10 cm up for at least this long at some point (plant counter max_lift_hold_s).
PICK_MIN_HOLD_S = 2.0
# walk: the pelvis ends this close to the spot in front of the table (x = 0, y = 0).
WALK_MAX_ABS_X = 0.15
WALK_MAX_ABS_Y = 0.20


def is_upright(truth: dict) -> bool:
    """The robot stands at the end: the plant has not flagged a fall and the pelvis is high and level."""
    return (not truth["fallen_now"]) and truth["pelvis_up"] > UPRIGHT_MIN_PELVIS_UP and truth["pelvis"][2] > UPRIGHT_MIN_PELVIS_Z


def passed(scenario: str, truth: dict) -> bool:
    """Pass or fail for one scenario. Any scenario other than pick, walk and carry uses the stand rule."""
    st = truth["stats"]
    upright = is_upright(truth)
    if scenario == "pick":
        ok = st.get("max_lift_hold_s", 0) >= PICK_MIN_HOLD_S and upright and not truth["leaning"]
    elif scenario == "walk":
        ok = (upright and abs(truth["pelvis"][0]) < WALK_MAX_ABS_X and abs(truth["pelvis"][1]) < WALK_MAX_ABS_Y
              and not truth["leaning"])
    elif scenario == "carry":
        ok = truth["cube_in_bin"] and upright
    else:  # "stand"
        ok = upright and st["falls"] == 0
    return bool(ok)


def referee_record(scenario: str, truth: dict, status: str, traj_frames) -> dict:
    """The "referee" entry of run.json, field for field as controller/run.py has always written it.

    status is the run's final status (after "running" became "stopped"); traj_frames is the frame count the
    plant's "dump" op returned.
    """
    st = truth["stats"]
    upright = is_upright(truth)
    ok = passed(scenario, truth)
    return {"success": ok, "upright_at_end": bool(upright), "falls": st["falls"], "resets": st["resets"],
            "first_fall_t": st["first_fall_t"], "max_cube_lift_m": st["max_cube_lift"],
            "max_lift_hold_s": st.get("max_lift_hold_s", 0), "leaning_at_end": truth["leaning"],
            "pelvis_end": truth["pelvis"], "cube_end": truth["cube"], "cube_in_bin": truth["cube_in_bin"],
            "robot_time_s": truth["time"], "hand_on_furniture_s": truth.get("hand_on_furniture_s"),
            "hand_hits": truth.get("hand_hits"), "ai_claimed_complete": status == "complete",
            "traj_frames": traj_frames}


# ---- the plant's ground-truth rules (plant/server.py, Plant.tick and Plant.truth) ----

TABLE_TOP_Z = 1.00        # metres
CUBE_HALF = 0.025         # the cube is 5 cm
BIN_Y = 1.30              # bin centre is at (0, 1.30)
BIN_HALF = 0.19           # inside the bin walls, measured from the centre
BIN_Z = (0.78, 0.95)      # cube centre height range that counts as inside
FALL_PELVIS_Z = 0.55
FALL_PELVIS_UP = 0.5
HOLD_MIN_LIFT = 0.10
HOLD_MIN_PELVIS_Z = 0.80
HOLD_MIN_PELVIS_UP = 0.90


def cube_bottom_above_table(cube_z: float) -> float:
    """Height of the cube's bottom face above the table top, from the cube centre's world z."""
    return cube_z - CUBE_HALF - TABLE_TOP_Z


def cube_in_bin(cube) -> bool:
    """The truth field "cube_in_bin", from the cube centre's world position."""
    return bool(abs(cube[0]) < BIN_HALF and abs(cube[1] - BIN_Y) < BIN_HALF and BIN_Z[0] < cube[2] < BIN_Z[1])


def is_fall(pelvis_z: float, pelvis_up: float) -> bool:
    """A tick on which the plant counts a fall (once per fall, until a reset)."""
    return pelvis_z < FALL_PELVIS_Z or pelvis_up < FALL_PELVIS_UP


def lift_counts_as_held(lift: float, pelvis_z: float, pelvis_up: float) -> bool:
    """A tick that extends the current lift hold; the plant keeps the longest hold as max_lift_hold_s."""
    return lift >= HOLD_MIN_LIFT and pelvis_z > HOLD_MIN_PELVIS_Z and pelvis_up > HOLD_MIN_PELVIS_UP
