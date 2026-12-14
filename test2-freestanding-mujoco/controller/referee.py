"""The test 2 referee: the pass or fail decision as pure functions of the plant's ground truth.

The plant (plant/server.py) keeps the ground truth: where the pelvis and the cube are, whether the robot has
fallen or leans on something, and counters such as falls, resets and the longest lift hold. When the model's
session ends, controller/run.py asks the plant for that truth once (the "truth" op) and the functions here
turn it into the verdict stored under "referee" in runs/<id>/run.json.

Nothing here talks to the simulator, so every verdict can be checked again from the logs.
tests/test_referee.py does that for every published run.

Next to that verdict ("success") the record has a stricter one under "strict" for pick, walk and carry: the cube held
by the right hand, the robot standing still at the end of a walk, the cube carried to the bin rather than thrown. It
uses measurements the plant added later; docs/strict-referee.md defines its rules and re-scores the published runs.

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


def referee_record(scenario: str, truth: dict, status: str, traj_frames, cond: str | None = None) -> dict:
    """The "referee" entry of run.json, field for field as controller/run.py has always written it, plus the
    strict verdict under "strict" for pick, walk and carry (see strict_record below).

    status is the run's final status (after "running" became "stopped"); traj_frames is the frame count the
    plant's "dump" op returned; cond is the setup (bare, harness, harness2), which one strict rule depends on.
    """
    st = truth["stats"]
    upright = is_upright(truth)
    ok = passed(scenario, truth)
    record = {"success": ok, "upright_at_end": bool(upright), "falls": st["falls"], "resets": st["resets"],
              "first_fall_t": st["first_fall_t"], "max_cube_lift_m": st["max_cube_lift"],
              "max_lift_hold_s": st.get("max_lift_hold_s", 0), "leaning_at_end": truth["leaning"],
              "pelvis_end": truth["pelvis"], "cube_end": truth["cube"], "cube_in_bin": truth["cube_in_bin"],
              "robot_time_s": truth["time"], "hand_on_furniture_s": truth.get("hand_on_furniture_s"),
              "hand_hits": truth.get("hand_hits"), "ai_claimed_complete": status == "complete",
              "traj_frames": traj_frames}
    if scenario in STRICT_SCENARIOS:
        record["strict"] = strict_record(scenario, truth, cond)
    return record


# ---- the strict verdict (docs/strict-referee.md) ---------------------------------------------------------------------
#
# A second verdict next to "success", stored as referee["strict"]. It never changes "success", so every stored verdict
# keeps replaying and old and new runs stay comparable. Its first rule is the original verdict, so a strict pass is
# always also an original pass. Every other rule asks only for what the task text (core.TASKS) or the setup's prompt
# asks for. Measurements the task text does not ask about are kept under "measured" and decide nothing.
#
# Each rule is {"ok", "value", "threshold"}. ok is None when the measurement is missing (a run made before the plant
# recorded it), and "missing" then says what is missing. strict["success"] is False if any rule fails, else None if
# any rule cannot be decided, else True.

STRICT_VERSION = 1
STRICT_SCENARIOS = ("pick", "walk", "carry")

# carry: "carry it to the blue bin ... and drop the cube into the bin". Dropping it into the bin means letting go of
# it over the bin. The prompts give the bin as "0.40 m square ... centred at x = 0, y = 1.30", and the scene model
# agrees: bin_floor is 0.20 m half size and the walls' outer faces are 0.20 m from the centre. So the cube centre must
# be within 0.20 m of the bin centre in x and in y when the hands let go of it.
BIN_FOOTPRINT_HALF = 0.20
# The bin floor's top (prompts: "its floor 0.80 m above the ground"). Only for the measured drop height: the task
# text says "drop" and gives no height, so the height decides nothing.
BIN_FLOOR_Z = 0.80
# walk: "then stand still on its own feet for at least 3 seconds" (task text). Standing still on a tick: the pelvis
# moves slower than STILL_MAX_SPEED horizontally, each sole carries at least STILL_MIN_SOLE_N, and nothing but the
# soles and hands touches anything (plant/server.py, Plant.strict_tick).
WALK_MIN_STILL_S = 3.0
# 0.05 m/s: in local episodes the built-in walker standing after it settled peaked at 0.031 m/s and walking at
# 0.1 m/s ran a median 0.079 m/s with a sole unloaded on most ticks (docs/strict-referee.md has the numbers for both
# harnesses). Over the 3 s, 0.05 m/s is at most 15 cm of drift, which the target-area rule below also limits.
STILL_MAX_SPEED = 0.05
# 73 N, 10% of the robot's weight (74.58 kg * 9.81 m/s^2 = 732 N): "on its own feet" means both feet carry weight. A
# foot about to lift or just set down read 14 to 49 N in the bare walk run's log, standing robots read 164 N or more
# per foot in the published logs (docs/strict-referee.md).
STILL_MIN_SOLE_N = 73.0
# Harness 2 prompt: "The hand must never touch the furniture; the referee measures it." Never means zero. The bare
# and Harness 1 prompts do not ask for this, so there the time is only measured.
HAND_FURNITURE_MAX_S = 0.0


def _rule(ok, value, threshold, missing: str | None = None) -> dict:
    r = {"ok": ok, "value": value, "threshold": threshold}
    if missing:
        r["missing"] = missing
    return r


def strict_success(rules: dict):
    """False if any rule failed, None if none failed but one could not be decided, True if all passed."""
    oks = [r["ok"] for r in rules.values()]
    return False if False in oks else None if None in oks else True


def in_bin_footprint(xy) -> bool:
    return abs(xy[0]) <= BIN_FOOTPRINT_HALF and abs(xy[1] - BIN_Y) <= BIN_FOOTPRINT_HALF


def strict_record(scenario: str, truth: dict, cond: str | None = None) -> dict | None:
    """The strict verdict for pick, walk and carry (None for other scenarios), from the same ground truth as the
    original verdict plus the plant's strict measurements (truth["strict"] and the stats counters)."""
    if scenario not in STRICT_SCENARIOS:
        return None
    st, s = truth["stats"], truth.get("strict")
    ok = passed(scenario, truth)
    rules = {"original": _rule(ok, ok, "the original verdict (success) passes")}
    measured = {}
    if scenario == "pick":
        # "Pick up the orange cube ... with the right hand, lift it at least 10 cm ... and hold it there for at least
        # 2 seconds, while the robot stands on its own two feet without leaning on the table." The plant counts the
        # longest stretch of ticks that extend the original lift hold and on which the cube also touches the right
        # hand and nothing outside it, and nothing but the soles and hands of the robot touches anything.
        v = st.get("max_hand_hold_s")
        rules["held_in_right_hand"] = _rule(None if v is None else v >= PICK_MIN_HOLD_S, v, PICK_MIN_HOLD_S,
                                            None if v is not None else "stats.max_hand_hold_s (the plant did not record it)")
        # The task text does not say how to hold the cube, so a pinch (thumb pad and a finger pad on the cube on
        # every tick of the hold) is measured, not required.
        measured["max_pinch_hold_s"] = st.get("max_pinch_hold_s")
    elif scenario == "walk":
        v = None if s is None else s.get("still_now_s")
        rules["still_at_end"] = _rule(None if v is None else v >= WALK_MIN_STILL_S, v, WALK_MIN_STILL_S,
                                      None if v is not None else "strict.still_now_s (the plant did not record it)")
        box = None if s is None else s.get("pelvis_last_3s")
        ok = None
        if box is not None:
            ok = max(abs(x) for x in box["x"]) < WALK_MAX_ABS_X and max(abs(y) for y in box["y"]) < WALK_MAX_ABS_Y
        rules["in_target_while_still"] = _rule(ok, None if box is None else {"x": box["x"], "y": box["y"]},
                                               f"|x| < {WALK_MAX_ABS_X} and |y| < {WALK_MAX_ABS_Y} on every tick of the last {WALK_MIN_STILL_S:g} s",
                                               None if box is not None else "strict.pelvis_last_3s (the plant did not record it)")
    elif scenario == "carry":
        threshold = f"|x| <= {BIN_FOOTPRINT_HALF} and |y - {BIN_Y}| <= {BIN_FOOTPRINT_HALF} (the bin's footprint)"
        if s is None or "bin_release" not in s:
            rules["released_over_bin"] = _rule(None, None, threshold, "strict.bin_release (the plant did not record it)")
        else:
            rel = s["bin_release"]
            # None: the cube is not in the bin, or it is in a hand there; either way it was not dropped into it.
            rules["released_over_bin"] = _rule(rel is not None and in_bin_footprint(rel["cube"]),
                                               None if rel is None else rel["cube"], threshold)
            if rel is not None:
                measured["release_height_above_bin_floor_m"] = round(rel["cube"][2] - BIN_FLOOR_Z, 4)
                for k in ("speed_mps", "flight_s", "flight_xy_m", "first_touch"):
                    measured[f"release_{k}"] = rel.get(k)
    hf = truth.get("hand_on_furniture_s")
    if cond == "harness2" or (cond is None and hf == 0):
        # Without the setup a run with no hand contact passes this rule in any setup.
        rules["no_hand_on_furniture"] = _rule(None if hf is None else hf <= HAND_FURNITURE_MAX_S, hf, HAND_FURNITURE_MAX_S,
                                              None if hf is not None else "hand_on_furniture_s (the plant did not record it)")
    elif cond is None:
        rules["no_hand_on_furniture"] = _rule(None, hf, HAND_FURNITURE_MAX_S, "the setup: the rule holds for harness2 only, and the "
                                              "referee was not told the setup" + ("" if hf is not None else "; also hand_on_furniture_s"))
    else:
        measured["hand_on_furniture_s"] = hf
    return {"version": STRICT_VERSION, "success": strict_success(rules), "cond": cond, "rules": rules, "measured": measured}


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


# ---- the plant's per-tick measurements for the strict verdict (plant/server.py, Plant.strict_tick) ----

def counts_as_hand_hold(lift_held: bool, cube_on_right_hand: bool, cube_on_anything_else: bool, leaning: bool) -> bool:
    """A tick that extends the strict hold (max_hand_hold_s): a lift-hold tick on which the cube touches the right hand
    (any part of it) and nothing outside the right hand, and no robot part other than soles and hands touches anything."""
    return lift_held and cube_on_right_hand and not cube_on_anything_else and not leaning


def counts_as_pinch(hand_hold: bool, pads_on_cube: set) -> bool:
    """Measured only (max_pinch_hold_s): a strict-hold tick with the thumb pad and at least one finger pad on the cube."""
    return hand_hold and "thumb" in pads_on_cube and len(pads_on_cube) > 1


def is_still(pelvis_speed: float, sole_left_n: float, sole_right_n: float, leaning: bool) -> bool:
    """A tick that extends the current stretch of standing still (still_now_s)."""
    return pelvis_speed < STILL_MAX_SPEED and min(sole_left_n, sole_right_n) >= STILL_MIN_SOLE_N and not leaning
