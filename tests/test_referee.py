"""controller/referee.py: the test 2 verdict as pure functions.

1. It decides exactly like the code it replaces. Frozen copies of that code (controller/run.py and
   plant/server.py at commit 7cc977f) are compared with it over a grid of ground-truth values around every threshold.
2. Replay: for every published run, the ground truth recorded after the last program, fed through referee.py,
   gives back the verdict stored in run.json.
"""
from __future__ import annotations

import itertools

import pytest
from _repo import RUN_DIRS2, TEST2, load_run, module

ref = module("referee")


# ---- frozen copies of the original inline code -------------------------------------------------------------------

def original_run_py(scenario, truth, status="complete", frames=7):
    """controller/run.py lines 80-93 at 7cc977f, with a.scenario, data["status"] and dump.get("frames") as arguments."""
    st = truth["stats"]
    upright = (not truth["fallen_now"]) and truth["pelvis_up"] > 0.95 and truth["pelvis"][2] > 0.85
    if scenario == "pick":
        ok = st.get("max_lift_hold_s", 0) >= 2.0 and upright and not truth["leaning"]
    elif scenario == "walk":
        ok = upright and abs(truth["pelvis"][0]) < 0.15 and abs(truth["pelvis"][1]) < 0.20 and not truth["leaning"]
    elif scenario == "carry":
        ok = truth["cube_in_bin"] and upright
    else:
        ok = upright and st["falls"] == 0
    return {"success": bool(ok), "upright_at_end": bool(upright), "falls": st["falls"], "resets": st["resets"],
            "first_fall_t": st["first_fall_t"], "max_cube_lift_m": st["max_cube_lift"], "max_lift_hold_s": st.get("max_lift_hold_s", 0),
            "leaning_at_end": truth["leaning"], "pelvis_end": truth["pelvis"], "cube_end": truth["cube"], "cube_in_bin": truth["cube_in_bin"],
            "robot_time_s": truth["time"], "hand_on_furniture_s": truth.get("hand_on_furniture_s"), "hand_hits": truth.get("hand_hits"), "ai_claimed_complete": status == "complete", "traj_frames": frames}


def original_cube_in_bin(c):
    """plant/server.py Plant.truth, with d.xpos[self.cube] as c."""
    return bool(abs(c[0]) < 0.19 and abs(c[1] - 1.30) < 0.19 and 0.78 < c[2] < 0.95)


def original_tick_rules(z, up, lift):
    """plant/server.py Plant.tick: (counts as a fall, extends the lift hold)."""
    return (z < 0.55 or up < 0.5), (lift >= 0.10 and z > 0.80 and up > 0.90)


# ---- equivalence over a grid ---------------------------------------------------------------------------------------

def truth(fallen=False, up=1.0, x=0.0, y=0.0, z=1.0, leaning=(), hold=5.0, in_bin=True, falls=0, extra=None):
    stats = {"resets": 1, "falls": falls, "ticks": 100, "camera": 0, "first_fall_t": None, "max_cube_lift": 0.12}
    if hold is not None:
        stats["max_lift_hold_s"] = hold
    t = {"fallen_now": fallen, "pelvis_up": up, "pelvis": [x, y, z], "leaning": list(leaning), "stats": stats,
         "cube": [0.4, -0.17, 1.1], "cube_in_bin": in_bin, "time": 2.0}
    t.update(extra or {})
    return t


GRID = list(itertools.product(
    [False, True],                                   # fallen_now
    [0.5, 0.95, 0.9500001, 1.0],                     # pelvis_up
    [-0.15, -0.1499, 0.0, 0.15, 0.3],                # pelvis x
    [-0.2, -0.1999, 0.0, 0.2],                       # pelvis y
    [0.6, 0.85, 0.8500001, 1.0],                     # pelvis z
    [(), ("torso_link on table_top",)],              # leaning
    [None, 1.99, 2.0, 7.5],                          # max_lift_hold_s (None = not yet in the stats)
    [False, True],                                   # cube_in_bin
    [0, 2],                                          # falls
))


@pytest.mark.parametrize("scenario", ["pick", "walk", "carry", "stand", "anything-else"])
def test_same_verdict_as_the_original_code_on_a_grid(scenario):
    for fallen, up, x, y, z, leaning, hold, in_bin, falls in GRID:
        t = truth(fallen, up, x, y, z, leaning, hold, in_bin, falls)
        want = original_run_py(scenario, t)
        assert ref.passed(scenario, t) is want["success"], (scenario, t)
        assert ref.is_upright(t) == want["upright_at_end"], t


@pytest.mark.parametrize("status", ["complete", "failed", "stopped"])
def test_referee_record_is_identical_including_key_order(status):
    """The original fields are unchanged and in order. The only addition is the strict verdict, as the last key, for
    pick, walk and carry (tests/test_strict_referee.py)."""
    extra = {"hand_on_furniture_s": 1.5, "hand_hits": ["left_index_DP on bin_wall1"]}
    for t in (truth(), truth(fallen=True, hold=None), truth(extra=extra)):
        for scenario in ("pick", "walk", "carry", "stand"):
            got = ref.referee_record(scenario, t, status, 1234)
            want = original_run_py(scenario, t, status, 1234)
            if scenario != "stand":
                assert list(got)[-1] == "strict"
                got = {k: v for k, v in got.items() if k != "strict"}
            assert got == want and list(got) == list(want)


def test_missing_truth_fields_fail_the_same_way():
    for scenario in ("pick", "walk", "carry", "stand"):
        for missing in ("stats", "fallen_now"):
            t = {k: v for k, v in truth().items() if k != missing}
            with pytest.raises(KeyError):
                original_run_py(scenario, t)
            with pytest.raises(KeyError):
                ref.passed(scenario, t)


def test_plant_rules_match_the_original_code():
    for c in itertools.product([-0.19, -0.1899, 0.0, 0.19], [1.11, 1.1101, 1.30, 1.4899, 1.49], [0.78, 0.7801, 0.9, 0.95]):
        assert ref.cube_in_bin(c) == original_cube_in_bin(c), c
    for z, up, lift in itertools.product([0.5, 0.55, 0.8, 0.8000001, 1.0], [0.4, 0.5, 0.9, 0.9000001, 1.0], [0.0999, 0.10, 0.2]):
        assert (ref.is_fall(z, up), ref.lift_counts_as_held(lift, z, up)) == original_tick_rules(z, up, lift)
    assert ref.cube_bottom_above_table(1.125) == 1.125 - 0.025 - 1.00


# ---- readable spot checks ------------------------------------------------------------------------------------------

def test_thresholds_in_words():
    assert ref.passed("pick", truth(hold=2.0))
    assert not ref.passed("pick", truth(hold=1.99))
    assert not ref.passed("pick", truth(hold=None))               # never held
    assert not ref.passed("pick", truth(leaning=["pelvis on table_top"]))
    assert not ref.passed("pick", truth(fallen=True))
    assert not ref.passed("walk", truth(x=-0.15))                 # 15 cm short is a fail, 14.99 cm a pass
    assert ref.passed("walk", truth(x=-0.1499))
    assert not ref.passed("walk", truth(y=0.2))
    assert not ref.passed("carry", truth(in_bin=False))
    assert not ref.passed("carry", truth(up=0.95))                # leaning more than about 18 degrees
    assert ref.passed("carry", truth(falls=3))                    # falls on the way do not matter for carry
    assert not ref.passed("stand", truth(falls=1))
    assert ref.cube_in_bin([0.0, 1.30, 0.85]) and not ref.cube_in_bin([0.0, 1.30, 1.0])   # resting in it, not above it


def test_constants_still_match_plant_server_source():
    """referee.py repeats the plant's rules; if plant/server.py changes them, referee.py must change too."""
    src = (TEST2 / "plant" / "server.py").read_text()
    snippets = {
        "abs(d.xpos[self.cube][0]) < 0.19 and abs(d.xpos[self.cube][1] - 1.30) < 0.19 and 0.78 < d.xpos[self.cube][2] < 0.95":
            (ref.BIN_HALF, ref.BIN_Y, ref.BIN_Z) == (0.19, 1.30, (0.78, 0.95)),
        "(z < 0.55 or up < 0.5)": (ref.FALL_PELVIS_Z, ref.FALL_PELVIS_UP) == (0.55, 0.5),
        "ok = lift >= 0.10 and z > 0.80 and up > 0.90":
            (ref.HOLD_MIN_LIFT, ref.HOLD_MIN_PELVIS_Z, ref.HOLD_MIN_PELVIS_UP) == (0.10, 0.80, 0.90),
        "lift = float(d.xpos[self.cube][2]) - 0.025 - 1.00": (ref.CUBE_HALF, ref.TABLE_TOP_Z) == (0.025, 1.00),
    }
    for snippet, constants_match in snippets.items():
        assert snippet in src, f"plant/server.py changed: {snippet!r} not found; update controller/referee.py"
        assert constants_match, snippet


# ---- replay of the published runs ----------------------------------------------------------------------------------

REFEREED = [d for d in RUN_DIRS2 if "referee" in load_run(d)]


def final_truth(run: dict) -> dict:
    """The ground truth after the last program (core.py keeps these fields per step), plus the two fields it
    does not keep: cube_in_bin (recomputed from the cube position) and the robot time."""
    last = run["steps"][-1]
    t = dict(last["truth_after"])
    t["cube_in_bin"] = ref.cube_in_bin(t["cube"])
    t["time"] = last["robot_time_after"]
    return t


@pytest.mark.parametrize("run_dir", REFEREED, ids=lambda p: p.name)
def test_last_recorded_truth_is_the_referees_truth(run_dir):
    """Nothing moves the robot after the last program, so the referee saw the same state core.py recorded."""
    run = load_run(run_dir)
    r, t = run["referee"], run["steps"][-1]["truth_after"]
    st = t["stats"]
    assert (r["pelvis_end"], r["cube_end"], r["leaning_at_end"]) == (t["pelvis"], t["cube"], t["leaning"])
    assert (r["falls"], r["resets"], r["first_fall_t"]) == (st["falls"], st["resets"], st["first_fall_t"])
    assert (r["max_cube_lift_m"], r["max_lift_hold_s"]) == (st["max_cube_lift"], st.get("max_lift_hold_s", 0))
    assert r["robot_time_s"] == run["steps"][-1]["robot_time_after"]
    # the trajectory dump holds the start pose, one frame per tick and one per reset
    assert r["traj_frames"] == st["ticks"] + st["resets"] + 1
    if "hand_on_furniture_s" in r:
        assert r["hand_on_furniture_s"] == round(st.get("hand_furniture_ticks", 0) * 0.02, 2)


@pytest.mark.parametrize("run_dir", REFEREED, ids=lambda p: p.name)
def test_replaying_the_final_truth_gives_the_stored_verdict(run_dir):
    run = load_run(run_dir)
    stored = run["referee"]
    t = final_truth(run)
    assert ref.cube_in_bin(stored["cube_end"]) == stored["cube_in_bin"]
    assert ref.passed(run["scenario"], t) == stored["success"]
    assert ref.is_upright(t) == stored["upright_at_end"]
    rebuilt = ref.referee_record(run["scenario"], t, run["status"], stored["traj_frames"])
    for key in ("hand_on_furniture_s", "hand_hits"):   # not in the per-step truth; only the two newest runs have them
        rebuilt.pop(key)
    rebuilt.pop("strict")                              # added later; no published run has it (test_strict_referee.py)
    assert "strict" not in stored
    assert rebuilt == {k: v for k, v in stored.items() if k not in ("hand_on_furniture_s", "hand_hits")}


def test_the_replay_covers_every_run_with_a_verdict():
    """15 runs: the 10 November runs and the five GPT-6.3 Astra sweep runs that finished (Codex). The two
    interrupted sweep runs have no verdict to replay."""
    names = [d.name for d in REFEREED]
    assert len(names) == 15
    assert sorted(n.rsplit("-", 1)[-1] for n in names if "-astra63-" in n) == ["high", "low", "max", "medium", "xhigh"]
    assert [d.name for d in RUN_DIRS2 if d not in REFEREED] == [
        "20261115-211818-h2-carry-fable-1", "20261211-215700-astra63-carry-ultra", "20261211-220049-astra63-carry-persistent"]


def test_every_scenario_has_a_pass_and_the_replay_covers_fails():
    verdicts = {(load_run(d)["scenario"], load_run(d)["referee"]["success"]) for d in REFEREED}
    assert {("pick", True), ("walk", True), ("carry", True), ("walk", False), ("carry", False)} <= verdicts
