"""The strict verdict in controller/referee.py (referee["strict"], docs/strict-referee.md).

1. Every strict rule around its threshold, with the measurement missing, and how the rules combine.
2. The plant (plant/server.py) and referee.py use the same per-tick rules and numbers.
3. The published runs: their stored verdicts are untouched, and their strict re-score from the recorded data is
   pinned, together with the log lines docs/strict-referee.md uses where the recorded ground truth is not enough.

Real episodes with the simulator are in test_strict_episodes.py (they need MuJoCo and are skipped without it).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys

import pytest
from _repo import ROOT, RUN_DIRS2, SCHEMAS, TEST2, load_run
from jsonschema import Draft202012Validator

from test_referee import REFEREED, final_truth, ref, truth

DOC = ROOT / "docs" / "strict-referee.md"


def strict_truth(still=4.0, box=((-0.01, 0.01), (-0.02, 0.02)), bin_release=((0.0, 1.30, 1.02),), hand_hold=2.5,
                 pinch=2.5, furniture=0.0, scenario_extra=None, **kw):
    """A ground truth with the plant's strict measurements; None for a measurement leaves it out."""
    t = truth(**kw)
    t["stats"].update({"max_hand_hold_s": hand_hold, "max_pinch_hold_s": pinch})
    if hand_hold is None:
        t["stats"].pop("max_hand_hold_s")
    s = {"hand_hold_now_s": 0.0, "still_now_s": still, "cube_in_hand": False, "last_release": None}
    if box is not None:
        s["pelvis_last_3s"] = {"x": list(box[0]), "y": list(box[1]), "ticks": 150}
    if bin_release is not None:
        rel = bin_release[0]
        s["bin_release"] = None if rel is None else {"t": 10.0, "cube": list(rel), "speed_mps": 0.1, "flight_s": 0.18,
                                                      "flight_xy_m": 0.002, "first_touch": "bin_floor"}
    if still is None:
        s.pop("still_now_s")
    t["strict"] = s
    if furniture is not None:
        t["hand_on_furniture_s"] = furniture
    t.update(scenario_extra or {})
    return t


def rule(scenario, t, name, cond="harness2"):
    return ref.strict_record(scenario, t, cond)["rules"][name]["ok"]


# ---- 1. the rules around their thresholds ---------------------------------------------------------------------------

def test_pick_needs_2_s_held_in_the_right_hand():
    assert rule("pick", strict_truth(hand_hold=2.0), "held_in_right_hand") is True
    assert rule("pick", strict_truth(hand_hold=1.99), "held_in_right_hand") is False
    assert rule("pick", strict_truth(hand_hold=0.0), "held_in_right_hand") is False      # lifted, but not by the right hand
    assert rule("pick", strict_truth(hand_hold=None), "held_in_right_hand") is None      # plant from before the rule
    # the grip is measured, not required: a 2 s hold with no pinch at all still passes
    r = ref.strict_record("pick", strict_truth(hand_hold=2.0, pinch=0.0), "bare")
    assert r["success"] is True and r["measured"]["max_pinch_hold_s"] == 0.0


def test_walk_needs_3_s_still_at_the_end_inside_the_target():
    assert rule("walk", strict_truth(still=3.0), "still_at_end") is True
    assert rule("walk", strict_truth(still=2.98), "still_at_end") is False
    assert rule("walk", strict_truth(still=None), "still_at_end") is None
    inside = ((-0.1499, 0.1499), (-0.1999, 0.1999))
    assert rule("walk", strict_truth(box=inside), "in_target_while_still") is True
    for box in (((-0.15, 0.0), (0.0, 0.0)), ((0.0, 0.15), (0.0, 0.0)), ((0.0, 0.0), (-0.2, 0.0)), ((0.0, 0.0), (0.0, 0.2))):
        assert rule("walk", strict_truth(box=box), "in_target_while_still") is False, box
    assert rule("walk", strict_truth(box=None), "in_target_while_still") is None


def test_carry_needs_the_release_over_the_bin_footprint():
    for xy in ((0.0, 1.30), (0.20, 1.30), (-0.20, 1.30), (0.0, 1.10), (0.0, 1.50), (0.20, 1.50)):
        assert rule("carry", strict_truth(bin_release=((xy[0], xy[1], 1.02),)), "released_over_bin") is True, xy
    for xy in ((0.2001, 1.30), (-0.2001, 1.30), (0.0, 1.0999), (0.0, 1.5001), (0.02, 0.849)):  # the last: the bare throw
        assert rule("carry", strict_truth(bin_release=((xy[0], xy[1], 1.02),)), "released_over_bin") is False, xy
    assert rule("carry", strict_truth(bin_release=(None,)), "released_over_bin") is False   # never let go in or over the bin
    assert rule("carry", strict_truth(bin_release=None), "released_over_bin") is None        # plant from before the rule
    # the drop height is measured, not required (the task text says "drop" and gives no height)
    high = ref.strict_record("carry", strict_truth(bin_release=((0.0, 1.30, 1.60),)), "bare")
    assert high["success"] is True and high["measured"]["release_height_above_bin_floor_m"] == 0.8


def test_hand_on_furniture_counts_in_harness2_only():
    for scenario in ("pick", "walk", "carry"):
        assert rule(scenario, strict_truth(furniture=0.0), "no_hand_on_furniture", "harness2") is True
        assert rule(scenario, strict_truth(furniture=0.02), "no_hand_on_furniture", "harness2") is False   # one tick
        assert rule(scenario, strict_truth(furniture=None), "no_hand_on_furniture", "harness2") is None
        for cond in ("bare", "harness"):
            r = ref.strict_record(scenario, strict_truth(furniture=11.1), cond)
            assert "no_hand_on_furniture" not in r["rules"] and r["measured"]["hand_on_furniture_s"] == 11.1
            assert r["success"] is True
        # without the setup: no contact passes in every setup, contact cannot be decided
        assert rule(scenario, strict_truth(furniture=0.0), "no_hand_on_furniture", None) is True
        assert rule(scenario, strict_truth(furniture=0.74), "no_hand_on_furniture", None) is None
        assert rule(scenario, strict_truth(furniture=None), "no_hand_on_furniture", None) is None


def test_the_original_verdict_is_the_first_strict_rule():
    for scenario, t in (("pick", strict_truth(hold=1.0)), ("walk", strict_truth(x=0.3)), ("carry", strict_truth(in_bin=False)),
                        ("pick", strict_truth(fallen=True))):
        r = ref.strict_record(scenario, t, "harness2")
        assert list(r["rules"])[0] == "original" and r["rules"]["original"]["ok"] is False and r["success"] is False
    for scenario in ("pick", "walk", "carry"):
        assert ref.strict_record(scenario, strict_truth(), "harness2")["success"] is True


def test_strict_success_is_three_valued():
    ok, no, unknown = {"ok": True}, {"ok": False}, {"ok": None}
    assert ref.strict_success({"a": ok, "b": ok}) is True
    assert ref.strict_success({"a": ok, "b": unknown}) is None
    assert ref.strict_success({"a": unknown, "b": no}) is False
    assert ref.strict_record("carry", strict_truth(bin_release=None, in_bin=False), "bare")["success"] is False
    assert ref.strict_record("carry", strict_truth(bin_release=None), "bare")["success"] is None


def test_record_shape_and_no_strict_block_for_stand():
    r = ref.referee_record("carry", strict_truth(), "complete", 10, cond="harness2")
    s = r["strict"]
    assert list(r)[-1] == "strict" and s["version"] == ref.STRICT_VERSION and s["cond"] == "harness2"
    assert all(set(v) <= {"ok", "value", "threshold", "missing"} for v in s["rules"].values())
    assert "strict" not in ref.referee_record("stand", strict_truth(), "complete", 10, cond="harness2")
    assert ref.strict_record("stand", strict_truth()) is None
    json.dumps(r)                                     # run.json is JSON


def test_a_run_json_with_a_strict_block_matches_the_schema():
    v = Draft202012Validator(json.loads((SCHEMAS / "run-test2.schema.json").read_text()))
    run = json.loads(json.dumps(load_run(RUN_DIRS2[0])))
    t = strict_truth()
    run["referee"] = ref.referee_record("carry", t, "complete", 10, cond="harness2")
    run["steps"][-1]["truth_after"]["stats"] = t["stats"]          # stats now has the two strict hold counters
    assert [e.message for e in v.iter_errors(run)] == []
    for scenario, cond, tt in (("pick", None, strict_truth(furniture=0.5)), ("walk", "bare", strict_truth(still=None, box=None)),
                               ("carry", "harness", strict_truth(bin_release=(None,)))):
        run["referee"] = ref.referee_record(scenario, tt, "stopped", None, cond=cond)
        assert [e.message for e in v.iter_errors(run)] == [], (scenario, cond)
    run["referee"]["strict"]["rules"]["original"]["ok"] = "yes"
    assert list(v.iter_errors(run))


# ---- 2. the plant and the referee use the same rules ------------------------------------------------------------------

SERVER = (TEST2 / "plant" / "server.py").read_text()


def test_plant_constants_match_the_referee():
    found = dict(re.findall(r"^    (STILL_MAX_SPEED|STILL_MIN_SOLE_N|WINDOW_TICKS) = ([0-9.]+)", SERVER, re.M))
    assert float(found["STILL_MAX_SPEED"]) == ref.STILL_MAX_SPEED
    assert float(found["STILL_MIN_SOLE_N"]) == ref.STILL_MIN_SOLE_N
    assert int(found["WINDOW_TICKS"]) * 0.02 == pytest.approx(ref.WALK_MIN_STILL_S)


def test_plant_per_tick_rules_match_the_referee():
    snippets = {
        "held = ok and right and not other and not self.leaning()": "counts_as_hand_hold",
        'pinch = held and "thumb" in pads and len(pads) > 1': "counts_as_pinch",
        "still = speed < self.STILL_MAX_SPEED and min(sole.values()) >= self.STILL_MIN_SOLE_N and not self.leaning()": "is_still",
        # the cube's entry into the bin uses the plant's own in-bin rule (referee.cube_in_bin)
        "in_bin = bool(abs(d.xpos[self.cube][0]) < 0.19 and abs(d.xpos[self.cube][1] - 1.30) < 0.19 and 0.78 < d.xpos[self.cube][2] < 0.95)":
            "cube_in_bin",
    }
    for snippet, fn in snippets.items():
        assert snippet in SERVER, f"plant/server.py changed: {snippet!r} not found; update controller/referee.py ({fn})"
    assert ref.counts_as_hand_hold(True, True, False, False)
    assert not ref.counts_as_hand_hold(True, True, True, False)       # also touching the table, the bin or the left hand
    assert not ref.counts_as_hand_hold(True, False, True, False)      # held by the left hand only
    assert not ref.counts_as_hand_hold(True, True, False, True)       # leaning during the hold
    assert not ref.counts_as_hand_hold(False, True, False, False)     # not 10 cm up, or the pelvis low or tilted
    assert ref.counts_as_pinch(True, {"thumb", "index"}) and not ref.counts_as_pinch(True, {"index", "middle"})
    assert not ref.counts_as_pinch(True, {"thumb"}) and not ref.counts_as_pinch(False, {"thumb", "index"})
    assert ref.is_still(0.0499, 73.0, 400.0, False)
    assert not ref.is_still(0.05, 400.0, 400.0, False)
    assert not ref.is_still(0.0, 72.9, 660.0, False)                  # one foot about to lift or just set down
    assert not ref.is_still(0.0, 360.0, 360.0, True)                  # leaning on something


# ---- 3. the published runs ---------------------------------------------------------------------------------------------

def rescore(run: dict) -> dict:
    """The strict verdict from what a published run recorded: the last step's ground truth, plus the stored
    hand_on_furniture_s (the plant's counter, kept only in the referee block) and the run's setup."""
    t = final_truth(run)
    t["hand_on_furniture_s"] = run["referee"].get("hand_on_furniture_s")
    return ref.strict_record(run["scenario"], t, run["cond"])


# From the recorded ground truth alone: (strict success, the rules that fail, the rules that cannot be decided).
# docs/strict-referee.md adds what the program logs show for the carry releases.
EXPECTED = {
    "20261115-192310-bare-pick-opus-1": (None, [], ["held_in_right_hand"]),
    "20261115-192314-bare-walk-opus-1": (None, [], ["still_at_end", "in_target_while_still"]),
    "20261115-194710-harness-pick-opus-1": (None, [], ["held_in_right_hand"]),
    "20261115-194715-harness-walk-opus-1": (None, [], ["still_at_end", "in_target_while_still"]),
    "20261115-195058-harness-carry-opus-1": (False, ["original"], ["released_over_bin"]),
    "20261115-201514-bare-carry-opus-1": (None, [], ["released_over_bin"]),
    "20261115-211824-h2-pick-fable-1": (None, [], ["held_in_right_hand", "no_hand_on_furniture"]),
    "20261115-211929-h2-walk-fable-1": (False, ["original"], ["still_at_end", "in_target_while_still", "no_hand_on_furniture"]),
    "20261115-214114-h2-pick-fable-2": (None, [], ["held_in_right_hand"]),
    "20261115-214121-h2-carry-fable-2": (False, ["no_hand_on_furniture"], ["released_over_bin"]),
    "20261211-215222-astra63-carry-low": (None, [], ["released_over_bin"]),
    "20261211-215243-astra63-carry-medium": (False, ["no_hand_on_furniture"], ["released_over_bin"]),
    "20261211-215305-astra63-carry-high": (False, ["no_hand_on_furniture"], ["released_over_bin"]),
    "20261211-215451-astra63-carry-xhigh": (False, ["no_hand_on_furniture"], ["released_over_bin"]),
    "20261211-215555-astra63-carry-max": (None, [], ["released_over_bin"]),
}


def test_published_runs_have_no_strict_block_and_their_verdicts_stay():
    for d in RUN_DIRS2:
        r = load_run(d).get("referee")
        assert r is None or "strict" not in r, d.name


@pytest.mark.parametrize("run_dir", REFEREED, ids=lambda p: p.name)
def test_rescore_of_the_published_runs(run_dir):
    run = load_run(run_dir)
    s = rescore(run)
    failing = [k for k, v in s["rules"].items() if v["ok"] is False]
    unknown = [k for k, v in s["rules"].items() if v["ok"] is None]
    assert (s["success"], failing, unknown) == EXPECTED[run_dir.name]
    assert s["rules"]["original"]["ok"] is run["referee"]["success"]


def test_rescore_covers_every_refereed_run():
    assert sorted(EXPECTED) == sorted(d.name for d in REFEREED)


# Log lines docs/strict-referee.md relies on for the carry releases, which the plant did not record then.
LOG_EVIDENCE = {
    # the bare carry: the left hand's pinch point (program's own forward kinematics) when it opened, and its farthest y
    ("20261115-201514-bare-carry-opus-1", 47): [
        "RELEASED (452.14, 1.45, 1.494, 3.08, [0.02, 0.849, 1.113], [0.18, 0.92, 2.08], np.float64(1.33), np.float64(0.113))",
        "(452.34, 2.01, 2.017, 2.28, [0.074, 0.912, 1.432], [0.0, -0.05, 1.43], np.float64(0.885), np.float64(0.076))",
    ],
    # Harness 2 place_in_box: where the harness had the cube right before it opened the hand
    ("20261115-214121-h2-carry-fable-2", 21): ["'object_was_at': [-0.006, 1.171, 1.014]"],
    ("20261211-215222-astra63-carry-low", 12): ["'object_was_at': [0.009, 1.442, 1.018]"],
    ("20261211-215243-astra63-carry-medium", 5): ["'object_was_at': [-0.13, 1.175, 1.014]"],
    ("20261211-215305-astra63-carry-high", 13): ["'object_was_at': [-0.0, 1.436, 1.016]"],
    ("20261211-215451-astra63-carry-xhigh", 12): ["'object_was_at': [-0.046, 1.309, 1.018]"],
    ("20261211-215555-astra63-carry-max", 6): ["'object_was_at': [-0.121, 1.189, 1.015]"],
}


def test_log_lines_the_doc_uses_are_in_the_logs():
    for (name, n), lines in LOG_EVIDENCE.items():
        out = (TEST2 / "runs" / name / f"step-{n:03d}" / "output.txt").read_text()
        for line in lines:
            assert line in out, (name, n, line)
        run = load_run(TEST2 / "runs" / name)
        cube = run["steps"][n - 1]["truth_after"]["cube"]
        assert ref.cube_in_bin(cube) and not ref.cube_in_bin(run["steps"][n - 2]["truth_after"]["cube"])  # this step dropped it in


def test_the_bare_throw_released_short_of_the_bin():
    """The farthest the bare run's left hand got toward the bin during its throw (y = 0.912) is 0.19 m short of the
    footprint (y = 1.10), wherever the cube left it."""
    out = (TEST2 / "runs" / "20261115-201514-bare-carry-opus-1" / "step-047" / "output.txt").read_text()
    # the swing log: (time, ..., pinch point [x, y, z], pinch velocity, landing estimate), every other tick
    ys = [float(m) for m in re.findall(r"^\(45[12]\.\d+, [^\[]*\[[-0-9.]+, ([-0-9.]+), [-0-9.]+\]", out, re.M)]
    assert len(ys) == 19 and max(ys) == 0.912
    assert not ref.in_bin_footprint((0.074, max(ys)))


def test_the_doc_names_every_published_run_and_the_thresholds():
    doc = DOC.read_text()
    for d in RUN_DIRS2:
        assert d.name in doc, d.name
    for number in ("0.20 m", "2.0 s", "3.0 s", "0.05 m/s", "73 N"):
        assert number in doc, number
    assert "\u2014" not in doc          # no em dashes


# ---- the log browser ---------------------------------------------------------------------------------------------------

def test_log_browser_shows_a_strict_verdict_only_where_there_is_one():
    spec = importlib.util.spec_from_file_location("_bench_build_site", ROOT / "tools" / "build_site.py")
    site = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = site                    # its dataclasses look their module up while it loads
    spec.loader.exec_module(site)
    r = ref.referee_record("carry", strict_truth(furniture=0.5), "complete", 10, cond="harness2")
    html = site.strict_html(r)
    assert "Strict verdict" in html and "FAIL" in html and "no_hand_on_furniture" in html and "released_over_bin" in html
    r = ref.referee_record("pick", strict_truth(hand_hold=None), "complete", 10, cond="bare")
    assert "CANNOT BE DECIDED" in site.strict_html(r) and "stats.max_hand_hold_s" in site.strict_html(r)
    assert site.strict_html(load_run(REFEREED[0])["referee"]) == ""
    assert site.strict_html(None) == ""
