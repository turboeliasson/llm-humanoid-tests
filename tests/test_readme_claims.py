"""The numbers in the README come out of the run logs.

Each test reads the claim from the README text and recomputes it from run.json files, so a README edit or a
changed log shows up here. Where the README and the logs disagree today, the test is marked as an expected failure
(strict) with the file and field that disagree. The README is not changed by these tests.

How the numbers are computed:
  minutes   (last_tool_return - started) / 60: start to the moment the last program's result was back, thinking
            included (_repo.run_minutes). This reproduces every minute figure in the README.
  falls, resets, pass or fail   the "referee" entry of the run.
"""
from __future__ import annotations

import json
import re

import pytest
from _repo import (README, RUN_DIRS1, TEST1, TEST1_PICK_TASK, load_run, prompt_version, run_minutes, runs1, runs2,
                   step_dir)

TEXT = " ".join(README.read_text().split())        # whitespace-normalised, so line wraps do not matter
TEST1_README = " ".join((TEST1 / "README.md").read_text().split())


def claim(pattern: str, text: str = TEXT) -> re.Match:
    m = re.search(pattern, text)
    assert m, f"README no longer says: {pattern}"
    return m


def rounds_to(value: float, shown: str) -> bool:
    """value rounds to the README figure, to as many decimals as the README shows."""
    decimals = len(shown.split(".")[1]) if "." in shown else 0
    return round(value, decimals) == float(shown)


# ================================================================ test 2 results table

SETUPS = {"Bare": "bare", "Harness 1": "harness", "Harness 2": "harness2"}
COLUMNS = {"Pick": "pick", "Walk 1 m": "walk", "Carry to bin": "carry"}
MODELS = {"Opus 5.5": "opus:", "Fable 5.2": "claude-fable-5-2:"}


def results_table() -> list[tuple[str, str, str, str]]:
    """(setup, model, column, cell text) for every cell of the test 2 table."""
    lines = README.read_text().splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith("| Setup | Model |"))
    header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
    assert header[:2] == ["Setup", "Model"] and header[2:] == list(COLUMNS)
    cells = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        row = [c.strip() for c in line.strip().strip("|").split("|")]
        cells += [(row[0], row[1], col, text) for col, text in zip(header[2:], row[2:])]
    return cells


def parse_cell(text: str) -> dict:
    """'pass, 48.8 min, 1 fall, 22 resets' -> verdict, minutes as written, falls, resets, short_cm.
    A count the cell does not mention is 0, as the other cells use it."""
    parts = [p.strip() for p in text.split(",")]
    out = {"verdict": parts[0], "minutes": re.findall(r"\d+(?:\.\d+)?", parts[1]), "falls": 0, "resets": 0,
           "short_cm": None}
    assert parts[0] in ("pass", "fail") and parts[1].endswith(" min"), text
    for p in parts[2:]:
        if m := re.fullmatch(r"(\d+) falls?", p):
            out["falls"] = int(m.group(1))
        elif m := re.fullmatch(r"(\d+) resets?", p):
            out["resets"] = int(m.group(1))
        elif m := re.fullmatch(r"stopped about (\d+) cm short", p):
            out["short_cm"] = int(m.group(1))
        else:
            raise AssertionError(f"unknown phrase {p!r} in table cell {text!r}")
    return out


def cell_runs(setup: str, model: str, column: str) -> list[dict]:
    """The refereed runs of one cell, oldest first."""
    found = [r for r in runs2() if r["cond"] == SETUPS[setup] and r["scenario"] == COLUMNS[column]
             and r["model"].startswith(MODELS[model]) and "referee" in r]
    return sorted(found, key=lambda r: r["started"])


KNOWN_TABLE_MISMATCHES = {
    ("Harness 1", "Walk 1 m"): "README cell 'pass, 12.7 min, 3 falls' has no resets, but "
                               "runs/20261115-194715-harness-walk-opus-1/run.json referee.resets is 3",
    ("Harness 1", "Carry to bin"): "README cell 'fail, 33 min, 10 falls' has no resets, but "
                                   "runs/20261115-195058-harness-carry-opus-1/run.json referee.resets is 13",
}


def table_params():
    for setup, model, column, text in results_table():
        marks = []
        if (setup, column) in KNOWN_TABLE_MISMATCHES:
            marks = [pytest.mark.xfail(strict=True, reason=KNOWN_TABLE_MISMATCHES[(setup, column)])]
        yield pytest.param(setup, model, column, text, marks=marks, id=f"{setup}-{column}".replace(" ", "_"))


def test_table_has_nine_cells():
    assert len(results_table()) == 9


@pytest.mark.parametrize("setup,model,column,text", list(table_params()))
def test_table_cell_matches_run_logs(setup, model, column, text):
    want = parse_cell(text)
    runs = cell_runs(setup, model, column)
    assert len(runs) == len(want["minutes"]), f"{len(runs)} refereed runs for this cell, the README shows {len(want['minutes'])}"
    for run, shown in zip(runs, want["minutes"]):
        r = run["referee"]
        assert ("pass" if r["success"] else "fail") == want["verdict"], run["id"]
        assert rounds_to(run_minutes(run), shown), (run["id"], round(run_minutes(run), 2), shown)
        assert r["falls"] == want["falls"], (run["id"], "falls", r["falls"])
        assert r["resets"] == want["resets"], (run["id"], "resets", r["resets"])
        if want["short_cm"] is not None:
            x = r["pelvis_end"][0]           # the target is x = 0, in front of the table
            assert x < 0 and abs(-x * 100 - want["short_cm"]) < 1.0, (run["id"], x)


@pytest.mark.xfail(strict=True, reason="README says 'One run per cell', but Harness 2 pick has two refereed runs "
                   "(h2-pick-fable-1 and -2, both shown in the table) and Harness 2 carry has two Fable runs: "
                   "runs/20261115-211818-h2-carry-fable-1/run.json has status stopped_by_operator, no referee, and is "
                   "not mentioned in the README. (Harness 2 carry also has the seven December GPT-6.3 Astra sweep runs, "
                   "which docs/astra-6.3-effort-sweep.md reports.)")
def test_one_run_per_cell():
    claim(r"One run per cell\.")
    for setup, model, column, _ in results_table():
        runs = [r for r in runs2() if r["cond"] == SETUPS[setup] and r["scenario"] == COLUMNS[column]]
        assert len(runs) == 1, (setup, column, [r["id"] for r in runs])


def sweep_doc_runs() -> set[str]:
    """Run folders named in the results table of docs/astra-6.3-effort-sweep.md."""
    text = (README.parent / "docs" / "astra-6.3-effort-sweep.md").read_text()
    block = text.split("<!-- effort-sweep-table:start -->", 1)[1].split("<!-- effort-sweep-table:end -->", 1)[0]
    return set(re.findall(r"^\|.*\| `([0-9]{8}-[0-9]{6}-[^`]+)` \|$", block, re.M))


def test_every_test2_run_is_either_in_the_table_or_has_no_verdict():
    """No refereed run is left out: the November runs are in the README table, the December GPT-6.3 Astra sweep is
    in the table of docs/astra-6.3-effort-sweep.md (all seven sweep runs, with or without a verdict)."""
    shown = {r["id"] for s, m, c, _ in results_table() for r in cell_runs(s, m, c)}
    sweep = sweep_doc_runs()
    for run in runs2():
        if run["model"].startswith("gpt-6.3-astra:"):
            assert run["id"] in sweep, run["id"]
        else:
            assert run["id"] in shown or "referee" not in run, run["id"]
    assert len(sweep) == 8                      # seven sweep runs and the Fable baseline


def test_opus_and_fable_never_shared_a_setup():
    claim(r"Opus and Fable never ran in the same setup in test 2")
    opus = {r["cond"] for r in runs2() if r["model"].startswith("opus:")}
    fable = {r["cond"] for r in runs2() if r["model"].startswith("claude-fable-")}
    assert opus and fable and not opus & fable


def test_bare_carry_threw_the_cube_from_where_it_stood():
    """'In the bare carry run it ended up ... throwing it into the bin from where it stood.' The cube ends in the
    bin 1.3 m to the left while the pelvis is still at the start, out of arm's reach of the bin."""
    claim(r"throwing it into the bin from where it stood")
    [run] = [r for r in runs2() if r["cond"] == "bare" and r["scenario"] == "carry"]
    r = run["referee"]
    assert r["success"] and r["cube_in_bin"]
    assert abs(r["pelvis_end"][0]) < 0.1 and abs(r["pelvis_end"][1]) < 0.1
    assert r["cube_end"][1] - r["pelvis_end"][1] > 1.2


def test_test2_run_log_files_are_as_described():
    claim(r"Test 2: `run.json`, `agent_transcript.jsonl` \(the full Claude Code session, stream-json\), and per program "
          r"`step-NNN/code.py`, `output.txt` and any camera frames the model asked for\.")
    for run in runs2():
        if run["model"].startswith("gpt-"):
            continue        # Codex runs: described in docs/astra-6.3-effort-sweep.md, tests/test_effort_sweep_doc.py
        d = README.parent / "test2-freestanding-mujoco" / "runs" / run["id"]
        assert (d / "run.json").is_file() and (d / "agent_transcript.jsonl").is_file()
        assert json.loads((d / "agent_transcript.jsonl").read_text().splitlines()[0])["type"] == "system"
        for s in run["steps"]:
            sd = step_dir(d, s["n"])
            assert (sd / "code.py").is_file() and (sd / "output.txt").is_file()
            assert all((sd / im).is_file() for im in s["images"])


# ================================================================ test 1 claims

def family(run: dict) -> str:
    backend, model = run["model"].split(":")[:2]
    if model == "opus":
        return "opus"
    if "astra" in model:
        return "astra"
    if "gemini" in model:
        return "gemini"
    raise AssertionError(run["model"])


def pick_runs(fam: str, version: str | None = None) -> list[dict]:
    """Pick-the-cube runs of one model with a verdict, prompt v1 (system.md) or v2 (system_v2.md), oldest first.
    The 'whole hand' run (system_v3_fullhand.md) had a different task and is not one of them."""
    out = [r for r in runs1() if r["task"] == TEST1_PICK_TASK and family(r) == fam and "referee" in r
           and prompt_version(r) in ("system.md", "system_v2.md")]
    if version:
        out = [r for r in out if prompt_version(r) == version]
    return sorted(out, key=lambda r: r["started"])


def test_75_actuated_joints():
    n = int(claim(r"(\d+) actuated joints").group(1))
    k1 = json.loads((TEST1 / "controller" / "model" / "h2plus_kinematics.json").read_text())
    k2 = json.loads((README.parent / "test2-freestanding-mujoco" / "model" / "kinematics.json").read_text())
    assert sum(j["type"] == "REVOLUTE" for j in k1["joints"]) == n
    assert len(k2["motors"]) == n


def test_opus_passed_all_its_pick_runs():
    m = claim(r"Claude Opus 5\.5 passed (\d+) of (\d+)\.")
    runs = pick_runs("opus")
    assert len(runs) == int(m.group(2))
    assert sum(r["referee"]["success"] for r in runs) == int(m.group(1))


def fastest_opus_run() -> dict:
    return min(pick_runs("opus"), key=run_minutes)


def test_fastest_opus_run_minutes_programs_and_thinking():
    m = claim(r"The fastest run took ([\d.]+) minutes for \d+ seconds of robot motion \((\d+) programs, (\d+) minutes of thinking\)")
    run = fastest_opus_run()
    assert run["id"] == "20261103-132659-opus-5.5-xhigh-h1"
    assert rounds_to(run_minutes(run), m.group(1))
    assert len(run["steps"]) == int(m.group(2))
    assert rounds_to(sum(s["llm_wall_s"] for s in run["steps"]) / 60, m.group(3))


@pytest.mark.xfail(strict=True, reason="README says 29 seconds of robot motion. In "
                   "runs/20261103-132659-opus-5.5-xhigh-h1/run.json the programs moved the robot for 23.2 s "
                   "(sum of sim_time_after - sim_time_before over the 19 steps). 29 s is the robot clock at the end "
                   "(step 19 sim_time_after = 28.68), which already stood at 5.5 s when step 1 began: the sim clock "
                   "does not restart on reset (sim/server.py reset() runs a 0.5 s act)")
def test_fastest_opus_run_robot_motion():
    seconds = int(claim(r"for (\d+) seconds of robot motion").group(1))
    run = fastest_opus_run()
    moved = sum(s["sim_time_after"] - s["sim_time_before"] for s in run["steps"])
    assert round(moved) == seconds


def test_fastest_opus_run_robot_clock_at_end():
    """Where the 29 comes from: the robot clock after the last program."""
    seconds = int(claim(r"for (\d+) seconds of robot motion").group(1))
    assert round(fastest_opus_run()["steps"][-1]["sim_time_after"]) == seconds


def test_astra_failed_twice_then_passed_on_v2():
    m = claim(r"GPT-6 Astra failed twice, then passed in (\d+) minutes on the second prompt version\.")
    v1, v2 = pick_runs("astra", "system.md"), pick_runs("astra", "system_v2.md")
    assert [r["referee"]["success"] for r in v1] == [False, False]
    assert len(v2) == 1 and v2[0]["referee"]["success"]
    assert rounds_to(run_minutes(v2[0]), m.group(1))


def test_gemini_passed_once_then_ran_out_of_calls_on_v2():
    """The two earlier Gemini attempts (-1, -1r) hung inside the agy CLI on turn 2 and have no verdict."""
    m = claim(r"Gemini 4 Argon passed once in (\d+) minutes, then ran out of calls on the second prompt version\.")
    v1, v2 = pick_runs("gemini", "system.md"), pick_runs("gemini", "system_v2.md")
    assert len(v1) == 1 and v1[0]["referee"]["success"]
    assert rounds_to(run_minutes(v1[0]), m.group(1))
    assert len(v2) == 1 and not v2[0]["referee"]["success"]
    assert v2[0]["status"] == "out_of_steps" and len(v2[0]["steps"]) == v2[0]["max_calls"]


def duvet_runs() -> list[dict]:
    return [r for r in runs1() if r.get("system_prompt") == "system_v4_bed.md"]


def seventy_minute_duvet_run() -> dict:
    minutes = claim(r"After (\d+) minutes the cover still covered (\d+)% of the duvet\.").group(1)
    [run] = [r for r in duvet_runs() if rounds_to(run_minutes(r), minutes)]
    return run


def test_duvet_failed_completely():
    """No duvet run passed, and none got the cover below 90% of the duvet at any point."""
    claim(r"Taking a duvet out of its cover failed completely\.")
    assert len(duvet_runs()) == 4
    for run in duvet_runs():
        assert not run.get("referee", {}).get("success", False), run["id"]
        assert run["min_cover_on_duvet"] > 0.90, run["id"]


def test_duvet_best_cover_value_of_the_70_minute_run():
    """The 97% is the lowest cover_on_duvet the 70-minute run reached (min_cover_on_duvet)."""
    pct = claim(r"the cover still covered (\d+)% of the duvet").group(1)
    run = seventy_minute_duvet_run()
    assert run["id"] == "20261103-183803-opus-5.5-xhigh-cover-off-3"
    assert round(run["min_cover_on_duvet"] * 100) == int(pct)


@pytest.mark.xfail(strict=True, reason="README says after 70 minutes the cover 'still covered 97%'. At the end of "
                   "runs/20261103-183803-opus-5.5-xhigh-cover-off-3 (70.4 min) it covered 100%: step 33 "
                   "truth_after.cover_on_duvet = 1.0. 97% (0.969, step 22) was the best it got. Turns 31-33 also ran "
                   "after cover-off-4 had reset the same simulator (see test_run_structure.py)")
def test_duvet_cover_at_the_end_of_the_70_minute_run():
    pct = claim(r"the cover still covered (\d+)% of the duvet").group(1)
    run = seventy_minute_duvet_run()
    last = [s for s in run["steps"] if "truth_after" in s][-1]
    assert round(last["truth_after"]["cover_on_duvet"] * 100) == int(pct)


def first_watchdog_turn(run: dict) -> int | None:
    for s in run["steps"]:
        if any(e.get("kind") == "watchdog" or "watchdog" in e for e in s.get("events", [])):
            return s["n"]
    return None


def test_sdk_change_caveat_matches_the_logs():
    """test1-arms-isaaclab/README.md: three v1 runs got the Jev watchdog from a given turn; two v1 runs are clean."""
    listed = re.findall(r"- ([a-z0-9.-]+): from turn (\d+) of (\d+)", (TEST1 / "README.md").read_text())
    assert len(listed) == 3
    by_label = {load_run(d)["label"]: load_run(d) for d in RUN_DIRS1}
    for label, turn, total in listed:
        run = by_label[label]
        assert len(run["steps"]) == int(total), label
        assert first_watchdog_turn(run) == int(turn), label
    clean = claim(r"Clean runs: ([a-z0-9.-]+), ([a-z0-9.-]+) \(version 1\)", TEST1_README).groups()
    for label in clean:
        assert first_watchdog_turn(by_label[label]) is None, label


# ================================================================ run-log file list for test 1

@pytest.mark.xfail(strict=True, reason="README 'Run logs' lists debrief.md for test 1 runs; only "
                   "runs/20261103-114356-opus-5.5-xhigh-1 has one (1 of 15)")
def test_readme_test1_every_run_has_a_debrief():
    claim(r"Test 1: `run.json` \(task, model, outcome, timing\), `debrief.md`")
    missing = [d.name for d in RUN_DIRS1 if not (d / "debrief.md").exists()]
    assert missing == []


@pytest.mark.xfail(strict=True, reason="README 'Run logs' lists step-NN/prompt.md and response.md per turn; the 8 "
                   "continuous-harness runs (-h1, fullhand-1, cover-off-1..4) have neither, and no "
                   "agent_transcript.jsonl either, so the model's messages in those runs are not published")
def test_readme_test1_every_turn_has_prompt_and_response():
    claim(r"per turn `step-NN/prompt.md`, `response.md`, `code.py`, `output.txt`, `events.jsonl`")
    missing = sorted({d.name for d in RUN_DIRS1 for s in load_run(d)["steps"]
                      if s["status"] == "done" and not (step_dir(d, s["n"]) / "response.md").exists()})
    assert missing == []
