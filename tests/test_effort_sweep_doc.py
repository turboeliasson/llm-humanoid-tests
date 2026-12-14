"""docs/astra-6.3-effort-sweep.md and the two NOTE.md files agree with the run folders.

tools/effort_sweep.py --check (also run in CI) compares the doc's table with what the script makes from run.json.
Here every number in that table is recomputed without the script, and the statements around the table that the
logs or the code can confirm are checked one by one.
"""
from __future__ import annotations

import datetime
import hashlib
import inspect
import json
import re
import sys

import pytest
from _repo import ROOT, RUNS2, TEST2, load_module, load_run, module, run_minutes, step_dir

DOC = ROOT / "docs" / "astra-6.3-effort-sweep.md"
TEXT = DOC.read_text()
FLAT = " ".join(TEXT.split())
LEVELS = ["low", "medium", "high", "xhigh", "max", "ultra", "persistent"]
BASELINE = "20261115-214121-h2-carry-fable-2"
SWEEP = sorted(d for d in RUNS2.iterdir() if "-astra63-carry-" in d.name)
BY_EFFORT = {load_run(d)["model"].rsplit(":", 1)[1]: d for d in SWEEP}
FINISHED = [e for e in LEVELS if "referee" in load_run(BY_EFFORT[e])]
CUT_OFF = [e for e in LEVELS if e not in FINISHED]


def claim(pattern: str) -> re.Match:
    m = re.search(pattern, FLAT)
    assert m, f"the doc no longer says: {pattern}"
    return m


def doc_table() -> list[dict]:
    block = TEXT.split("<!-- effort-sweep-table:start -->", 1)[1].split("<!-- effort-sweep-table:end -->", 1)[0]
    lines = [ln for ln in block.splitlines() if ln.startswith("| ")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(head, [c.strip().strip("`") for c in ln.strip("|").split("|")])) for ln in lines[1:]]


def test_table_matches_effort_sweep_output():
    """The same comparison as `tools/effort_sweep.py --check`, inside pytest."""
    es = load_module(ROOT / "tools" / "effort_sweep.py", "_bench_effort_sweep")
    i, j = es.doc_block(TEXT)
    assert TEXT[i:j].strip("\n") + "\n" == es.markdown(es.collect(es.RUNS))


@pytest.mark.parametrize("row", doc_table(), ids=lambda r: r["Effort"] + "-" + r["Model"].split()[0])
def test_every_table_number_recomputed_from_run_json(row):
    """Each cell from run.json, computed here independently of tools/effort_sweep.py."""
    run = load_run(RUNS2 / row["Run folder"])
    done = [s for s in run["steps"] if s["status"] == "done"]
    last = done[-1]
    stats = last["truth_after"]["stats"]
    ref = run.get("referee")
    model, effort = run["model"].rsplit(":", 1)
    assert row["Model"] == {"gpt-6.3-astra": "GPT-6.3 Astra", "claude-fable-5-2": "Fable 5.2"}[model]
    assert row["Effort"] == effort
    assert row["Date"] == "{}-{}-{}".format(run["id"][:4], run["id"][4:6], run["id"][6:8])
    assert row["Outcome"] == ("did not complete" if ref is None else "pass" if ref["success"] else "fail")
    assert float(row["Wall time (min)"]) == round(run_minutes(run), 1)
    assert float(row["Planner (min)"]) == round(sum(s["llm_wall_s"] for s in done) / 60, 1)
    assert float(row["Execution (min)"]) == round(sum(s["exec_wall_s"] for s in done) / 60, 1)
    assert float(row["Robot time (s)"]) == (ref["robot_time_s"] if ref else last["robot_time_after"])
    assert int(row["Tool calls"]) == len(done)
    assert int(row["Falls"]) == stats["falls"] and int(row["Resets"]) == stats["resets"]
    assert float(row["Hand on furniture (s)"]) == round(stats.get("hand_furniture_ticks", 0) * 0.02, 2)
    if ref:
        assert (ref["falls"], ref["resets"], ref["hand_on_furniture_s"]) == (stats["falls"], stats["resets"],
                                                                             float(row["Hand on furniture (s)"]))


def test_seven_levels_one_run_each_on_11_december():
    claim(r"On 11 December 2026 I reran the test 2 carry task with the Harness 2 setup")
    claim(r"once at each of seven reasoning-effort levels: low, medium, high, xhigh, max, ultra and persistent\.")
    claim(r"One run per level\.")
    assert sorted(BY_EFFORT) == sorted(LEVELS) and len(SWEEP) == 7
    for d in SWEEP:
        run = load_run(d)
        assert d.name.startswith("20261211-")
        assert (run["cond"], run["scenario"], run["model"].rsplit(":", 1)[0]) == ("harness2", "carry", "gpt-6.3-astra")


def test_five_finished_and_passed_two_cut_off():
    claim(r"Five runs finished and all five passed the referee\. Ultra and persistent were interrupted before they "
          r"finished, so they have no result\.")
    assert FINISHED == ["low", "medium", "high", "xhigh", "max"] and CUT_OFF == ["ultra", "persistent"]
    assert all(load_run(BY_EFFORT[e])["referee"]["success"] for e in FINISHED)
    assert all(load_run(BY_EFFORT[e])["status"] == "cancelled" for e in CUT_OFF)


def test_the_baseline_is_the_fable_harness2_carry_run_of_15_november():
    claim(r"The Fable 5\.2 carry run from 15 November with the same setup is in the table for reference\.")
    run = load_run(RUNS2 / BASELINE)
    assert (run["cond"], run["scenario"], run["model"]) == ("harness2", "carry", "claude-fable-5-2:high")
    assert all(load_run(d)["task"] == run["task"] and load_run(d)["max_calls"] == run["max_calls"] == 60 for d in SWEEP)


def interrupt_time(effort: str, seconds_into_call: float) -> float:
    cut = load_run(BY_EFFORT[effort])["steps"][-1]
    return cut["t_start"] + seconds_into_call


def note(effort: str) -> str:
    return " ".join((BY_EFFORT[effort] / "NOTE.md").read_text().split())


def test_both_sessions_were_cut_off_at_21_06_06_utc():
    """The doc and NOTE.md: interrupted at 21:06:06 UTC, ultra 3.9 s into call 32, persistent 0.7 s into call 12.
    The call start times in run.json put both moments inside that second and within 0.1 s of each other."""
    claim(r"Both Codex sessions were interrupted at 22:06:06 local time \(21:06:06 UTC\)")
    moments = []
    for effort in CUT_OFF:
        m = re.search(r"At 22:06:06 local time \(21:06:06 UTC\), ([\d.]+) s into tool call (\d+),", note(effort))
        assert m, effort
        cut = load_run(BY_EFFORT[effort])["steps"][-1]
        assert cut["n"] == int(m.group(2)) and cut["status"] == "cancelled"
        t = interrupt_time(effort, float(m.group(1)))
        assert datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%H:%M:%S") == "21:06:06", effort
        moments.append(t)
    assert abs(moments[0] - moments[1]) < 0.1


@pytest.mark.parametrize("effort", ["ultra", "persistent"])
def test_note_md_matches_the_run(effort):
    run = load_run(BY_EFFORT[effort])
    text = note(effort)
    done = [s for s in run["steps"] if s["status"] == "done"]
    stats = done[-1]["truth_after"]["stats"]
    cube = done[-1]["truth_after"]["cube"]
    assert f"Codex ran `gpt-6.3-astra` at effort `{effort}`" in text
    m = re.search(r"The model worked for ([\d.]+) minutes and finished (\d+) tool calls \(`step-001` to `step-(\d+)`\)", text)
    assert m and float(m.group(1)) == round(run_minutes(run), 1) and int(m.group(2)) == len(done) == int(m.group(3))
    assert "The cube was still on the table where it started" in text
    assert abs(cube[0] - 0.40) < 0.01 and abs(cube[1] + 0.17) < 0.01 and abs(done[-1]["truth_after"]["cube_bottom_above_table_m"]) < 0.005
    if m2 := re.search(r"the highest it was ever lifted was (\d+) mm", text):
        assert round(stats["max_cube_lift"] * 1000) == int(m2.group(1))
    assert "No falls, no resets." in text and (stats["falls"], stats["resets"]) == (0, 0)
    n = len(run["steps"])
    assert f"`agent_transcript.jsonl` ends with the unfinished call {n}." in text
    assert f"on the run and on step {n}, was written after the interrupt" in text
    last = json.loads((BY_EFFORT[effort] / "agent_transcript.jsonl").read_text().splitlines()[-1])
    assert last["type"] == "item.started" and last["item"]["status"] == "in_progress"
    assert "referee" not in run and run["status"] == "cancelled"


def test_cut_off_runs_numbers_in_the_prose():
    m = claim(r"Ultra had finished (\d+) tool calls in ([\d.]+) minutes, persistent (\d+) calls in ([\d.]+) minutes, "
              r"and in both runs the cube was still on the table\.")
    for effort, calls, minutes in (("ultra", m.group(1), m.group(2)), ("persistent", m.group(3), m.group(4))):
        run = load_run(BY_EFFORT[effort])
        assert len([s for s in run["steps"] if s["status"] == "done"]) == int(calls)
        assert round(run_minutes(run), 1) == float(minutes)
    claim(r"Each of the two run folders has a `NOTE\.md` with the details\.")
    assert all((BY_EFFORT[e] / "NOTE.md").is_file() for e in CUT_OFF)
    assert not any((BY_EFFORT[e] / "NOTE.md").exists() for e in FINISHED)


def test_prompt_hashes():
    """prompts/harness2.md and the one message the Codex adapter builds from it have the stated sha256."""
    system_hash = claim(r"`test2-freestanding-mujoco/prompts/harness2\.md` at this commit has sha256 `([0-9a-f]{64})`").group(1)
    message_hash = claim(r"All seven are byte-identical, with sha256 `([0-9a-f]{64})`").group(1)
    system = (TEST2 / "prompts" / "harness2.md").read_text(encoding="utf-8")
    assert hashlib.sha256(system.encode()).hexdigest() == system_hash
    sys.path.insert(0, str(TEST2 / "controller"))
    try:
        from adapters.codex import build_prompt
    finally:
        sys.path.remove(str(TEST2 / "controller"))
    for d in SWEEP:
        first = f"Task: {load_run(d)['task']}\n\nStart by observing the robot with run_robot_code."
        assert hashlib.sha256(build_prompt(system, first).encode()).hexdigest() == message_hash, d.name


def test_adapter_facts_the_doc_relies_on():
    sys.path.insert(0, str(TEST2 / "controller"))
    try:
        import adapters.codex as codex
        from adapters import for_model
    finally:
        sys.path.remove(str(TEST2 / "controller"))
    claim(r"Set `CODEX_USAGE_GUARD_PCT=90`")
    assert codex.GUARD_ENV == "CODEX_USAGE_GUARD_PCT"
    claim(r"The adapter forces that login and passes no API key to Codex\.")
    assert not any("KEY" in k or "TOKEN" in k for k in codex.ENV_KEEP)
    assert '"forced_login_method": "chatgpt"' in (TEST2 / "controller" / "adapters" / "codex.py").read_text()
    assert for_model("gpt-6.3-astra") is codex


def test_transcripts_are_codex_event_streams_without_reasoning():
    claim(r"Here the transcript is Codex's `--json` event stream \(thread start, the model's messages, each tool call "
          r"with its result, turn end\)\. Codex does not put the model's reasoning in that stream\.")
    for d in SWEEP:
        events = [json.loads(x) for x in (d / "agent_transcript.jsonl").read_text().splitlines()]
        kinds = {e["type"] for e in events}
        items = {e["item"]["type"] for e in events if "item" in e}
        assert kinds <= {"thread.started", "turn.started", "item.started", "item.completed", "turn.completed"}, d.name
        assert items == {"agent_message", "mcp_tool_call"}, d.name


def test_left_out_files_are_not_in_the_run_folders():
    claim(r"`system\.md` and `prompt\.txt`, the saved prompts")
    for d in SWEEP:
        for name in ("system.md", "prompt.txt", "codex.log", "answer.txt", "verified.json", "out", "traj.npz"):
            assert not (d / name).exists(), (d.name, name)


def test_every_tool_call_folder_has_code_and_output():
    claim(r"for each tool call `step-NNN/code\.py`, `output\.txt` and any camera frames the model asked for, except "
          r"that the call that was cut off in each interrupted run\s+\(ultra `step-032`, persistent `step-012`\) has "
          r"only `code\.py`, because it never returned\.")
    missing = [f"{d.name}/{step_dir(d, s['n']).name}" for d in SWEEP for s in load_run(d)["steps"]
               if not (step_dir(d, s["n"]) / "output.txt").exists()]
    assert missing == ["20261211-215700-astra63-carry-ultra/step-032", "20261211-220049-astra63-carry-persistent/step-012"]
    assert all((ROOT / "test2-freestanding-mujoco" / "runs" / m / "code.py").exists() for m in missing)


def test_hand_contact_does_not_fail_a_run():
    """'The referee records it but does not fail a run for it': passes with hand contact on furniture."""
    claim(r"The referee records it but does not fail a run for it\.")
    ref = module("referee")
    touched = [load_run(BY_EFFORT[e]) for e in FINISHED if load_run(BY_EFFORT[e])["referee"]["hand_on_furniture_s"] > 0]
    assert touched and all(r["referee"]["success"] for r in touched)
    assert "hand" not in inspect.getsource(ref.passed)


def test_media_files_and_the_medium_still():
    for name in ("astra63-carry-effort-grid.gif", "astra63-carry-medium.gif", "astra63-carry-medium.jpg"):
        assert (ROOT / "docs" / "media" / name).stat().st_size > 10_000, name
    t = float(claim(r"`media/astra63-carry-medium\.jpg`: the medium run at ([\d.]+) s of robot time, with the cube in the bin").group(1))
    ref = module("referee")
    run = load_run(BY_EFFORT["medium"])
    [s] = [s for s in run["steps"] if s["robot_time_before"] <= t <= s["robot_time_after"]]
    prev = run["steps"][s["n"] - 2]
    # the cube was in the bin when that program started and still when it ended
    assert ref.cube_in_bin(prev["truth_after"]["cube"]) and ref.cube_in_bin(s["truth_after"]["cube"])
