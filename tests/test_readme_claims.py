"""The statements in the README come out of the run logs and the code.

Each test reads the claim from the README text and recomputes it from the run folders or checks it in the source,
so a README edit or a changed log shows up here. Where the README and the logs disagree, the test is marked as an
expected failure (strict) with the file and field that disagree. The README is not changed by these tests.

How the numbers are computed:
  minutes   (last_tool_return - started) / 60: start to the moment the last program's result was back, thinking
            included (_repo.run_minutes). This reproduces every minute figure in the README.
  thinking  the sum of llm_wall_s: time between tool calls (in test 2 that includes the agent CLI's own overhead).
  falls, resets, pass or fail   the "referee" entry of the run.
"""
from __future__ import annotations

import inspect
import json
import re
from datetime import date

import pytest
from _repo import (README, ROOT, RUN_DIRS1, RUN_DIRS2, RUNS2, TEST1, TEST1_PICK_TASK, TEST2, is_continuous, load_run,
                   module, prompt_version, run_minutes, runs1, runs2, step_dir)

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


def table(header_start: str) -> tuple[list[str], list[list[str]]]:
    """A Markdown table of the README: (header cells, rows of cells)."""
    lines = README.read_text().splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith(header_start))
    cells = lambda line: [c.strip() for c in line.strip().strip("|").split("|")]   # noqa: E731
    rows = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        rows.append(cells(line))
    return cells(lines[i]), rows


def done_steps(run: dict) -> list[dict]:
    return [s for s in run["steps"] if s["status"] == "done"]


# ================================================================ intro

def test_tests_from_november_and_a_december_rerun():
    claim(r"Two small simulation tests from November 2026 and a December rerun with GPT-6\.3 Astra")
    assert all(d.name.startswith("202611") for d in RUN_DIRS1)
    for d in RUN_DIRS2:
        assert d.name.startswith("202611") or (d.name.startswith("202612") and load_run(d)["model"].startswith("gpt-6.3-astra:"))


def test_header_animation_is_the_medium_astra_run():
    claim(r"!\[[^\]]*\]\(docs/media/astra63-carry-medium\.gif\) \*GPT-6\.3 Astra at medium effort on the carry task in test 2\. "
          r"MuJoCo replay at 4x speed\.\*")
    assert (ROOT / "docs" / "media" / "astra63-carry-medium.gif").stat().st_size > 10_000
    doc = " ".join((ROOT / "docs" / "astra-6.3-effort-sweep.md").read_text().split())
    assert "`media/astra63-carry-medium.gif`: the medium run, wide camera and hand camera, 4x speed." in doc


def test_75_actuated_joints():
    n = int(claim(r"(\d+) actuated joints").group(1))
    k1 = json.loads((TEST1 / "controller" / "model" / "h2plus_kinematics.json").read_text())
    k2 = json.loads((TEST2 / "model" / "kinematics.json").read_text())
    assert sum(j["type"] == "REVOLUTE" for j in k1["joints"]) == n
    assert len(k2["motors"]) == n


def test_how_the_programs_are_kept_away_from_the_simulator():
    """Test 2: programs run as the user "ai" and the operator socket is root-only. Test 1: a prompt rule. The harnesses
    load MuJoCo for their kinematics. No published program loaded a model or reached the simulator directly."""
    claim(r"In test 2 the model's programs run as a separate locked-down user and the simulator's control socket is "
          r"root-only\. In test 1 it is only a rule in the prompt\.")
    assert '"setpriv", "--reuid", "ai"' in (TEST2 / "plant" / "exec_code.py").read_text()
    assert 'f"{a.name}.op.sock"), True, 0o600)' in (TEST2 / "plant" / "server.py").read_text()
    for p in ("system.md", "system_v2.md", "system_v3_fullhand.md", "system_v4_bed.md"):
        assert "never call the HTTP API directly" in (TEST1 / "prompts" / p).read_text(), p
    claim(r"In the two harness setups of test 2 MuJoCo is installed for the harness's own kinematics, so a program could "
          r"have loaded the robot model and rehearsed there\. No published program did any of this\.")
    for h in ("harness", "harness2"):
        assert "mujoco.MjModel.from_binary_path" in (TEST2 / h / "h2.py").read_text(), h
    assert "mujoco" not in (TEST2 / "sdk" / "robot_sdk.py").read_text()
    t2 = re.compile(r"import mujoco|from mujoco|MjModel|mj_step|\.mjb|op\.sock|opclient|import socket|/run/robot")
    t1 = re.compile(r"urllib|import requests|http://|_http\(|isaaclab|import mujoco")
    for runs, pattern in ((RUN_DIRS2, t2), (RUN_DIRS1, t1)):
        hits = [str(p.relative_to(ROOT)) for d in runs for p in sorted(d.glob("step-*/code.py")) if pattern.search(p.read_text())]
        assert hits == []


# ================================================================ test 2 results table

SETUPS = {"Bare": "bare", "Harness 1": "harness", "Harness 2": "harness2"}
COLUMNS = {"Pick": "pick", "Walk 1 m": "walk", "Carry to bin": "carry"}
MODELS = {"Opus 5.5": "opus:", "Fable 5.2": "claude-fable-5-2:"}


def results_table() -> list[tuple[str, str, str, str]]:
    """(setup, model, column, cell text) for every cell of the test 2 table."""
    header, rows = table("| Setup | Model |")
    assert header[:2] == ["Setup", "Model"] and header[2:] == list(COLUMNS)
    return [(row[0], row[1], col, text) for row in rows for col, text in zip(header[2:], row[2:])]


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


def cell_runs(setup: str, model: str, column: str, refereed: bool = True) -> list[dict]:
    """The runs of one cell (by default only those with a verdict), oldest first."""
    found = [r for r in runs2() if r["cond"] == SETUPS[setup] and r["scenario"] == COLUMNS[column]
             and r["model"].startswith(MODELS[model]) and ("referee" in r or not refereed)]
    return sorted(found, key=lambda r: r["started"])


def test_table_has_nine_cells():
    assert len(results_table()) == 9


@pytest.mark.parametrize("setup,model,column,text", [pytest.param(*c, id=f"{c[0]}-{c[2]}".replace(" ", "_"))
                                                     for c in results_table()])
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


def test_one_run_per_cell_except_harness2_pick_and_the_stopped_carry_run():
    claim(r"One run per cell, except Harness 2 pick, which has two\.")
    for setup, model, column, _ in results_table():
        n = len(cell_runs(setup, model, column))
        assert n == (2 if (setup, column) == ("Harness 2", "Pick") else 1), (setup, column, n)
    claim(r"There is also an earlier Harness 2 carry run \(`h2-carry-fable-1`\) with no verdict: I stopped it at call 25 "
          r"to fix the harness \(reach path, open hand\) and started again\. The carry result in the table is from the "
          r"fixed harness\.")
    stopped, shown = cell_runs("Harness 2", "Fable 5.2", "Carry to bin", refereed=False)
    assert stopped["name"] == "h2-carry-fable-1" and "referee" not in stopped
    assert stopped["status"] == "stopped_by_operator" and len(stopped["steps"]) == 25
    assert "stopped at call 25" in stopped["note"] and "reach path, open hand" in stopped["note"]
    assert shown["started"] > stopped["finished"]          # the table's run started after this one was stopped
    # no other run of the table's models is left out of the table
    unlisted = [r["id"] for r in runs2() if r["model"].startswith(tuple(MODELS.values())) and "referee" not in r]
    assert unlisted == [stopped["id"]]


def sweep_doc_runs() -> set[str]:
    """Run folders named in the results table of docs/astra-6.3-effort-sweep.md."""
    text = (ROOT / "docs" / "astra-6.3-effort-sweep.md").read_text()
    block = text.split("<!-- effort-sweep-table:start -->", 1)[1].split("<!-- effort-sweep-table:end -->", 1)[0]
    return set(re.findall(r"^\|.*\| `([0-9]{8}-[0-9]{6}-[^`]+)` \|$", block, re.M))


def test_every_test2_run_is_either_in_a_table_or_has_no_verdict():
    """No refereed run is left out: the November runs are in the README table, the December GPT-6.3 Astra sweep is
    in the README's Astra table and the table of docs/astra-6.3-effort-sweep.md."""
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


def test_task_geometry():
    """'walk 1 m to the table, and carry the cube to a bin 1.3 m to the left': the walk scenario starts 1 m back and
    the referee's bin is centred 1.3 m to the robot's left."""
    claim(r"Three tasks: pick the cube, walk 1 m to the table, and carry the cube to a bin 1\.3 m to the left\.")
    assert 'SCENARIOS = {"pick": {"base_x": 0.0}, "walk": {"base_x": -1.0}' in (TEST2 / "plant" / "server.py").read_text()
    assert module("referee").BIN_Y == 1.30


def test_setups_as_described():
    claim(r"The bare SDK also has `robot\.locomotion\(\)`, which switches on the trained walking policy that Harness 2 "
          r"uses\. No bare run called it, and the robot now refuses it in the bare and Harness 1 setups\.")
    assert "def locomotion(self" in (TEST2 / "sdk" / "robot_sdk.py").read_text()
    assert "locomotion" not in (TEST2 / "prompts" / "bare.md").read_text()
    bare_calls = [str(p) for d in RUN_DIRS2 if load_run(d)["cond"] == "bare" for p in d.glob("step-*/code.py")
                  if "locomotion" in p.read_text()]
    assert bare_calls == []
    setups = module("setups")        # the plant refuses it where this says so (tests/test_setups.py checks the plant)
    assert not setups.rules("bare")["walking_policy"] and not setups.rules("harness")["walking_policy"]
    assert setups.rules("harness2")["walking_policy"]
    claim(r"\*\*Harness 1\*\* \(`prompts/harness\.md`, `harness/`\): hand-written balance, slow stepping, IK and a cube "
          r"finder\. Nothing trained\.")
    h1 = (TEST2 / "harness" / "h2.py").read_text()
    assert "locomotion" not in h1 and "onnx" not in h1 and "walker" not in h1.lower()
    claim(r"\*\*Harness 2\*\* \(`prompts/harness2\.md`, `harness2/`\): a PPO walking policy for the legs \(trained in mjlab, "
          r"`plant/walk/policy\.onnx`\)")
    assert "locomotion" in (TEST2 / "harness2" / "h2.py").read_text() and (TEST2 / "plant" / "walk" / "policy.onnx").is_file()


def test_the_bare_runs_built_their_own_controller():
    """Bare walk: own FK, CoM and leg IK module (turn 4), ankle feedback (capture-point CoP control, IMU attitude
    feedback), a LIPM dynamic gait (turns 13 to 20), then quasi-static stepping to the end."""
    claim(r"In the bare runs Opus wrote its own forward kinematics, centre-of-mass estimate, leg IK and an ankle-feedback "
          r"balance controller\. It tried a LIPM-style dynamic gait first, dropped it, and ended up with slow quasi-static "
          r"steps\.")
    [walk] = [load_run(d) for d in RUN_DIRS2 if load_run(d)["name"] == "bare-walk-opus-1"]
    notes = {s["n"]: s["note"] for s in walk["steps"]}
    assert "forward-kinematics/CoM/leg-IK helper module" in notes[4]
    assert "CoP control on the stance ankle" in notes[12] and "IMU attitude feedback on the loaded stance ankle" in notes[20]
    lipm = [n for n, t in notes.items() if "LIPM" in t or "dynamic" in t]
    quasi = [n for n, t in notes.items() if "quasi-static" in t]
    assert lipm and max(lipm) < min(n for n in quasi if n > min(lipm))   # the dynamic gait came before the gait that stayed
    assert all("dynamic" not in notes[n] for n in notes if n > max(lipm))


def test_bare_carry_threw_the_cube_from_where_it_stood():
    """'In the bare carry run it ended up ... throwing it into the bin from where it stood.' The cube ends in the
    bin 1.3 m to the left while the pelvis is still at the start, out of arm's reach of the bin."""
    claim(r"throwing it into the bin from where it stood")
    [run] = [r for r in runs2() if r["cond"] == "bare" and r["scenario"] == "carry"]
    r = run["referee"]
    assert r["success"] and r["cube_in_bin"]
    assert abs(r["pelvis_end"][0]) < 0.1 and abs(r["pelvis_end"][1]) < 0.1
    assert r["cube_end"][1] - r["pelvis_end"][1] > 1.2


# ================================================================ GPT-6.3 Astra at seven effort levels

LEVELS = ["low", "medium", "high", "xhigh", "max", "ultra", "persistent"]


def sweep_runs() -> dict[str, dict]:
    return {load_run(d)["model"].rsplit(":", 1)[1]: load_run(d) for d in RUN_DIRS2 if "-astra63-carry-" in d.name}


def test_astra_sweep_setup():
    claim(r"### GPT-6\.3 Astra at seven effort levels \(December\)")
    claim(r"On 11 December I reran the Harness 2 carry task with GPT-6\.3 Astra through Codex, once at each "
          r"reasoning-effort level\. Same prompt file for every run\.")
    runs = sweep_runs()
    assert sorted(runs) == sorted(LEVELS)
    for effort, run in runs.items():
        assert run["id"].startswith("20261211-"), effort
        assert (run["cond"], run["scenario"], run["model"]) == ("harness2", "carry", f"gpt-6.3-astra:{effort}")
        first = json.loads((RUNS2 / run["id"] / "agent_transcript.jsonl").read_text().splitlines()[0])
        assert first["type"] == "thread.started", effort          # a Codex event stream


@pytest.mark.parametrize("row", table("| Effort | Outcome |")[1], ids=lambda r: r[0])
def test_astra_table_row_matches_run_logs(row):
    header = table("| Effort | Outcome |")[0]
    assert header == ["Effort", "Outcome", "Wall time", "Thinking", "Robot time", "Programs"]
    effort, outcome, wall, thinking, robot, programs = row
    run = sweep_runs()[effort]
    ref = run.get("referee")
    if ref is None:
        assert run["status"] == "cancelled" and outcome == "did not complete"
        assert (wall, thinking, robot, programs) == ("", "", "", "")
        return
    done = done_steps(run)
    assert outcome == ("pass" if ref["success"] else "fail")
    assert wall.endswith(" min") and rounds_to(run_minutes(run), wall[:-4])
    assert thinking.endswith(" min") and rounds_to(sum(s["llm_wall_s"] for s in done) / 60, thinking[:-4])
    assert robot.endswith(" s") and rounds_to(ref["robot_time_s"], robot[:-2])
    assert int(programs) == len(done) == len(run["steps"])


def test_astra_table_lists_every_level_in_order():
    assert [r[0] for r in table("| Effort | Outcome |")[1]] == LEVELS


def test_astra_prose():
    claim(r"Ultra and persistent were interrupted while the model was still working, so they have no result\. They are "
          r"not passes and not fails\. One run per level")
    runs = sweep_runs()
    for effort in ("ultra", "persistent"):
        assert runs[effort]["status"] == "cancelled" and "referee" not in runs[effort]
        assert runs[effort]["steps"][-1]["status"] == "cancelled"       # cut off during a tool call
    m = claim(r"The Fable 5\.2 run on the same task in the table above took ([\d.]+) minutes, but it ran four weeks earlier "
              r"through a different CLI and got the system prompt in a different way\.")
    [fable] = cell_runs("Harness 2", "Fable 5.2", "Carry to bin")
    assert rounds_to(run_minutes(fable), m.group(1))
    weeks = (date(2026, 12, 11) - date(int(fable["id"][:4]), int(fable["id"][4:6]), int(fable["id"][6:8]))).days / 7
    assert round(weeks) == 4
    first = json.loads((RUNS2 / fable["id"] / "agent_transcript.jsonl").read_text().splitlines()[0])
    assert first["type"] == "system"                                   # Claude Code stream-json, not Codex
    assert (fable["cond"], fable["scenario"], fable["task"]) == ("harness2", "carry", runs["medium"]["task"])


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


def test_test1_setup():
    """400 Hz for the cube scene (the duvet scene runs at 960 Hz), a 5 cm cube, the 10 cm / 2 s referee, and NVIDIA's
    pinch angles in the prompt."""
    claim(r"Isaac Lab 3 with the Newton \(MuJoCo Warp\) backend at 400 Hz\. Task: pick up a 5 cm cube, lift it 10 cm and "
          r"hold it for 2 seconds\.")
    server = (TEST1 / "sim" / "server.py").read_text()
    assert "PHYSICS_DT = 1.0 / 400.0" in server and "CUBE_SIZE = 0.05" in server
    for runner in ("run_episode.py", "run_harness.py"):
        src = (TEST1 / "controller" / runner).read_text()
        assert '"duration": 2.0' in src and "before >= 0.10 and after >= 0.10" in src, runner
    claim(r"The prompt has the finger angles from NVIDIA's scripted pinch demo, and the second prompt version adds lessons "
          r"from earlier failed attempts")
    assert "NVIDIA's own scripted demo" in (TEST1 / "prompts" / "system.md").read_text()
    assert "An earlier run pinched near the top edge twice" in (TEST1 / "prompts" / "system_v2.md").read_text()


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


def test_fastest_opus_run_robot_motion():
    """Robot motion = the simulated time the run's programs moved the robot (sum of sim_time_after - sim_time_before).
    The sim clock itself does not restart on reset, so the clock at the end (28.68 s) is not the run's motion."""
    seconds = int(claim(r"for (\d+) seconds of robot motion").group(1))
    run = fastest_opus_run()
    moved = sum(s["sim_time_after"] - s["sim_time_before"] for s in run["steps"])
    assert round(moved) == seconds
    assert round(run["steps"][-1]["sim_time_after"]) != seconds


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
    """The four duvet attempts, oldest first."""
    return sorted([r for r in runs1() if r.get("system_prompt") == "system_v4_bed.md"], key=lambda r: r["started"])


def test_duvet_failed_completely_never_below_93_percent():
    claim(r"Taking a duvet out of its cover failed completely\.")
    pct = int(claim(r"In (?:four|4) attempts the cover never covered less than (\d+)% of the duvet\.").group(1))
    runs = duvet_runs()
    assert len(runs) == 4
    assert not any(r.get("referee", {}).get("success", False) for r in runs)
    lowest = min(r["min_cover_on_duvet"] for r in runs)
    assert round(lowest * 100) == pct and lowest * 100 >= pct - 0.5     # 0.932, cover-off-2


def test_duvet_longest_attempt():
    m = claim(r"In the longest one \((\d+) minutes\) the lowest it got was (\d+)%, and it was back at (\d+)% at the end\.")
    longest = max(duvet_runs(), key=run_minutes)
    assert longest["id"] == "20261103-183803-opus-5.5-xhigh-cover-off-3"
    assert rounds_to(run_minutes(longest), m.group(1))
    assert round(longest["min_cover_on_duvet"] * 100) == int(m.group(2))
    last = [s for s in longest["steps"] if "truth_after" in s][-1]
    assert round(last["truth_after"]["cover_on_duvet"] * 100) == int(m.group(3))


def test_duvet_overlap_is_disclosed_with_the_right_numbers():
    """The third and fourth attempts shared one simulator: the overlap and the turns it touched, from run.json."""
    m = claim(r"The fourth attempt started on the same simulator while the third was still running, so for (\d+) minutes "
              r"both sent programs to one robot\. The last (\d+) turns of the third and the first (\d+) of the fourth are "
              r"not clean\.")
    third, fourth = duvet_runs()[2], duvet_runs()[3]
    assert third["api"] == fourth["api"] and third["started"] < fourth["started"] < third["last_tool_return"]
    overlap = (min(third["last_tool_return"], fourth["last_tool_return"]) - fourth["started"]) / 60
    assert round(overlap) == int(m.group(1))
    hit_third = [s["n"] for s in third["steps"] if s["t_start"] >= fourth["started"]]
    hit_fourth = [s["n"] for s in fourth["steps"] if s["t_start"] <= third["last_tool_return"]]
    assert hit_third == [s["n"] for s in third["steps"][-int(m.group(2)):]]
    assert hit_fourth == list(range(1, int(m.group(3)) + 1))


def first_watchdog_turn(run: dict) -> int | None:
    for s in run["steps"]:
        if any(e.get("kind") == "watchdog" or "watchdog" in e for e in s.get("events", [])):
            return s["n"]
    return None


def test_sdk_change_caveat_matches_the_logs():
    """test1-arms-isaaclab/README.md: three v1 runs got the Jev watchdog from a given turn; two v1 runs are clean."""
    claim(r"three v1 runs had the SDK changed under them, so their timing numbers are inflated\.")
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


def test_jev_watchdog_default():
    """'in test 1 the SDK also calls it by default on every move of 0.3 s or longer'."""
    claim(r"in test 1 the SDK also calls it by default on every move of 0\.3 s or longer\.")
    sdk = module("robot_sdk1")
    assert inspect.signature(sdk.Robot.move_joints).parameters["watch"].default is True
    src = inspect.getsource(sdk.Robot.move_joints)
    assert "if not watch or duration < 0.3:" in src and "jev.stop_check(state)" in src


# ================================================================ run logs

def episode_dirs():
    return [d for d in RUN_DIRS1 if not is_continuous(load_run(d))]


def test_test1_every_answered_turn_has_code_and_output():
    """'per turn step-NN/code.py and output.txt'. The two turns where the model never answered (Gemini -1 and -1r,
    turn 2, status thinking: the agy CLI hung) have only prompt.md."""
    claim(r"Test 1: `run.json` \(task, model, outcome, timing\) and per turn `step-NN/code\.py` and `output\.txt`")
    without = []
    for d in RUN_DIRS1:
        for s in load_run(d)["steps"]:
            sd = step_dir(d, s["n"])
            if not ((sd / "code.py").is_file() and (sd / "output.txt").is_file()):
                without.append((d.name, s["n"], s["status"]))
    assert without == [("20261103-114400-gemini-4-argon-high-1", 2, "thinking"),
                       ("20261103-120604-gemini-4-argon-high-1r", 2, "thinking")]


def test_test1_events_for_turns_that_moved_the_robot():
    """Every turn whose program moved the robot through the SDK has events.jsonl. One turn's clock moved without a
    move of its own: cover-off-4 turn 1 ran while cover-off-3 was driving the same simulator."""
    claim(r"plus `events\.jsonl` \(every move and judgment the program made\) for turns that moved the robot, asked Jev "
          r"or logged anything\.")
    missing = []
    for d in RUN_DIRS1:
        for s in done_steps(load_run(d)):
            moves = {e.get("kind") for e in s["events"]} & {"move_joints", "walk_to"}
            if (moves or s["sim_time_after"] > s["sim_time_before"]) and not (step_dir(d, s["n"]) / "events.jsonl").is_file():
                missing.append((d.name, s["n"]))
    assert missing == [("20261103-194030-opus-5.5-xhigh-cover-off-4", 1)]


def test_test1_seven_runs_with_prompts_and_eight_without():
    claim(r"The 7 runs from the first two rounds also have `prompt\.md` and `response\.md` per turn\. The 8 later runs "
          r"\(`-h1`, `fullhand-1`, `cover-off-1` to `4`\) used one continuous session whose transcript is not in the repo, "
          r"so for those you get the programs and their output but not the model's messages\.")
    episode, continuous = episode_dirs(), [d for d in RUN_DIRS1 if is_continuous(load_run(d))]
    assert len(episode) == 7 and len(continuous) == 8
    assert max(load_run(d)["started"] for d in episode) < min(load_run(d)["started"] for d in continuous)
    for d in episode:
        for s in load_run(d)["steps"]:
            sd = step_dir(d, s["n"])
            assert (sd / "prompt.md").is_file(), (d.name, s["n"])
            assert (sd / "response.md").is_file() or s["status"] == "thinking", (d.name, s["n"])
    suffixes = sorted(load_run(d)["label"].replace("-aborted", "").replace("-stopped", "").split("xhigh-")[-1].split("high-")[-1]
                      for d in continuous)
    assert suffixes == ["cover-off-1", "cover-off-2", "cover-off-3", "cover-off-4", "fullhand-1", "h1", "h1", "h1"]
    for d in continuous:
        names = {p.name for p in d.rglob("*")}
        assert not names & {"prompt.md", "response.md", "agent_transcript.jsonl"}, d.name


def test_test1_one_debrief():
    claim(r"One run has a `debrief\.md`\.")
    assert [d.name for d in RUN_DIRS1 if (d / "debrief.md").is_file()] == ["20261103-114356-opus-5.5-xhigh-1"]


def test_test2_run_log_files():
    """run.json and a JSON-lines transcript in every run (Claude Code stream-json or Codex --json), and code.py,
    output.txt and the listed frames for every program that returned."""
    claim(r"Test 2: `run\.json`, `agent_transcript\.jsonl` \(the Claude Code or Codex session as JSON lines, without the "
          r"model's private reasoning\), and per program `step-NNN/code\.py`, `output\.txt` and any camera frames the model "
          r"asked for\.")
    for d in RUN_DIRS2:
        run = load_run(d)
        lines = (d / "agent_transcript.jsonl").read_text().splitlines()
        first = json.loads(lines[0])
        assert first["type"] == ("thread.started" if run["model"].startswith("gpt-") else "system"), d.name
        assert all(isinstance(json.loads(x), dict) for x in lines)
        for s in done_steps(run):
            sd = step_dir(d, s["n"])
            assert (sd / "code.py").is_file() and (sd / "output.txt").is_file(), (d.name, s["n"])
            assert all((sd / im).is_file() for im in s["images"]), (d.name, s["n"])


def test_test2_only_the_two_cut_off_calls_lack_output():
    claim(r"The two interrupted Astra runs end with a call that never returned\. That last step has only `code\.py`, and "
          r"the `NOTE\.md` in each folder explains it\.")
    missing = [f"{d.name}/{step_dir(d, s['n']).name}" for d in RUN_DIRS2 for s in load_run(d)["steps"]
               if not (step_dir(d, s["n"]) / "output.txt").is_file()]
    assert missing == ["20261211-215700-astra63-carry-ultra/step-032", "20261211-220049-astra63-carry-persistent/step-012"]
    for m in missing:
        folder = RUNS2 / m.split("/")[0]
        assert (folder / m.split("/")[1] / "code.py").is_file() and (folder / "NOTE.md").is_file()


def test_run_id_example_exists():
    example = claim(r"The run ids say what they are, for example `([0-9]{8}-[0-9]{6}-[a-z0-9-]+)`\.").group(1)
    assert (RUNS2 / example / "run.json").is_file()


# ================================================================ running it yourself

def test_setup_files_named_in_the_readme_exist():
    for rel in ("test1-arms-isaaclab/pod/setup.sh", "test1-arms-isaaclab/controller/model/h2plus_kinematics.json",
                "test1-arms-isaaclab/controller/kin.py", "test1-arms-isaaclab/ref", "test2-freestanding-mujoco/plant/h2_build.py",
                "test2-freestanding-mujoco/plant/export_model.py", "test2-freestanding-mujoco/model/kinematics.json",
                "test2-freestanding-mujoco/model/standing_qpos.npy", "test2-freestanding-mujoco/pod/setup.sh",
                "test2-freestanding-mujoco/pod/install.sh", "test2-freestanding-mujoco/vendor/unitree_rl_mjlab/LICENCE",
                "test2-freestanding-mujoco/vendor/sharpa-urdf-usd-xml/LICENSE.txt",
                "test2-freestanding-mujoco/vendor/unitree_ros/LICENSE"):
        assert (ROOT / rel).exists(), rel
    claim(r"The `offload` commands in `test1-arms-isaaclab/README\.md` are a small private RunPod helper")
    assert "offload up" in TEST1_README
    claim(r"The compiled `\.mjb` scenes \(about 100 MB each\) are not; the build script makes them\.")
    assert "*.mjb" in (ROOT / ".gitignore").read_text().splitlines()
    claim(r"Gemini through Vertex AI \(set `GCP_PROJECT`\)")
    assert "os.environ['GCP_PROJECT']" in (TEST1 / "controller" / "run_episode.py").read_text()


def test_test2_adapters():
    claim(r"In test 2 Claude Code and Codex are adapters in `test2-freestanding-mujoco/controller/adapters/` "
          r"\(Gemini ran only in test 1\)")
    adapters = sorted(p.stem for p in (TEST2 / "controller" / "adapters").glob("*.py") if p.stem != "__init__")
    # openai_compat (any OpenAI-compatible server) has no published run; every published test 2 run used one of the two
    assert adapters == ["claude_code", "codex", "openai_compat"]
    assert not [d.name for d in RUN_DIRS2 if load_run(d).get("adapter", "") not in ("", "claude_code", "codex")
                or load_run(d)["model"].startswith("openai-compat")]


def test_gemini_ran_only_in_test1():
    assert not [d.name for d in RUN_DIRS2 if "gemini" in load_run(d)["model"].lower()]
    assert [d.name for d in RUN_DIRS1 if "gemini" in load_run(d)["model"].lower()]


def test_quickstart_platform_note_matches_the_quickstart():
    claim(r"I have tested it on macOS on Apple silicon, and CI runs its stand and pick checks on Linux \(Ubuntu 24\.04\) "
          r"on every change\.")
    quick = " ".join((ROOT / "docs" / "quickstart-local.md").read_text().split())
    assert "Apple silicon" in quick and "Ubuntu 24.04" in quick and "Not tried yet" not in quick
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "push:" in ci and "pull_request:" in ci
    job = re.split(r"\n  [\w-]+:\n", ci.split("\n  local-runner:\n", 1)[1], maxsplit=1)[0]    # up to the next job
    assert "runs-on: ubuntu-24.04" in job and 'pip install ".[ai]"' in job and "export_model.py --mjb-only" in job
    for scenario in ("stand", "pick"):
        assert f"--scenario {scenario}" in job and f"tests/{scenario}.py" in job


def test_checks_run_on_every_change_and_corrections_are_listed():
    claim(r"The numbers on this page are checked against the run logs by the tests in `tests/` on every change\.")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "push:" in ci and "pull_request:" in ci and "python -m pytest" in ci
    claim(r"Corrections to earlier versions of this page are listed in \[CHANGELOG\.md\]\(CHANGELOG\.md\)\.")
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert "### Corrections" in changelog.split("## [0.2.0]", 1)[1].split("\n## [", 1)[0]


# ================================================================ links

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")


@pytest.mark.parametrize("md", ["README.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md",
                                *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "docs").glob("*.md"))])
def test_relative_links_resolve(md):
    """Every relative link and image in the top-level and docs/ Markdown files points at a file or folder that exists
    (line anchors are not checked here)."""
    path = ROOT / md
    broken = []
    for target in LINK.findall(path.read_text()):
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            continue
        rel = target.split("#", 1)[0]
        if not (path.parent / rel).exists():
            broken.append(target)
    assert broken == []
