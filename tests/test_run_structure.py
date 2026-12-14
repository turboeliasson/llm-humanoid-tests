"""The run folders agree with their run.json and with the code that wrote them.

Test 1 (controller/run_episode.py, or run_harness.py with harness_core.py):
  every step has its step-NN folder and only the files the writer makes; code.py, output.txt, events.jsonl,
  response.md and prompt.md match what run.json recorded, byte for byte where the writer copies them.
Test 2 (controller/run.py with core.py):
  every step has step-NNN/code.py, output.txt and the images it lists; agent_transcript.jsonl holds one
  run_robot_code call per step with the same code and note, and the tool result the model got back.
Both: ids match folder names, there are no orphan step folders, and the timings are non-negative and fit together.
"""
from __future__ import annotations

import hashlib
import json

import pytest
from _repo import (RUN_DIRS1, RUN_DIRS2, RUNS1, is_continuous, load_run, module, observation_from_prompt,
                   step_dir)

EPS = 0.1  # timings are stored rounded to 0.1 s

ids = {"ids": lambda p: p.name}
ALL_RUNS = RUN_DIRS1 + RUN_DIRS2


def step_folders(run_dir):
    return sorted(p.name for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("step-"))


# ---------------------------------------------------------------- both tests

@pytest.mark.parametrize("run_dir", ALL_RUNS, **ids)
def test_id_matches_folder_and_steps_are_numbered(run_dir):
    run = load_run(run_dir)
    assert run["id"] == run_dir.name
    assert [s["n"] for s in run["steps"]] == list(range(1, len(run["steps"]) + 1))


@pytest.mark.parametrize("run_dir", ALL_RUNS, **ids)
def test_every_step_has_a_folder_and_no_folder_is_orphaned(run_dir):
    run = load_run(run_dir)
    expected = [step_dir(run_dir, s["n"]).name for s in run["steps"]]
    assert step_folders(run_dir) == sorted(expected)


@pytest.mark.parametrize("run_dir", ALL_RUNS, **ids)
def test_step_start_times_increase(run_dir):
    run = load_run(run_dir)
    t = [s["t_start"] for s in run["steps"]]
    assert run["started"] <= t[0]
    assert all(b > a for a, b in zip(t, t[1:]))
    if "last_tool_return" in run:
        # a call that was cut off (status cancelled, last step only) started after the last result came back
        returned = [s["t_start"] for s in run["steps"] if s["status"] != "cancelled"]
        assert run["last_tool_return"] >= returned[-1]
        assert all(s["t_start"] >= run["last_tool_return"] for s in run["steps"] if s["status"] == "cancelled")
    if "finished" in run:
        assert run["finished"] >= t[-1]
        assert run["finished"] >= run.get("last_tool_return", run["started"])


@pytest.mark.parametrize("run_dir", ALL_RUNS, **ids)
def test_wall_times_are_not_negative(run_dir):
    for s in load_run(run_dir)["steps"]:
        assert s.get("llm_wall_s", 0) >= 0 and s.get("exec_wall_s", 0) >= 0, s["n"]


# ---------------------------------------------------------------- test 1

def label_of(run):
    """Aborted or stopped runs had a suffix added to the label by hand."""
    label = run["label"]
    for suffix in ("-aborted", "-stopped"):
        label = label.removesuffix(suffix)
    return label


@pytest.mark.parametrize("run_dir", RUN_DIRS1, **ids)
def test_test1_label_is_in_id(run_dir):
    run = load_run(run_dir)
    assert run["id"].endswith("-" + label_of(run))


@pytest.mark.parametrize("run_dir", RUN_DIRS1, **ids)
def test_test1_run_folder_files(run_dir):
    top = sorted(p.name for p in run_dir.iterdir() if p.is_file())
    assert set(top) <= {"run.json", "debrief.md"} and "run.json" in top


@pytest.mark.parametrize("run_dir", RUN_DIRS1, **ids)
def test_test1_step_files_match_status(run_dir):
    """Which files a step folder has follows from the step's status and the runner, as the writer code makes them."""
    run = load_run(run_dir)
    for s in run["steps"]:
        files = {p.name for p in step_dir(run_dir, s["n"]).iterdir()}
        want = set()
        if not is_continuous(run):
            want.add("prompt.md")
            if s["status"] in ("done", "no_code"):
                want.add("response.md")
        if s["status"] in ("done", "running"):
            want.add("code.py")
        if s["status"] == "done":
            want.add("output.txt")
            if s["events"]:
                want.add("events.jsonl")
        optional = {"output.txt", "events.jsonl"} if s["status"] == "running" else set()
        assert want <= files <= want | optional, (s["n"], s["status"], sorted(files))


@pytest.mark.parametrize("run_dir", RUN_DIRS1, **ids)
def test_test1_code_output_and_events_match_run_json(run_dir):
    run = load_run(run_dir)
    preambles = (module("run_episode").PREAMBLE, module("harness_core").PREAMBLE)
    for s in run["steps"]:
        d = step_dir(run_dir, s["n"])
        if (d / "code.py").exists():
            code = (d / "code.py").read_text()
            assert any(code == p + s["code"] + "\n" for p in preambles), f"step {s['n']}: code.py is not preamble + code"
        if "output" in s:
            assert (d / "output.txt").read_text() == s["output"], s["n"]
        if s["status"] == "done" and s["events"]:
            lines = (d / "events.jsonl").read_text().splitlines()
            assert [json.loads(x) for x in lines] == s["events"], s["n"]


EPISODE_DIRS = [d for d in RUN_DIRS1 if not is_continuous(load_run(d))]


@pytest.mark.parametrize("run_dir", EPISODE_DIRS, **ids)
def test_test1_code_is_the_last_python_block_of_the_response(run_dir):
    extract = module("run_episode").extract_code
    for s in load_run(run_dir)["steps"]:
        if "code" in s:
            response = (step_dir(run_dir, s["n"]) / "response.md").read_text()
            assert extract(response) == s["code"], s["n"]


@pytest.mark.parametrize("run_dir", EPISODE_DIRS, **ids)
def test_test1_prompt_is_rebuilt_exactly_from_the_earlier_turns(run_dir):
    """prompt.md is exactly what run_episode.build_prompt makes from the task, the earlier turns in run.json and
    the observation shown, so the history the model saw can be trusted to be the recorded one."""
    ep = module("run_episode")
    run = load_run(run_dir)
    for i, s in enumerate(run["steps"]):
        text = (step_dir(run_dir, s["n"]) / "prompt.md").read_text()
        obs = observation_from_prompt(text)
        assert ep.compact_obs(obs) == obs
        max_steps = int(text.split("This is turn ", 1)[1].split(" of at most ", 1)[1].split(".", 1)[0])
        assert ep.build_prompt(run["task"], run["steps"][:i], obs, max_steps) == text, s["n"]


@pytest.mark.parametrize("run_dir", RUN_DIRS1, **ids)
def test_test1_sim_clock_only_moves_forward(run_dir):
    prev_after = None
    for s in load_run(run_dir)["steps"]:
        if prev_after is not None:
            assert s["sim_time_before"] >= prev_after, s["n"]
        if "sim_time_after" in s:
            assert s["sim_time_after"] >= s["sim_time_before"], s["n"]
            assert s["truth_after"]["sim_time"] == s["sim_time_after"], s["n"]
            prev_after = s["sim_time_after"]


@pytest.mark.parametrize("run_dir", RUN_DIRS1, **ids)
def test_test1_turn_timings_fit_together(run_dir):
    """Continuous harness: llm_wall_s is the time since the previous result went back, so each program starts after
    the previous one ended. Episode runs: t_start is taken before the model call, so a turn starts after the previous
    turn's model time plus program time."""
    run = load_run(run_dir)
    steps = run["steps"]
    if is_continuous(run):
        assert abs((steps[0]["t_start"] - run["started"]) - steps[0]["llm_wall_s"]) <= EPS
    for prev, s in zip(steps, steps[1:]):
        if "exec_wall_s" not in prev:
            continue
        if is_continuous(run):
            assert s["t_start"] - s["llm_wall_s"] >= prev["t_start"] + prev["exec_wall_s"] - EPS, s["n"]
        else:
            assert s["t_start"] >= prev["t_start"] + prev["llm_wall_s"] + prev["exec_wall_s"] - EPS, s["n"]


@pytest.mark.parametrize("run_dir", RUN_DIRS1, **ids)
def test_test1_summary_fields_follow_from_the_steps(run_dir):
    run = load_run(run_dir)
    truths = [s["truth_after"] for s in run["steps"] if "truth_after" in s]
    if "max_lift_m" in run:
        assert run["max_lift_m"] == max(t["cube_bottom_above_table_m"] for t in truths)
    if "min_cover_on_duvet" in run:
        assert run["min_cover_on_duvet"] == min(t["cover_on_duvet"] for t in truths)
    if is_continuous(run):
        assert len(run["steps"]) <= run["max_calls"]


def run_end(run: dict) -> float:
    if "finished" in run:
        return run["finished"]
    if "last_tool_return" in run:
        return run["last_tool_return"]
    last = run["steps"][-1]
    return last["t_start"] + last.get("llm_wall_s", 0.0) + last.get("exec_wall_s", 0.0)


def overlapping_runs_on_one_robot():
    runs = [load_run(d) for d in RUN_DIRS1]
    return [(a["id"], b["id"]) for i, a in enumerate(runs) for b in runs[i + 1:]
            if a["api"] == b["api"] and a["started"] < run_end(b) and b["started"] < run_end(a)]


@pytest.mark.xfail(strict=True, reason="runs/20261103-194030-opus-5.5-xhigh-cover-off-4 started at 19:40:33, while "
                   "runs/20261103-183803-opus-5.5-xhigh-cover-off-3 was still running, on the same robot "
                   "(api 127.0.0.1:18769). Its start reset the bed scene between cover-off-3 turns 30 and 31 (the sim "
                   "clock jumps 107.6 -> 108.1 s), and for 8 minutes both sessions sent programs to one simulator, so "
                   "cover-off-3 turns 31-33 and cover-off-4 turns 1-4 did not run on a clean scene. A fault in the logs "
                   "themselves, which cannot be fixed; the README discloses it and test_readme_claims.py checks those numbers")
def test_test1_no_two_runs_drove_one_robot_at_once():
    assert overlapping_runs_on_one_robot() == []


def test_test1_only_the_known_pair_overlaps():
    assert overlapping_runs_on_one_robot() == [("20261103-183803-opus-5.5-xhigh-cover-off-3",
                                                "20261103-194030-opus-5.5-xhigh-cover-off-4")]


@pytest.mark.parametrize("run_dir", [d for d in RUN_DIRS1 if "referee" in load_run(d)], **ids)
def test_test1_referee_verdict_follows_from_its_numbers(run_dir):
    """Cube referee (run_episode.py / run_harness.py): pass when the cube bottom is at least 10 cm above the table at
    the end and still after a further 2 s hold. lift_end_m is the last recorded truth, since nothing moved since."""
    run = load_run(run_dir)
    r = run["referee"]
    assert r["success"] == (r["lift_end_m"] >= 0.10 and r["lift_after_hold_m"] >= 0.10)
    assert r["ai_claimed_complete"] == (run["status"] == "complete")
    last = [s for s in run["steps"] if "truth_after" in s][-1]
    assert r["lift_end_m"] == last["truth_after"]["cube_bottom_above_table_m"]
    if "touch_at_end_N" in r:
        assert r["parts_in_contact"] == [k for k, v in r["touch_at_end_N"].items() if v > 0.2]


# ---------------------------------------------------------------- test 2

COND_PREFIX = {"bare": "bare-", "harness": "harness-", "harness2": "h2-"}
SWEEP_MODEL = "gpt-6.3-astra"           # the December effort sweep through Codex, docs/astra-6.3-effort-sweep.md


def is_codex(run: dict) -> bool:
    """Runs made through the Codex adapter (controller/adapters/codex.py): model names starting with gpt-."""
    return run["model"].startswith("gpt-")


def is_openai_compat(run: dict) -> bool:
    """Runs made through the OpenAI-compatible adapter (controller/adapters/openai_compat.py). None is published."""
    return run.get("adapter") == "openai_compat" or run["model"].startswith("openai-compat")


def finished_steps(run: dict) -> list[dict]:
    return [s for s in run["steps"] if s["status"] != "cancelled"]


@pytest.mark.parametrize("run_dir", RUN_DIRS2, **ids)
def test_test2_name_matches_id_setup_and_scenario(run_dir):
    """November runs are named <setup>-<scenario>-<model>-<n>; the sweep runs astra63-<scenario>-<effort>, with
    the effort that run.json records."""
    run = load_run(run_dir)
    assert run["id"].endswith("-" + run["name"])
    model, effort = run["model"].rsplit(":", 1)
    if model == SWEEP_MODEL:
        assert run["name"] == f"astra63-{run['scenario']}-{effort}"
    else:
        assert run["name"].startswith(COND_PREFIX[run["cond"]] + run["scenario"] + "-")


@pytest.mark.parametrize("run_dir", RUN_DIRS2, **ids)
def test_test2_only_an_interrupted_run_has_a_cancelled_step(run_dir):
    """status cancelled (set by hand after an interrupted Codex session) goes with exactly one cancelled step, the
    last one, and with a NOTE.md that explains it. No other run has either."""
    run = load_run(run_dir)
    cancelled = [s["n"] for s in run["steps"] if s["status"] == "cancelled"]
    if run["status"] == "cancelled":
        assert cancelled == [len(run["steps"])] and is_codex(run)
        assert all(s["status"] == "done" for s in run["steps"][:-1])
    else:
        assert cancelled == []


@pytest.mark.parametrize("run_dir", RUN_DIRS2, **ids)
def test_test2_files(run_dir):
    run = load_run(run_dir)
    top = sorted(p.name for p in run_dir.iterdir() if p.is_file())
    assert top == sorted(["agent_transcript.jsonl", "run.json"] + (["NOTE.md"] if run["status"] == "cancelled" else []))
    for s in run["steps"]:
        d = step_dir(run_dir, s["n"])
        files = sorted(p.name for p in d.iterdir())
        if s["status"] == "cancelled":
            assert files == ["code.py"], s["n"]                    # the call never returned
            continue
        assert files == sorted(["code.py", "output.txt", *s["images"]]), s["n"]
        assert s["output_chars"] == len((d / "output.txt").read_text()), s["n"]


def claude_transcript(run_dir):
    """Claude Code stream-json: the run_robot_code calls and the tool results that answered them."""
    calls, results = [], {}
    for line in (run_dir / "agent_transcript.jsonl").read_text().splitlines():
        ev = json.loads(line)  # every line is one JSON event
        msg = ev.get("message") or {}
        content = msg.get("content") if isinstance(msg.get("content"), list) else []
        if ev.get("type") == "assistant":
            calls += [b for b in content if b.get("type") == "tool_use"]
        elif ev.get("type") == "user":
            results.update({b["tool_use_id"]: b for b in content if b.get("type") == "tool_result"})
    return calls, results


def codex_events(run_dir) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "agent_transcript.jsonl").read_text().splitlines()]


def tool_reply(output: str, n: int, max_calls: int) -> str:
    """The text controller/core.py run_robot_code returns to the model for one program."""
    if len(output) > 9000:
        output = output[:2500] + "\n...[middle cut]...\n" + output[-6000:]
    return (output or "(no output)") + f"\n\n[call {n} of {max_calls}; {max_calls - n} left]"


def check_reply(run, s, run_dir, texts, images):
    d = step_dir(run_dir, s["n"])
    assert texts == [tool_reply((d / "output.txt").read_text(), s["n"], run["max_calls"])], s["n"]
    assert len(images) == len(s["images"]), s["n"]


OPENAI_COMPAT_FORMAT = "openai-compat-chat/1"
# How a tool message starts when the call did not run as a program: the adapter refused it (malformed arguments,
# time limit), core.py refused it (budget used up, task already marked finished) or the harness failed.
NOT_RUN = ("Not run: ", "Tool-call budget used up.", "The task is already marked finished.", "harness error: ")


def check_openai_compat_transcript(run_dir, run: dict) -> None:
    """The OpenAI-compatible adapter's JSON lines (format in controller/adapters/openai_compat.py): a session line,
    every message of the conversation once and in order, the HTTP requests and responses, and an end line. Every
    tool call gets exactly one tool message before the next model reply. The calls that ran are the steps, in
    order, with the same code and note, and each one's tool message is exactly what core.py returned for it. Every
    camera frame of a step went back to the model once, with the hash of its file, unless the session was text
    only."""
    lines = [json.loads(x) for x in (run_dir / "agent_transcript.jsonl").read_text().splitlines()]
    session, end = lines[0], lines[-1]
    assert session["type"] == "session" and session["format"] == OPENAI_COMPAT_FORMAT
    assert end["type"] == "end" and [x["type"] for x in lines].count("end") == 1
    assert run["model"] in (f"openai-compat:{session['model']}:{session['effort_label']}",
                            f"openai-compat:{session['effort_label']}")
    assert session["max_calls"] == run["max_calls"]
    assert [t["function"]["name"] for t in session["tools"]] == ["run_robot_code"]
    lines_m = [x for x in lines if x["type"] == "message"]
    msgs = [x["message"] for x in lines_m]
    assert [x["index"] for x in lines_m] == list(range(len(msgs)))
    assert [m["role"] for m in msgs[:2]] == ["system", "user"] and {x["origin"] for x in lines_m[:2]} == {"prompt"}
    if (run_dir / "system.md").is_file():
        assert msgs[0]["content"] == (run_dir / "system.md").read_text()
    assert msgs[1]["content"].startswith(f"Task: {run['task']}\n\n")
    replies = [x for x in lines if x["type"] == "response" and x["status"] == 200 and "error" not in x]
    assert len(replies) == sum(m["role"] == "assistant" for m in msgs) == end["turns"]
    for x in (x for x in lines if x["type"] == "request"):
        assert x["messages"] <= len(msgs)

    open_calls, seen, ran = {}, set(), []
    for x, m in zip(lines_m[2:], msgs[2:]):
        if m["role"] == "assistant":
            assert x["origin"] == "model" and not open_calls, open_calls      # all calls answered before this reply
            for c in m.get("tool_calls", []):
                assert c["id"] not in seen
                seen.add(c["id"])
                open_calls[c["id"]] = c
        elif m["role"] == "tool":
            c = open_calls.pop(m["tool_call_id"])
            if x["step"] is None:
                assert m["content"].startswith(NOT_RUN), m["content"][:200]
                continue
            assert x["origin"] == "tool" and not x["is_error"] and c["function"]["name"] == "run_robot_code"
            ran.append((x["step"], json.loads(c["function"]["arguments"]), m["content"]))
        else:
            assert m["role"] == "user" and x["origin"] == "adapter", x["index"]
    assert not open_calls
    assert end["calls"] == len(seen) and end["steps"] == len(ran)
    assert [n for n, _, _ in ran] == [s["n"] for s in run["steps"]]
    for (n, args, content), s in zip(ran, run["steps"]):
        d = step_dir(run_dir, n)
        assert (d / "code.py").read_text() == args["code"] + "\n", n
        assert s["note"] == args.get("note", ""), n
        assert content == tool_reply((d / "output.txt").read_text(), n, run["max_calls"]), n

    sent = [p for m in msgs if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]
    frames = [f"{step_dir(run_dir, s['n']).name}/{im}" for s in run["steps"] for im in s.get("images", [])]
    if session["images"]:
        assert [p["file"] for p in sent] == frames
        for p in sent:
            assert p["image_url"]["url"] == "data:image/png;base64,[omitted]"
            assert p["sha256"] == hashlib.sha256((run_dir / p["file"]).read_bytes()).hexdigest()
    else:
        assert sent == []


@pytest.mark.parametrize("run_dir", [d for d in RUN_DIRS2 if not is_codex(load_run(d)) and not is_openai_compat(load_run(d))],
                         **ids)
def test_test2_claude_transcript_has_one_call_per_step_with_the_same_code(run_dir):
    run = load_run(run_dir)
    first = json.loads((run_dir / "agent_transcript.jsonl").read_text().splitlines()[0])
    assert first["type"] == "system"                                # Claude Code stream-json
    calls, results = claude_transcript(run_dir)
    assert {c["name"] for c in calls} == {"mcp__robot__run_robot_code"}
    assert len(calls) == len(run["steps"])
    for s, c in zip(run["steps"], calls):
        d = step_dir(run_dir, s["n"])
        assert (d / "code.py").read_text() == c["input"].get("code", "") + "\n", s["n"]
        assert s["note"] == c["input"].get("note", ""), s["n"]
        res = results[c["id"]]["content"]
        check_reply(run, s, run_dir, [b["text"] for b in res if b.get("type") == "text"],
                    [b for b in res if b.get("type") == "image"])


@pytest.mark.parametrize("run_dir", [d for d in RUN_DIRS2 if is_codex(load_run(d))], **ids)
def test_test2_codex_transcript_has_one_call_per_step_with_the_same_code(run_dir):
    """Codex --json events: thread.started, turn.started, then per tool call an item.started and (once the program
    returned) an item.completed with the same arguments and the tool result, and turn.completed at the end. The
    call that was cut off in an interrupted run has only its item.started, and the turn never completes."""
    run = load_run(run_dir)
    events = codex_events(run_dir)
    assert events[0]["type"] == "thread.started" and events[0]["thread_id"]
    assert events[1]["type"] == "turn.started"
    calls = [e["item"] for e in events if e["type"] == "item.started" and e["item"]["type"] == "mcp_tool_call"]
    done = {e["item"]["id"]: e["item"] for e in events
            if e["type"] == "item.completed" and e["item"]["type"] == "mcp_tool_call"}
    assert all((c["server"], c["tool"]) == ("robot", "run_robot_code") for c in calls)
    assert len(calls) == len(run["steps"]) and len({c["id"] for c in calls}) == len(calls)
    for s, c in zip(run["steps"], calls):
        d = step_dir(run_dir, s["n"])
        assert (d / "code.py").read_text() == c["arguments"].get("code", "") + "\n", s["n"]
        assert s["note"] == c["arguments"].get("note", ""), s["n"]
        if s["status"] == "cancelled":
            assert c["id"] not in done and c["status"] == "in_progress", s["n"]
            continue
        item = done[c["id"]]
        assert (item["status"], item["error"], item["arguments"]) == ("completed", None, c["arguments"]), s["n"]
        res = item["result"]["content"]
        check_reply(run, s, run_dir, [b["text"] for b in res if b.get("type") == "text"],
                    [b for b in res if b.get("type") == "image"])
    if run["status"] == "cancelled":
        assert events[-1]["type"] == "item.started" and events[-1]["item"]["id"] == calls[-1]["id"]
        assert not any(e["type"] == "turn.completed" for e in events)
    else:
        assert events[-1]["type"] == "turn.completed" and len(done) == len(calls)


@pytest.mark.parametrize("run_dir", RUN_DIRS2, **ids)
def test_test2_transcript_format_follows_the_adapter(run_dir):
    run = load_run(run_dir)
    first = json.loads((run_dir / "agent_transcript.jsonl").read_text().splitlines()[0])
    assert (first["type"] == "thread.started") == is_codex(run)
    assert (first["type"] == "session") == is_openai_compat(run)
    if is_openai_compat(run):
        check_openai_compat_transcript(run_dir, run)


@pytest.mark.parametrize("run_dir", RUN_DIRS2, **ids)
def test_test2_turn_timings_fit_together(run_dir):
    run = load_run(run_dir)
    steps = run["steps"]
    done = finished_steps(run)
    assert abs((steps[0]["t_start"] - run["started"]) - steps[0]["llm_wall_s"]) <= EPS
    for prev, s in zip(steps, steps[1:]):
        assert s["t_start"] - s["llm_wall_s"] >= prev["t_start"] + prev["exec_wall_s"] - EPS, s["n"]
    assert run["last_tool_return"] >= done[-1]["t_start"] + done[-1]["exec_wall_s"] - EPS
    if steps[-1]["status"] == "cancelled":
        # its llm_wall_s is the time since the last result went back, so it starts that long after last_tool_return
        assert abs(steps[-1]["t_start"] - steps[-1]["llm_wall_s"] - run["last_tool_return"]) <= EPS
    if "llm_wall_s" in run:
        assert run["llm_wall_s"] == round(sum(s["llm_wall_s"] for s in steps), 1)
        assert run["exec_wall_s"] == round(sum(s["exec_wall_s"] for s in steps), 1)


@pytest.mark.parametrize("run_dir", RUN_DIRS2, **ids)
def test_test2_robot_clock_and_counters(run_dir):
    """Physics is frozen between programs, so each program starts at the robot time the previous one ended. The clock
    is the number of 20 ms ticks (resets do not rewind it), and the plant's counters never go down."""
    ref = module("referee")
    prev = None
    for s in finished_steps(load_run(run_dir)):
        t = s["truth_after"]
        assert s["robot_time_after"] >= s["robot_time_before"], s["n"]
        assert abs(s["robot_time_after"] - t["stats"]["ticks"] * 0.02) < 0.006, s["n"]
        # both numbers are stored rounded to 0.1 mm, so they can differ by one unit in the last place
        assert abs(t["cube_bottom_above_table_m"] - ref.cube_bottom_above_table(t["cube"][2])) <= 1.5e-4, s["n"]
        if prev is not None:
            assert s["robot_time_before"] == prev["robot_time_after"], s["n"]
            for k in ("resets", "falls", "ticks", "camera", "max_cube_lift", "max_lift_hold_s", "hand_furniture_ticks"):
                assert t["stats"].get(k, 0) >= prev["truth_after"]["stats"].get(k, 0), (s["n"], k)
        prev = s


def test_test2_runs_at_the_same_time_had_their_own_plant():
    """Test 2 runs on one pod ran in parallel (the seven sweep runs among them). Each run's plant is addressed by the
    run's name, so runs that overlapped in time must have different names, unlike the two test 1 duvet runs."""
    runs = [load_run(d) for d in RUN_DIRS2]
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            if a["pod"] == b["pod"] and a["started"] < b["last_tool_return"] and b["started"] < a["last_tool_return"]:
                assert a["name"] != b["name"], (a["id"], b["id"])


def test_step_dir_widths():
    assert step_dir(RUN_DIRS1[0], 3).name == "step-03" and RUN_DIRS1[0].parent == RUNS1
    assert step_dir(RUN_DIRS2[0], 3).name == "step-003"
