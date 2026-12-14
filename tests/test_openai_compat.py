"""The OpenAI-compatible adapter (test2-freestanding-mujoco/controller/adapters/openai_compat.py), with no model.

A fake chat completions server runs on 127.0.0.1 inside the tests and plays a scripted conversation. The robot is
faked one level below core.py: core.run_robot_code, the code every adapter's tool calls go through, runs for real
and writes the step folders and run.json, and only the plant behind it (core._local) is replaced by FakePlant. So
the run folders these tests check are what a real session would leave, minus the physics.

The last test is the whole chain on the real local simulator: run.py --pod local, the adapter, the fake server
"writing" tests/stand.py as its tool call, the plant and the referee. It needs a Python with MuJoCo (this one,
<repo>/.venv from docs/quickstart-local.md, or TEST2_SIM_PYTHON) and the built model files, and skips without them.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from _repo import ROOT, SCHEMAS, TEST2
from jsonschema import Draft202012Validator
from test_run_structure import check_openai_compat_transcript

CONTROLLER = TEST2 / "controller"
KEY = "fake-" + "k3y" * 8                      # made up at runtime; no real key is looked for or used anywhere here
NAME = "fake-model"                            # the model name sent; no model is behind it
SCHEMA = json.loads((SCHEMAS / "run-test2.schema.json").read_text())
RUN_V = Draft202012Validator(SCHEMA)
LINE_V = Draft202012Validator({**SCHEMA["$defs"]["openai_compat_transcript_line"], "$defs": SCHEMA["$defs"]})


def png_1x1() -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\xff\x80\x00")) + chunk(b"IEND", b""))


PNG = png_1x1()


def build_site():
    """tools/build_site.py as a module (registered before it runs, which its dataclasses need)."""
    name = "_bench_build_site"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "build_site.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


# ---------------------------------------------------------------- fakes

class FakePlant:
    """Stands in for plant/localplant.py behind core.run_robot_code. Programs that mention robot.show attach one frame,
    programs that mention TASK_COMPLETE print it."""

    def __init__(self, delay_s: float = 0.0):
        self.programs, self.delay_s = [], delay_s

    def exec_program(self, name, run_id, n, cond, code):
        self.programs.append(code)
        time.sleep(self.delay_s)
        images = [{"name": "head.png", "png_b64": base64.b64encode(PNG).decode()}] if "robot.show" in code else []
        out = f"program {n} ran\n" + ("TASK_COMPLETE\n" if "TASK_COMPLETE" in code else "")
        return json.dumps({"output": out, "images": images, "exec_wall_s": 0.01, "robot_time_before": 1.0 * (n - 1),
                           "robot_time_after": 1.0 * n, "truth_after": truth(50 * n)})


def truth(ticks: int) -> dict:
    return {"pelvis": [0.0, 0.0, 1.0], "pelvis_up": 0.99, "cube": [0.0, 0.5, 0.8], "cube_bottom_above_table_m": 0.0,
            "fallen_now": False, "leaning": [], "cube_in_bin": False, "time": ticks * 0.02,
            "stats": {"resets": 0, "falls": 0, "ticks": ticks, "camera": 0, "first_fall_t": None, "max_cube_lift": 0.0,
                      "max_lift_hold_s": 0.0}}


class FakeServer:
    """A scripted OpenAI-compatible server on 127.0.0.1. Each POST takes the next reply from the script; a reply is
    {"status", "json"}, {"status", "sse": [chunks]}, {"drop": True} (close without answering), or a function of the
    request that returns one of these. Every request is kept in .requests as {"path", "headers", "body"}."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                req = {"path": self.path, "headers": dict(self.headers), "body": json.loads(raw)}
                server.requests.append(req)
                reply = server.script.pop(0) if server.script else {"status": 500, "json": {"error": "script ended"}}
                if callable(reply):
                    reply = reply(req)
                if reply.get("drop"):
                    self.close_connection = True
                    return
                if "sse" in reply:
                    body = "".join(f"data: {json.dumps(c)}\n\n" for c in reply["sse"]) + "data: [DONE]\n\n"
                    ctype = "text/event-stream"
                else:
                    body, ctype = json.dumps(reply["json"]), "application/json"
                data = body.encode()
                self.send_response(reply.get("status", 200))
                for k, v in {"Content-Type": ctype, "Content-Length": str(len(data)), **reply.get("headers", {})}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(10)


def completion(content=None, calls=None, model="fake-model-q4"):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = calls
    return {"status": 200, "json": {"id": "chatcmpl-1", "object": "chat.completion", "model": model,
                                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
                                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}}


def call(code=None, note="", cid="call_a", raw=None, name="run_robot_code"):
    args = raw if raw is not None else json.dumps({"code": code, "note": note})
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def streamed(text=None, code=None, note="", cid="call_s"):
    """A streamed reply: text in three pieces, or one tool call whose arguments arrive in three pieces."""
    head = {"id": "chatcmpl-s", "object": "chat.completion.chunk", "model": "fake-model-q4"}
    chunks = [{**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}]
    if text is not None:
        third = max(1, len(text) // 3)
        for piece in (text[:third], text[third:2 * third], text[2 * third:]):
            chunks.append({**head, "choices": [{"index": 0, "delta": {"content": piece}}]})
    else:
        args = json.dumps({"code": code, "note": note})
        third = len(args) // 3
        first = {"index": 0, "id": cid, "type": "function", "function": {"name": "run_robot_code", "arguments": args[:third]}}
        chunks.append({**head, "choices": [{"index": 0, "delta": {"tool_calls": [first]}}]})
        for piece in (args[third:2 * third], args[2 * third:]):
            chunks.append({**head, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]}}]})
    chunks.append({**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop" if text is not None else "tool_calls"}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})
    return {"status": 200, "sse": chunks}


# ---------------------------------------------------------------- set-up

@pytest.fixture
def oc(monkeypatch):
    """The adapter and core.py, with no OPENAI_COMPAT_* settings from the environment, and a recorder for backoff."""
    monkeypatch.syspath_prepend(str(CONTROLLER))
    for k in list(os.environ):
        if k.startswith("OPENAI_COMPAT_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://127.0.0.1:9/v1")     # nothing listens there
    import adapters.openai_compat as mod
    import core
    sleeps = []
    monkeypatch.setattr(mod, "_sleep", sleeps.append)
    monkeypatch.setattr(mod, "sleeps", sleeps, raising=False)
    monkeypatch.setattr(mod, "core", core, raising=False)
    return mod


def new_run(tmp_path, oc, monkeypatch, max_calls=5, plant=None, model=f"openai-compat:{NAME}", effort="none",
            timeout_s=60.0):
    """A run folder as run.py starts it, with a FakePlant behind core.py. Returns the Session."""
    from adapters import Session
    monkeypatch.setattr(oc.core, "_local", lambda: plant or FakePlant())
    run = tmp_path / "20261214-120000-oc-fake"
    run.mkdir()
    system = (TEST2 / "prompts" / "harness.md").read_text()
    (run / "system.md").write_text(system)
    task = oc.core.TASKS["stand"]
    (run / "run.json").write_text(json.dumps({
        "id": run.name, "name": "oc-fake", "pod": "local", "cond": "harness", "scenario": "stand", "task": task,
        "model": f"{model}:{effort}", "adapter": "openai_compat", "status": "running", "steps": [],
        "started": time.time(), "max_calls": max_calls}, indent=1))
    return Session(system_prompt=system, first_message=f"Task: {task}\n\nStart by observing the robot with run_robot_code.",
                   run_dir=run, mcp_server=CONTROLLER / "robot_mcp.py", model=model, effort=effort, timeout_s=timeout_s,
                   max_calls=max_calls)


def finish(oc, run_dir: Path) -> dict:
    """What run.py does after the session: the referee entry and the totals (here from a made-up final truth)."""
    data = json.loads((run_dir / "run.json").read_text())
    if data["status"] == "running":
        data["status"] = "stopped"
    data["referee"] = oc.core.referee("stand", truth(500), {"frames": 500}, data["status"])
    data["finished"] = time.time()
    data["llm_wall_s"] = round(sum(s.get("llm_wall_s", 0) for s in data["steps"]), 1)
    data["exec_wall_s"] = round(sum(s.get("exec_wall_s", 0) for s in data["steps"]), 1)
    (run_dir / "run.json").write_text(json.dumps(data, indent=1))
    return data


def transcript(run_dir: Path) -> list[dict]:
    lines = [json.loads(x) for x in (run_dir / "agent_transcript.jsonl").read_text().splitlines()]
    for line in lines:
        assert list(LINE_V.iter_errors(line)) == [], line
    return lines


def check_run(oc, run_dir: Path) -> dict:
    """run.json valid against the schema, and the transcript matching the step folders as for published runs."""
    data = finish(oc, run_dir)
    if data["steps"]:       # the schema wants at least one step and last_tool_return, as every published run has
        assert [e.message for e in RUN_V.iter_errors(data)] == []
    transcript(run_dir)
    check_openai_compat_transcript(run_dir, data)
    return data


def no_key_anywhere(run_dir: Path, *texts: str) -> None:
    for p in run_dir.rglob("*"):
        if p.is_file():
            assert KEY.encode() not in p.read_bytes(), p
    for t in texts:
        assert KEY not in t


def main_script(code1, code2):
    """A tool call, a streamed tool call that returns a camera frame (and prints TASK_COMPLETE), a reply with a
    malformed call and a call to a tool that does not exist, an HTTP 500, then a streamed final answer."""
    return [
        completion("I will look first.", [call(code1, "look around", "call_a")]),
        streamed(code=code2, note="look through the head camera", cid="call_b"),
        completion(None, [call(raw='{"code": "print(1)"', cid="call_c"), call("ls", cid="call_d", name="shell")]),
        {"status": 500, "json": {"error": {"message": "the model is still loading"}}},
        streamed(text="Done: the robot stood."),
    ]


def run_main(tmp_path, oc, monkeypatch, capsys):
    code1 = "import robot\nprint(robot.observe())"
    code2 = "import robot\nrobot.show('head')\nprint('TASK_COMPLETE')"
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", KEY)
    monkeypatch.setenv("OPENAI_COMPAT_EXTRA", json.dumps({"temperature": 0.2}))
    with FakeServer(main_script(code1, code2)) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch)
        oc.run(s)
    return s, srv, code1, code2, capsys.readouterr()


# ---------------------------------------------------------------- scripted sessions

def test_scripted_session_tool_calls_image_malformed_retry_and_streamed_answer(tmp_path, oc, monkeypatch, capsys):
    s, srv, code1, code2, out = run_main(tmp_path, oc, monkeypatch, capsys)
    reqs = [r["body"] for r in srv.requests]
    assert len(reqs) == 5 and {r["path"] for r in srv.requests} == {"/v1/chat/completions"}
    tool = {"type": "function", "function": {"name": "run_robot_code", "description": oc.core.TOOL_DESCRIPTION,
                                             "parameters": oc.core.TOOL_INPUT_SCHEMA}}
    for r, body in zip(srv.requests, reqs):
        assert r["headers"]["Authorization"] == f"Bearer {KEY}"
        assert (body["model"], body["temperature"], body["tools"]) == (NAME, 0.2, [tool])
        assert body["messages"][:2] == [{"role": "system", "content": s.system_prompt}, {"role": "user", "content": s.first_message}]
    # the first program's result goes back as the tool message, exactly as core.py returned it
    run = json.loads((s.run_dir / "run.json").read_text())
    assert reqs[1]["messages"][-1] == {"role": "tool", "tool_call_id": "call_a",
                                       "content": "program 1 ran\n\n\n[call 1 of 5; 4 left]"}
    # the frame goes back as an image part after the tool message
    last = reqs[2]["messages"][-2:]
    assert last[0]["role"] == "tool" and last[0]["tool_call_id"] == "call_b" and last[0]["content"].endswith("[call 2 of 5; 3 left]")
    assert last[1]["role"] == "user" and last[1]["content"][1] == {
        "type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()}}
    # malformed calls are answered without running anything
    bad = reqs[3]["messages"][-2:]
    assert bad[0]["content"].startswith("Not run: the arguments are not valid JSON")
    assert bad[1]["content"].startswith("Not run: there is no tool named 'shell'")
    assert reqs[4] == reqs[3] and oc.sleeps == [1.0]                   # the 500 was retried once, after 1 s
    # what core.py recorded
    assert [st["note"] for st in run["steps"]] == ["look around", "look through the head camera"]
    assert (s.run_dir / "step-001" / "code.py").read_text() == code1 + "\n"
    assert (s.run_dir / "step-002" / "head.png").read_bytes() == PNG
    assert run["steps"][1]["images"] == ["head.png"] and run["status"] == "complete"
    lines = transcript(s.run_dir)
    assert lines[-1]["reason"] == "final_answer" and lines[-1]["final"] == "Done: the robot stood."
    assert lines[0]["api_key"] is True and lines[0]["extra"] == {"temperature": 0.2}
    assert [x["retry_in_s"] for x in lines if x["type"] == "response" and "error" in x] == [1.0]
    check_run(oc, s.run_dir)
    no_key_anywhere(s.run_dir, out.err, out.out)


def test_the_transcript_check_notices_damage(tmp_path, oc, monkeypatch, capsys):
    """check_openai_compat_transcript (tests/test_run_structure.py) fails on a transcript that no longer matches
    the step folders: other code, a lost tool result, a swapped frame, a tool result that is not core.py's."""
    s, *_ = run_main(tmp_path, oc, monkeypatch, capsys)
    run = finish(oc, s.run_dir)
    path = s.run_dir / "agent_transcript.jsonl"
    good = path.read_text()
    check_openai_compat_transcript(s.run_dir, run)

    def damaged(edit):
        lines = [json.loads(x) for x in good.splitlines()]
        edit(lines)
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
        with pytest.raises((AssertionError, KeyError)):
            check_openai_compat_transcript(s.run_dir, run)

    def msgs(lines, role):
        return [x["message"] for x in lines if x["type"] == "message" and x["message"]["role"] == role]

    def other_code(lines):
        msgs(lines, "assistant")[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({"code": "print(2)", "note": "look around"})

    def lost_result(lines):
        lines.remove(next(x for x in lines if x["type"] == "message" and x["message"]["role"] == "tool"))

    def other_frame(lines):
        next(p for m in msgs(lines, "user") if isinstance(m["content"], list) for p in m["content"]
             if p["type"] == "image_url")["sha256"] = "0" * 64

    def other_result(lines):
        msgs(lines, "tool")[0]["content"] = "program 1 ran\n"

    for edit in (other_code, lost_result, other_frame, other_result):
        damaged(edit)
    path.write_text(good)


def test_the_log_browser_renders_an_openai_compat_run(tmp_path, oc, monkeypatch, capsys):
    s, *_ = run_main(tmp_path, oc, monkeypatch, capsys)
    finish(oc, s.run_dir)
    bs = build_site()
    root = tmp_path / "repo"
    shutil.copytree(s.run_dir, root / "test2-freestanding-mujoco" / "runs" / s.run_dir.name)
    stats = bs.build(root, tmp_path / "site")
    assert stats["failed"] == [] and stats["per_test"] == {"test2-freestanding-mujoco": {"found": 1, "rendered": 1}}
    assert bs.check_site(tmp_path / "site") == []
    page = (tmp_path / "site" / "test2-freestanding-mujoco" / s.run_dir.name / "index.html").read_text()
    assert "Done: the robot stood." in page and "I will look first." in page
    assert "<dt>Called through</dt><dd>openai-compat</dd>" in page and "fake-model-q4" in page
    assert "matched by code text" not in page
    assert (tmp_path / "site" / "test2-freestanding-mujoco" / s.run_dir.name / "step-002" / "head.png").is_file()
    run = bs.load_run(bs.TESTS[1], root / "test2-freestanding-mujoco" / "runs" / s.run_dir.name, root, {})
    assert (run.via, run.model_name, run.effort, run.model_exact) == ("openai-compat", NAME, "none", "fake-model-q4")
    assert [len(st.said) for st in run.steps] == [1, 0]


def test_a_model_that_keeps_calling_stops_at_the_call_limit(tmp_path, oc, monkeypatch):
    def again(req):
        n = len(srv.requests)
        return completion(None, [call(f"print({n})", f"call {n}", f"call_{n}")])
    with FakeServer([again] * 10) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch, max_calls=2)
        oc.run(s)
    # calls 1 and 2 run; core.py refuses call 3; the model gets one more reply and calls again, which ends it
    assert len(srv.requests) == 4
    tools = [m for m in srv.requests[3]["body"]["messages"] if m["role"] == "tool"]
    assert [t["content"].split("\n")[0] for t in tools] == ["program 1 ran", "program 2 ran",
                                                            "Tool-call budget used up. Stop now and reply with a one-line summary."]
    run = json.loads((s.run_dir / "run.json").read_text())
    assert run["status"] == "out_of_calls" and len(run["steps"]) == 2
    end = transcript(s.run_dir)[-1]
    assert (end["reason"], end["calls"], end["steps"], end["turns"]) == ("call_limit", 4, 2, 4)
    check_run(oc, s.run_dir)


def test_a_model_that_never_makes_a_valid_call_stops_at_the_turn_limit(tmp_path, oc, monkeypatch):
    with FakeServer([lambda req: completion(None, [call(raw="{oops", cid="x")])] * 20) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch, max_calls=1)
        oc.run(s)
    assert len(srv.requests) == 1 + oc.EXTRA_TURNS
    end = transcript(s.run_dir)[-1]
    assert (end["reason"], end["steps"]) == ("turn_limit", 0)
    ids = [c["id"] for m in srv.requests[-1]["body"]["messages"] for c in m.get("tool_calls", [])]
    assert len(ids) == len(set(ids)) == oc.EXTRA_TURNS               # the reused id "x" was made unique
    assert json.loads((s.run_dir / "run.json").read_text())["steps"] == []


def test_the_time_limit_stops_before_the_next_program_and_request(tmp_path, oc, monkeypatch):
    two = completion(None, [call("print(1)", "slow", "call_1"), call("print(2)", "never runs", "call_2")])
    with FakeServer([two, completion("late")]) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch, plant=FakePlant(delay_s=1.2), timeout_s=1.0)
        oc.run(s)
    assert len(srv.requests) == 1
    lines = transcript(s.run_dir)
    tools = [x["message"]["content"] for x in lines if x["type"] == "message" and x["message"]["role"] == "tool"]
    assert tools[0].startswith("program 1 ran") and tools[1] == "Not run: the session time limit was reached."
    assert lines[-1]["reason"] == "time_limit"
    check_run(oc, s.run_dir)


def test_text_only_mode_sends_no_images_and_says_so(tmp_path, oc, monkeypatch):
    monkeypatch.setenv("OPENAI_COMPAT_IMAGES", "0")
    with FakeServer([completion(None, [call("robot.show('head')", "frame")]), completion("ok")]) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch)
        oc.run(s)
    sent = srv.requests[1]["body"]["messages"]
    assert not [p for m in sent if isinstance(m["content"], list) for p in m["content"] if p.get("type") == "image_url"]
    assert sent[-1] == {"role": "user", "content": "Call 1 attached 1 image (head.png). This session is text only, so they are not shown."}
    assert (s.run_dir / "step-001" / "head.png").read_bytes() == PNG          # the frame is still saved
    assert transcript(s.run_dir)[0]["images"] is False
    check_run(oc, s.run_dir)


# ---------------------------------------------------------------- HTTP errors, retries and the key

def test_transient_errors_are_retried_with_backoff(tmp_path, oc, monkeypatch):
    script = [{"status": 503, "json": {"error": "busy"}}, {"drop": True},
              {"status": 429, "json": {"error": "slow down"}, "headers": {"Retry-After": "7"}}, completion("fine")]
    with FakeServer(script) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch)
        oc.run(s)
    assert len(srv.requests) == 4 and oc.sleeps == [1.0, 2.0, 7.0]      # doubling, then the server's Retry-After
    lines = transcript(s.run_dir)
    assert [x["status"] for x in lines if x["type"] == "response"] == [503, None, 429, 200]
    assert lines[-1]["reason"] == "final_answer"
    check_run(oc, s.run_dir)


def test_a_server_that_keeps_failing_ends_the_session_with_an_error(tmp_path, oc, monkeypatch):
    with FakeServer([{"status": 500, "json": {"error": "down"}}] * 10) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch)
        with pytest.raises(RuntimeError, match=r"request failed after 6 tries: HTTP 500"):
            oc.run(s)
    assert len(srv.requests) == oc.ATTEMPTS == 6 and oc.sleeps == [1.0, 2.0, 4.0, 8.0, 16.0]
    assert transcript(s.run_dir)[-1]["reason"] == "error"


def test_401_is_a_clear_error_and_the_key_is_never_written(tmp_path, oc, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", KEY)
    echo = lambda req: {"status": 401, "json": {"error": {"message": f"bad key: {req['headers']['Authorization']}"}}}  # noqa: E731
    with FakeServer([echo]) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch)
        with pytest.raises(RuntimeError) as err:
            oc.run(s)
    msg = str(err.value)
    assert "HTTP 401" in msg and "OPENAI_COMPAT_API_KEY" in msg and "[REDACTED:api-key]" in msg
    assert len(srv.requests) == 1 and oc.sleeps == []                   # not retried
    end = transcript(s.run_dir)[-1]
    assert end["reason"] == "error" and "[REDACTED:api-key]" in end["detail"]
    out = capsys.readouterr()
    no_key_anywhere(s.run_dir, msg, out.err, out.out)


def test_a_key_echoed_back_by_the_server_is_redacted_and_never_run(tmp_path, oc, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", KEY)
    leak = completion(f"The key is {KEY}.", [call(f"print('{KEY}')", "leak")])
    with FakeServer([leak, completion("ok")]) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        s = new_run(tmp_path, oc, monkeypatch)
        oc.run(s)
    assert json.loads((s.run_dir / "run.json").read_text())["steps"] == []
    assert srv.requests[1]["body"]["messages"][-1]["content"].startswith("Not run: the arguments contain the API key")
    assert "[REDACTED:api-key]" in (s.run_dir / "agent_transcript.jsonl").read_text()
    out = capsys.readouterr()
    no_key_anywhere(s.run_dir, out.err, out.out)


def test_redirects_are_not_followed(tmp_path, oc, monkeypatch):
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", KEY)
    with FakeServer([completion("should not be reached")]) as other:
        with FakeServer([{"status": 307, "json": {}, "headers": {"Location": other.url + "/chat/completions"}}]) as srv:
            monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
            s = new_run(tmp_path, oc, monkeypatch)
            with pytest.raises(RuntimeError, match="HTTP 307"):
                oc.run(s)
    assert len(srv.requests) == 1 and other.requests == []


# ---------------------------------------------------------------- configuration

def test_endpoint_rules(oc):
    ep = oc.endpoint
    assert ep("http://127.0.0.1:8080/v1", KEY) == "http://127.0.0.1:8080/v1/chat/completions"
    assert ep("http://localhost:1234/v1/", KEY) == "http://localhost:1234/v1/chat/completions"
    assert ep("http://[::1]:8000/v1", KEY) == "http://[::1]:8000/v1/chat/completions"
    assert ep("https://models.example.org/v1/chat/completions", KEY) == "https://models.example.org/v1/chat/completions"
    assert ep("http://192.168.1.20:11434/v1", None) == "http://192.168.1.20:11434/v1/chat/completions"
    for bad in ("http://192.168.1.20:11434/v1", "http://models.example.org/v1", "http://0.0.0.0:8000/v1"):
        with pytest.raises(ValueError, match="plain http"):
            ep(bad, KEY)
    for bad in ("file:///etc/hosts", "ftp://127.0.0.1/v1", "127.0.0.1:8080/v1", "http:///v1"):
        with pytest.raises(ValueError, match="http:// or https://"):
            ep(bad, None)
    with pytest.raises(ValueError) as err:
        ep("http://someone:hunter2hunter2@127.0.0.1/v1", None)
    assert "hunter2" not in str(err.value)
    with pytest.raises(ValueError, match="query"):
        ep("http://127.0.0.1/v1?api_key=abc", None)
    assert oc.is_local(oc.urllib.parse.urlsplit(oc.DEFAULT_BASE_URL).hostname)


def test_model_names(oc, monkeypatch):
    assert oc.model_name("openai-compat:qwen-like:8b") == "qwen-like:8b"
    assert oc.model_name("openai-compat:org/some-model-GGUF:Q4_K_M") == "org/some-model-GGUF:Q4_K_M"
    monkeypatch.setenv("OPENAI_COMPAT_MODEL", "from-env")
    assert oc.model_name("openai-compat") == "from-env" and oc.model_name("openai-compat:given") == "given"
    monkeypatch.delenv("OPENAI_COMPAT_MODEL")
    for bad in ("openai-compat", "openai-compat:", "openai-compat:two words", "openai-compatible:x"):
        with pytest.raises(ValueError):
            oc.model_name(bad)
    pattern = SCHEMA["properties"]["model"]
    good = Draft202012Validator(pattern)
    assert good.is_valid("openai-compat:org/some-model-GGUF:Q4_K_M:none") and good.is_valid("openai-compat:high")
    assert good.is_valid("opus:xhigh") and not good.is_valid("openai-compat:two words:none")
    from adapters import for_model
    assert for_model("openai-compat:x").__name__ == "adapters.openai_compat"
    assert for_model("gpt-6.3-astra").__name__ == "adapters.codex" and for_model("opus").__name__ == "adapters.claude_code"


@pytest.mark.parametrize("env, problem", [
    ({"OPENAI_COMPAT_EXTRA": "{not json"}, "not valid JSON"),
    ({"OPENAI_COMPAT_EXTRA": "[1]"}, "JSON object"),
    ({"OPENAI_COMPAT_EXTRA": '{"messages": []}'}, "must not set messages"),
    ({"OPENAI_COMPAT_EXTRA": '{"reasoning_effort": "high"}'}, "but --effort is 'none'"),
    ({"OPENAI_COMPAT_API_KEY": "short"}, "shorter than 8"),
    ({"OPENAI_COMPAT_IMAGES": "maybe"}, "must be 1 or 0"),
    ({"OPENAI_COMPAT_API_KEY": KEY, "OPENAI_COMPAT_BASE_URL": "http://models.example.org/v1"}, "plain http"),
])
def test_bad_settings_stop_the_session_before_any_request(tmp_path, oc, monkeypatch, env, problem):
    with FakeServer([]) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        s = new_run(tmp_path, oc, monkeypatch)
        with pytest.raises(ValueError, match=problem):
            oc.run(s)
    assert srv.requests == [] and not (s.run_dir / "agent_transcript.jsonl").exists()


def test_reasoning_effort_is_sent_when_it_matches(tmp_path, oc, monkeypatch):
    monkeypatch.setenv("OPENAI_COMPAT_EXTRA", '{"reasoning_effort": "high", "stream": true}')
    with FakeServer([streamed(text="nothing to do")]) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        oc.run(new_run(tmp_path, oc, monkeypatch, effort="high"))
    body = srv.requests[0]["body"]
    assert (body["reasoning_effort"], body["stream"]) == ("high", True) and "Authorization" not in srv.requests[0]["headers"]


def test_robot_mcp_serves_the_shared_tool_definition(tmp_path):
    """robot_mcp.py lists the same tool the adapter sends: one definition in core.py. A call that the harness cannot
    run (here: no run.json) still comes back as a harness error, as before core.call_tool existed."""
    asks = [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "run_robot_code", "arguments": {"code": "print(1)"}}}]
    p = subprocess.run([sys.executable, str(CONTROLLER / "robot_mcp.py")], input="".join(json.dumps(a) + "\n" for a in asks),
                       capture_output=True, text=True, timeout=60, env={**os.environ, "RUN_DIR": str(tmp_path)})
    listed, called = (json.loads(x) for x in p.stdout.splitlines())
    tool = listed["result"]["tools"][0]
    assert called["result"]["isError"] is True and called["result"]["content"][0]["text"].startswith("harness error: ")
    assert list(tmp_path.iterdir()) == []
    sys.path.insert(0, str(CONTROLLER))
    try:
        import core
    finally:
        sys.path.remove(str(CONTROLLER))
    assert tool == {"name": "run_robot_code", "description": core.TOOL_DESCRIPTION, "inputSchema": core.TOOL_INPUT_SCHEMA}


# ---------------------------------------------------------------- the whole chain on the local simulator

def simulator_python():
    for cand in (os.environ.get("TEST2_SIM_PYTHON"), sys.executable, str(ROOT / ".venv" / "bin" / "python")):
        if cand and Path(cand).is_file() and subprocess.run([cand, "-c", "import mujoco, numpy"],
                                                            capture_output=True, timeout=120).returncode == 0:
            return cand
    return None


def test_end_to_end_stand_on_the_local_plant(tmp_path):
    """run.py --pod local with the adapter: the fake server sends tests/stand.py as its one tool call, the real plant
    runs it, the referee scores it. The controller is copied into a scratch tree, so the run folder lands there and
    not in runs/; the plant, prompts, SDKs and model files are the repo's own."""
    py = simulator_python()
    if py is None:
        pytest.skip("no Python with MuJoCo (set TEST2_SIM_PYTHON, see docs/quickstart-local.md)")
    if not all((TEST2 / "model" / f).is_file() for f in ("scene.mjb", "robot_only.mjb")):
        pytest.skip("model files not built: python test2-freestanding-mujoco/plant/export_model.py --mjb-only")
    tree = tmp_path / "repo" / "test2-freestanding-mujoco"
    shutil.copytree(CONTROLLER, tree / "controller", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("plant", "prompts", "model", "sdk", "harness", "harness2"):
        (tree / name).symlink_to(TEST2 / name, target_is_directory=True)
    stand = (TEST2 / "tests" / "stand.py").read_text()

    def answer_after_program(req):
        assert req["body"]["messages"][-1]["content"].endswith("[call 1 of 3; 2 left]")
        return completion("The robot stood through the whole program.")

    local = tempfile.mkdtemp(prefix="llmh-")            # short: the plant's Unix socket paths must fit in ~100 bytes
    try:
        with FakeServer([completion(None, [call(stand, "stand check from tests/stand.py")]), answer_after_program]) as srv:
            env = {k: os.environ[k] for k in ("PATH", "HOME", "USER", "LANG", "TMPDIR", "SYSTEMROOT") if k in os.environ}
            env.update(OPENAI_COMPAT_BASE_URL=srv.url, ROBOT_LOCAL_DIR=local, JEV_PROXY="http://127.0.0.1:9")
            p = subprocess.run([py, str(tree / "controller" / "run.py"), "--pod", "local", "--cond", "harness",
                                "--scenario", "stand", "--label", "oc-e2e", "--model", "openai-compat:scripted-stand",
                                "--effort", "none", "--max-calls", "3", "--timeout-h", "0.1"],
                               env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
        assert not (Path(local) / "run" / "oc-e2e.pid").exists()      # run.py shut the plant down
    finally:
        shutil.rmtree(local, ignore_errors=True)
    assert len(srv.requests) == 2
    (run_dir,) = [d for d in (tree / "runs").iterdir() if d.is_dir()]
    run = json.loads((run_dir / "run.json").read_text())
    assert run["referee"]["success"] is True and run["status"] == "stopped" and "session_error" not in run
    assert (run["adapter"], run["model"], len(run["steps"])) == ("openai_compat", "openai-compat:scripted-stand:none", 1)
    assert (run_dir / "step-001" / "code.py").read_text() == stand + "\n"
    assert [e.message for e in RUN_V.iter_errors(run)] == []
    assert transcript(run_dir)[-1]["reason"] == "final_answer"
    check_openai_compat_transcript(run_dir, run)
    bs = build_site()
    stats = bs.build(tmp_path / "repo", tmp_path / "site")
    assert stats["failed"] == [] and bs.check_site(tmp_path / "site") == []
