"""The provenance block of test 2 runs (controller/provenance.py), the prompt files the adapters leave in the run
folder, and tools/verify_run.py. No simulator, agent CLI, network or model: the CLIs are small fake scripts, and the
pod is this machine running provenance.py from standard input, as the pod would.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
from _repo import ROOT, RUN_DIRS1, RUN_DIRS2, SCHEMAS, TEST2, load_module, load_run
from jsonschema import Draft202012Validator

CONTROLLER = TEST2 / "controller"
sys.path.insert(0, str(CONTROLLER))
import provenance as prov  # noqa: E402
from adapters import Session, claude_code, codex, openai_compat, save_prompt  # noqa: E402

verify_run = load_module(ROOT / "tools" / "verify_run.py", "_bench_verify_run")
while str(CONTROLLER) in sys.path:
    sys.path.remove(str(CONTROLLER))
V2 = Draft202012Validator(json.loads((SCHEMAS / "run-test2.schema.json").read_text()))
REQUIRED = json.loads((SCHEMAS / "run-test2.schema.json").read_text())["$defs"]["provenance"]["required"]
HAS_GIT = shutil.which("git") is not None


def errors(data: dict) -> list[str]:
    return [f"{'/'.join(map(str, e.absolute_path))}: {e.message[:200]}" for e in V2.iter_errors(data)]


def nulls_without_reason(block: dict) -> list[str]:
    nulls = [k for k, v in block.items() if v is None] + [k for k, v in block["sha256"].items() if v is None]
    return [k for k in nulls if not block["null_reasons"].get(k)]


def fake_cli(folder: Path, name: str, body: str) -> Path:
    """An executable NAME in FOLDER that runs BODY with this Python."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    path.chmod(0o755)
    return folder


def session(run_dir: Path, cond: str = "harness2") -> Session:
    system = (TEST2 / "prompts" / f"{cond}.md").read_text()
    first = "Task: Pick up the orange cube.\n\nStart by observing the robot with run_robot_code."
    return Session(system_prompt=system, first_message=first, run_dir=run_dir, mcp_server=CONTROLLER / "robot_mcp.py",
                   model="opus", effort="xhigh", timeout_s=3600.0, max_calls=60)


# ---- hashing and the small parsers ----

def test_hashes_match_hashlib(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"\x00robot\n" * 100000)
    assert prov.sha256_file(f) == hashlib.sha256(f.read_bytes()).hexdigest()
    assert prov.sha256_text("Task: é") == hashlib.sha256("Task: é".encode("utf-8")).hexdigest()


def test_folder_listing_skips_bytecode(tmp_path):
    (tmp_path / "sub" / "__pycache__").mkdir(parents=True)
    for name in ("h2.py", "sub/a.json", "sub/__pycache__/h2.cpython-312.pyc", "stale.pyc"):
        (tmp_path / name).write_text("x")
    assert prov.folder_files(tmp_path) == ["h2.py", "sub/a.json"]


SETUPS = load_module(TEST2 / "plant" / "setups.py", "_bench_setups_for_provenance")


@pytest.mark.parametrize("cond", ["bare", "harness", "harness2"])
def test_setup_rules_are_what_setups_py_gives_exec_code(cond):
    values, reasons = prov.setup_rules(TEST2 / "plant" / "setups.py", cond)
    rule = SETUPS.rules(cond)
    assert values == {"program_robot_s": rule["robot_time_s"], "program_wall_s": SETUPS.WALL_S,
                      "walking_policy_allowed": rule["walking_policy"]}
    assert reasons == {}
    assert values["walking_policy_allowed"] is (cond in SETUPS.WALKING_POLICY)


def test_setup_rules_degrade_with_a_reason(tmp_path):
    keys = {"program_robot_s", "program_wall_s", "walking_policy_allowed"}
    values, reasons = prov.setup_rules(tmp_path / "setups.py", "bare", "on the pod")        # a pod from before setups.py
    assert values == dict.fromkeys(keys) and set(reasons) == keys
    assert reasons["program_robot_s"] == "plant/setups.py not found on the pod (plant code from before the per-setup rules)"
    (tmp_path / "broken.py").write_text("ROBOT_TIME_S = {\n")
    values, reasons = prov.setup_rules(tmp_path / "broken.py", "bare")
    assert values == dict.fromkeys(keys) and "could not be loaded" in reasons["program_wall_s"]
    values, reasons = prov.setup_rules(TEST2 / "plant" / "setups.py", "no-such-setup")
    assert values["program_robot_s"] is values["walking_policy_allowed"] is None and values["program_wall_s"]
    assert "gave no answer (ValueError)" in reasons["walking_policy_allowed"]
    (tmp_path / "nowall.py").write_text("def rules(cond):\n    return {'robot_time_s': 1.0, 'walking_policy': False}\n")
    values, reasons = prov.setup_rules(tmp_path / "nowall.py", "bare")
    assert values == {"program_robot_s": 1.0, "program_wall_s": None, "walking_policy_allowed": False}
    assert list(reasons) == ["program_wall_s"]


def test_seed_is_read_from_the_plant_start_line():
    assert prov.seed_from_start_line("log line\nrobot scripted ready, scenario stand, seed 7") == 7
    assert prov.seed_from_start_line("robot dev ready, scenario pick") is None       # plant from before --seed
    assert prov.seed_from_start_line("") is None


def test_seed_option_rejects_negative_and_non_numbers():
    import argparse
    assert prov.seed_arg("0") == 0 and prov.seed_arg("12") == 12
    for bad in ("-1", "1.5", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            prov.seed_arg(bad)


# ---- git ----

def git(repo: Path, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@users.noreply.github.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@users.noreply.github.com")
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env).stdout


@pytest.mark.skipif(not HAS_GIT, reason="git is not installed")
def test_git_state_clean_dirty_and_run_folders(tmp_path):
    repo = tmp_path / "repo"
    (repo / "plant").mkdir(parents=True)
    (repo / "plant" / "server.py").write_text("a\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "one")
    values, reasons = prov.git_state(repo)
    assert values == {"git_commit": git(repo, "rev-parse", "HEAD").strip(), "git_dirty": False, "git_changed": []}
    assert reasons == {}
    (repo / "runs" / "20261214-000000-x").mkdir(parents=True)           # a run being written does not count
    (repo / "runs" / "20261214-000000-x" / "run.json").write_text("{}")
    (repo / "runs-local").mkdir()
    (repo / "runs-local" / "x.json").write_text("{}")
    assert prov.git_state(repo)[0]["git_dirty"] is False
    (repo / "plant" / "server.py").write_text("b\n")
    (repo / "plant" / "new.py").write_text("c\n")
    values, _ = prov.git_state(repo)
    assert values["git_dirty"] is True
    assert values["git_changed"] == ["?? plant/new.py", "M plant/server.py"]


def test_git_state_outside_a_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    values, reasons = prov.git_state(tmp_path)
    assert values == {"git_commit": None, "git_dirty": None, "git_changed": None}
    assert set(reasons) == set(values) and all(reasons.values())


# ---- the whole block ----

def test_scripted_block_has_every_key_and_a_reason_for_every_null():
    block = prov.collect("run_scripted.py", "harness", "local", 0, 2, "robot scripted ready, scenario pick, seed 0")
    assert list(block) == REQUIRED
    assert nulls_without_reason(block) == []
    assert set(block["null_reasons"]) >= {"adapter", "agent_cli_version", "prompt_file", "prompt_via", "first_message_sha256"}
    assert block["seed"] == block["seed_plant_reported"] == 0 and block["plant_side"] == "local"
    for rel in ("controller/run_scripted.py", "controller/core.py", "controller/referee.py", "plant/server.py",
                "plant/exec_code.py", "plant/setups.py", "plant/walk/policy.onnx", "plant/walk/policy_spec.json", "model/kinematics.json",
                "model/standing_qpos.npy", "sdk/robot_sdk.py", "harness/h2.py", "harness/pinch_table.json",
                "model/scene.mjb", "model/robot_only.mjb"):
        assert rel in block["sha256"], rel
    for rel, digest in block["sha256"].items():
        path = TEST2 / rel
        assert digest == (prov.sha256_file(path) if path.is_file() else None), rel
    assert not any(k.startswith("harness2/") for k in block["sha256"])       # only the setup's own harness
    assert block["program_robot_s"] and block["program_wall_s"] and block["walking_policy_allowed"] is False
    run = dict(json.loads(json.dumps(load_run(RUN_DIRS2[0]))), provenance=block)
    assert errors(run) == []


def test_bare_runs_hash_no_harness_and_a_missing_model_file_is_explained(tmp_path):
    root = tmp_path / "t2"
    for rel in ("controller/core.py", "controller/referee.py", "controller/run_scripted.py", "plant/setups.py", "sdk/robot_sdk.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TEST2 / rel, root / rel)
    block = prov.collect("run_scripted.py", "bare", "local", 3, 1, "", root=root)
    assert not any(k.startswith(("harness/", "harness2/")) for k in block["sha256"])
    assert block["sha256"]["model/scene.mjb"] is None
    assert block["null_reasons"]["model/scene.mjb"] == "not found in this checkout"
    assert block["seed"] == 3 and block["seed_plant_reported"] is None and "seed_plant_reported" in block["null_reasons"]
    assert nulls_without_reason(block) == []
    assert "/" + "Users/" not in json.dumps(block) and str(tmp_path) not in json.dumps(block)   # no local paths


def test_model_run_records_adapter_cli_version_and_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(fake_cli(tmp_path / "bin", "claude", 'print("9.9.9 (Claude Code)")\n')))
    s = session(tmp_path / "run")
    block = prov.collect("run.py", "harness2", "local", 0, 60, "robot r ready, scenario carry, seed 0",
                         adapter=claude_code, session=s)
    assert block["adapter"] == "claude_code" and block["agent_cli_version"] == "9.9.9 (Claude Code)"
    assert block["prompt_file"] == "prompts/harness2.md" and block["prompt_via"] == "system_prompt"
    assert block["first_message_sha256"] == prov.sha256_text(s.first_message)
    assert block["sha256"]["prompts/harness2.md"] == prov.sha256_text(s.system_prompt)
    assert block["session_timeout_s"] == 3600.0 and block["walking_policy_allowed"] is True
    assert block["adapter_settings"] is None and "defines no settings()" in block["null_reasons"]["adapter_settings"]
    for rel in ("controller/run.py", "controller/robot_mcp.py", "controller/adapters/__init__.py",
                "controller/adapters/claude_code.py", "harness2/h2.py"):
        assert block["sha256"][rel], rel
    assert nulls_without_reason(block) == []
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    block = prov.collect("run.py", "harness2", "local", 0, 60, "", adapter=claude_code, session=s)
    assert block["agent_cli_version"] is None
    assert block["null_reasons"]["agent_cli_version"] == "the agent CLI was not found on PATH"


def test_codex_runs_record_that_the_prompt_is_in_the_first_message(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(fake_cli(tmp_path / "bin", "codex", "import sys\nsys.exit(3)\n")))
    s = session(tmp_path / "run")
    block = prov.collect("run.py", "harness2", "local", 0, 60, "", adapter=codex, session=s)
    assert block["adapter"] == "codex" and block["prompt_via"] == "first_message"
    assert block["first_message_sha256"] == prov.sha256_text(codex.build_prompt(s.system_prompt, s.first_message))
    assert block["agent_cli_version"] is None and "exited 3" in block["null_reasons"]["agent_cli_version"]


def test_pod_side_runs_from_standard_input_and_degrades_when_the_pod_does_not_answer(tmp_path):
    pod_root = tmp_path / "pod"
    (pod_root / "plant").mkdir(parents=True)
    shutil.copy(TEST2 / "plant" / "setups.py", pod_root / "plant" / "setups.py")
    (pod_root / "plant" / "server.py").write_text("old plant\n")
    sent = []

    def ask_pod(spec_json, program):        # what core.pod does: run "python - SPEC" with the program on stdin
        sent.append(json.loads(spec_json))
        return subprocess.run([sys.executable, "-", spec_json], input=program, capture_output=True, text=True,
                              cwd=pod_root, check=True).stdout

    block = prov.collect("run.py", "harness", "pod1", 0, 60, "", ask_pod=ask_pod)
    spec = sent[0]
    assert spec["files"]["sdk/robot_sdk.py"] == "/srv/sdk/bare/robot_sdk.py" and spec["dirs"] == {"harness": "/srv/sdk/harness"}
    assert spec["files"]["model/robot_only.mjb"] == "/srv/ai/share/robot_only.mjb" and "plant/localplant.py" not in spec["files"]
    assert block["plant_side"] == "pod" and block["plant_python"]
    assert block["sha256"]["plant/server.py"] == prov.sha256_text("old plant\n")     # the pod's copy, not this checkout's
    assert block["null_reasons"]["sdk/robot_sdk.py"] == "not found on the pod"
    assert block["null_reasons"]["harness/"] == "folder not found on the pod"
    assert (block["program_robot_s"], block["walking_policy_allowed"]) == (SETUPS.rules("harness")["robot_time_s"], False)
    assert block["sha256"]["plant/setups.py"] == prov.sha256_file(TEST2 / "plant" / "setups.py")
    assert nulls_without_reason(block) == []

    (pod_root / "plant" / "setups.py").unlink()                                       # a pod synced before setups.py
    block = prov.collect("run.py", "harness", "pod1", 0, 60, "", ask_pod=ask_pod)
    for key in ("program_robot_s", "program_wall_s", "walking_policy_allowed"):
        assert block[key] is None and "not found on the pod" in block["null_reasons"][key], key
    assert block["plant_python"] and nulls_without_reason(block) == []

    def unreachable(spec_json, program):
        raise RuntimeError("pod unreachable: connection refused")

    block = prov.collect("run.py", "harness", "pod1", 0, 60, "", ask_pod=unreachable)
    for key in ("plant_python", "plant_mujoco", "program_robot_s", "walking_policy_allowed", "plant/server.py", "harness/"):
        assert block.get(key, block["sha256"].get(key)) is None, key
        assert block["null_reasons"][key].startswith("could not ask the pod (RuntimeError)"), key
    assert block["sha256"]["controller/core.py"]                                     # the controller side still counts
    assert "connection refused" not in json.dumps(block)                              # raw errors stay on the console
    assert nulls_without_reason(block) == []


def test_schema_rejects_a_damaged_block():
    block = prov.collect("run_scripted.py", "bare", "local", 0, 1, "")
    run = dict(json.loads(json.dumps(load_run(RUN_DIRS2[0]))), provenance=block)
    assert errors(run) == []
    assert errors(dict(run, provenance=dict(block, extra=1)))
    assert errors(dict(run, provenance={k: v for k, v in block.items() if k != "seed"}))
    assert errors(dict(run, provenance=dict(block, seed=-1)))
    assert errors(dict(run, provenance=dict(block, sha256={"plant/server.py": "not a hash"})))
    assert errors(dict(run, provenance=dict(block, sha256={"/abs/server.py": "0" * 64})))
    assert errors(dict(run, model="scripted:x:y"))


# ---- the prompt in the run folder ----

def test_claude_adapter_sends_exactly_what_it_records(tmp_path, monkeypatch):
    """run() with a fake claude: the --system-prompt value and the first stream-json user turn are sent_prompt()."""
    out = tmp_path / "seen.json"
    body = """
        import json, os, sys
        json.dump({"argv": sys.argv[1:], "stdin": sys.stdin.read()}, open(os.environ["FAKE_OUT"], "w"))
    """
    monkeypatch.setenv("PATH", str(fake_cli(tmp_path / "bin", "claude", body)) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("FAKE_OUT", str(out))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    s = session(run_dir)
    assert save_prompt(claude_code, s)
    claude_code.run(s)
    seen = json.loads(out.read_text())
    system, first = claude_code.sent_prompt(s)
    assert seen["argv"][seen["argv"].index("--system-prompt") + 1] == system == s.system_prompt
    turn = json.loads(seen["stdin"])
    assert turn["message"]["content"] == [{"type": "text", "text": first}]
    assert (run_dir / "prompt.txt").read_text(encoding="utf-8") == first


def test_codex_prompt_file_is_the_message_it_sends(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    s = session(run_dir)
    assert save_prompt(codex, s)
    text = (run_dir / "prompt.txt").read_text(encoding="utf-8")
    assert text == codex.build_prompt(s.system_prompt, s.first_message) == codex.sent_prompt(s)[1]
    assert codex.sent_prompt(s)[0] is None and s.system_prompt in text and text.endswith(s.first_message)


def test_openai_compat_records_its_settings_and_never_the_key(tmp_path, monkeypatch, capsys):
    """run.py's order for the OpenAI-compatible adapter against a fake local server: prompt.txt, the provenance block,
    the session. The key is really sent, and pasted into the extra request fields too, yet neither it nor its hash
    is anywhere in the run folder, the block or the console output."""
    from test_openai_compat import FakeServer, completion
    key = "prov-" + "k3y" * 8                        # made up at runtime, like the adapter tests' key
    for k in list(os.environ):
        if k.startswith("OPENAI_COMPAT_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("OPENAI_COMPAT_API_KEY", key)
    monkeypatch.setenv("OPENAI_COMPAT_EXTRA", json.dumps({"temperature": 0.2, "user": "agent-" + key}))
    monkeypatch.setenv("OPENAI_COMPAT_IMAGES", "0")
    run_dir = tmp_path / "20261214-120000-oc-provenance"
    run_dir.mkdir()
    s = Session(system_prompt=(TEST2 / "prompts" / "harness2.md").read_text(), first_message="Task: stand.\n\nStart.",
                run_dir=run_dir, mcp_server=CONTROLLER / "robot_mcp.py", model="openai-compat:fake/model:q4", effort="none",
                timeout_s=60.0, max_calls=5)
    with FakeServer([completion("Nothing to do.")]) as srv:
        monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", srv.url)
        (run_dir / "system.md").write_text(s.system_prompt)
        assert save_prompt(openai_compat, s)
        block = prov.collect("run.py", "harness2", "local", 0, 5, "robot r ready, scenario carry, seed 0",
                             adapter=openai_compat, session=s)
        (run_dir / "run.json").write_text(json.dumps({"provenance": block}))
        openai_compat.run(s)
    assert srv.requests[0]["headers"]["Authorization"] == f"Bearer {key}"          # the key was really in use
    system, first = openai_compat.sent_prompt(s)
    assert srv.requests[0]["body"]["messages"][:2] == [{"role": "system", "content": system}, {"role": "user", "content": first}]
    assert (run_dir / "prompt.txt").read_text(encoding="utf-8") == first
    assert block["prompt_via"] == "system_prompt" and block["first_message_sha256"] == prov.sha256_text(first)
    assert block["agent_cli_version"] is None
    assert block["null_reasons"]["agent_cli_version"] == "no agent CLI: the openai_compat adapter sends the chat requests itself"
    assert block["adapter_settings"] == {"base_url_host": "127.0.0.1", "base_url_local": True, "model_sent": "fake/model:q4",
                                         "images": False, "extra": {"temperature": 0.2, "user": "agent-[REDACTED:api-key]"},
                                         "api_key_sent": True}
    assert block["sha256"]["controller/adapters/openai_compat.py"] and nulls_without_reason(block) == []
    assert errors(dict(json.loads(json.dumps(load_run(RUN_DIRS2[0]))), provenance=block)) == []
    digest = hashlib.sha256(key.encode()).hexdigest()
    forms = (key, key[:12], digest, digest[:12])
    printed = capsys.readouterr()
    files = [p for p in run_dir.rglob("*") if p.is_file()]
    assert {p.name for p in files} >= {"run.json", "prompt.txt", "system.md", "agent_transcript.jsonl"}
    assert "[REDACTED:api-key]" in (run_dir / "agent_transcript.jsonl").read_text()     # it was there to leak
    for text in [p.read_bytes().decode("utf-8", "replace") for p in files] + [json.dumps(block), printed.out, printed.err]:
        assert not [f for f in forms if f in text]
    monkeypatch.setenv("OPENAI_COMPAT_EXTRA", "{not json " + key)                   # settings the session would refuse
    block = prov.collect("run.py", "harness2", "local", 0, 5, "", adapter=openai_compat, session=s)
    assert block["adapter_settings"] is None and "failed (ValueError)" in block["null_reasons"]["adapter_settings"]
    assert key not in json.dumps(block) and digest not in json.dumps(block)


def test_an_adapter_without_sent_prompt_leaves_no_prompt_file(tmp_path):
    old = types.ModuleType("adapters.old")        # an adapter written before sent_prompt and cli_version existed
    assert save_prompt(old, session(tmp_path)) is False and not (tmp_path / "prompt.txt").exists()
    block = prov.collect("run.py", "bare", "local", 0, 60, "", adapter=old, session=session(tmp_path, "bare"))
    assert block["prompt_via"] is None and block["null_reasons"]["prompt_via"] == "adapter old has no sent_prompt()"
    assert block["null_reasons"]["agent_cli_version"] == "adapter old has no cli_version()"


# ---- tools/verify_run.py ----

def test_published_runs_have_no_provenance_and_that_is_not_a_failure(capsys):
    for run_dir in RUN_DIRS1 + RUN_DIRS2:
        res = verify_run.verify(run_dir, ROOT)
        assert res == {"provenance": False, "ok": True, "rows": [], "header": []}, run_dir.name
    assert verify_run.main([str(d) for d in RUN_DIRS2]) == 0
    out = capsys.readouterr().out
    assert out.count("no provenance recorded") == len(RUN_DIRS2)


@pytest.fixture
def made_run(tmp_path, monkeypatch):
    """A small checkout and a run folder whose provenance was collected from it."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    checkout = tmp_path / "checkout"
    t2 = checkout / "test2-freestanding-mujoco"
    for rel in ("controller/core.py", "controller/referee.py", "controller/run.py", "controller/robot_mcp.py",
                "controller/adapters/__init__.py", "controller/adapters/claude_code.py", "plant/exec_code.py",
                "plant/server.py", "sdk/robot_sdk.py", "harness2/h2.py", "harness2/jev.py", "prompts/harness2.md"):
        (t2 / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TEST2 / rel, t2 / rel)
    run_dir = tmp_path / "20261214-120000-made"
    run_dir.mkdir()
    s = session(run_dir)
    (run_dir / "system.md").write_text(s.system_prompt)
    save_prompt(claude_code, s)
    block = prov.collect("run.py", "harness2", "local", 5, 60, "robot made ready, scenario carry, seed 5",
                         adapter=claude_code, session=s, root=t2)
    (run_dir / "run.json").write_text(json.dumps({"id": run_dir.name, "cond": "harness2", "provenance": block}))
    return run_dir, checkout, t2


def statuses(res):
    return {what: status for status, what, _ in res["rows"]}


def test_verify_matches_the_checkout_it_was_made_from(made_run):
    run_dir, checkout, t2 = made_run
    res = verify_run.verify(run_dir, checkout)
    assert res["ok"], res["rows"]
    st = statuses(res)
    assert st["plant/server.py"] == st["harness2/jev.py"] == st["prompt.txt in the run folder"] == "same"
    assert st["system.md in the run folder (= prompts/harness2.md)"] == "same"
    assert st["model/scene.mjb"] == "not recorded"                     # absent when the run was made: not a failure
    assert verify_run.verify(run_dir, t2)["ok"]                          # the test 2 folder itself also works
    assert verify_run.main([str(run_dir), "--checkout", str(checkout)]) == 0


def test_verify_reports_each_kind_of_difference(made_run, capsys):
    run_dir, checkout, t2 = made_run
    (t2 / "plant" / "server.py").write_text("changed\n")
    (t2 / "harness2" / "jev.py").unlink()
    (t2 / "harness2" / "extra.py").write_text("x = 1\n")
    (run_dir / "prompt.txt").write_text("something else")
    res = verify_run.verify(run_dir, checkout)
    st = statuses(res)
    assert not res["ok"]
    assert st["plant/server.py"] == "DIFFERS" and st["harness2/jev.py"] == "MISSING" and st["harness2/extra.py"] == "NEW"
    assert st["prompt.txt in the run folder"] == "DIFFERS" and st["controller/core.py"] == "same"
    assert verify_run.main([str(run_dir), "--checkout", str(checkout)]) == 1
    assert "does NOT match" in capsys.readouterr().out
    data = json.loads((run_dir / "run.json").read_text())
    data["provenance"]["seed_plant_reported"] = 0
    (run_dir / "run.json").write_text(json.dumps(data))
    assert statuses(verify_run.verify(run_dir, checkout))["seed"] == "DIFFERS"
    assert verify_run.main([str(run_dir.parent / "no-such-run")]) == 2
