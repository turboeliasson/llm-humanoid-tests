#!/usr/bin/env python3
"""Build a static log browser for the run folders of both tests.

Standard library only. It reads every run folder under
test1-arms-isaaclab/runs/ and test2-freestanding-mujoco/runs/ and writes a
self-contained site (HTML pages, one CSS file, one JS file and copies of the
camera frames) into an output directory, by default _site/ at the repo root.

    python3 tools/build_site.py               # build into _site/
    python3 tools/build_site.py --out DIR     # build somewhere else
    python3 tools/build_site.py --check       # build into a temp dir and check it

--check exits non-zero if any run folder failed to render, any page is not
well formed, any internal link or anchor is broken, or any page loads a
resource from another site.

Everything that comes from the logs is escaped. Model output and program
output are untrusted text and are never inserted as HTML.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote

REPO_URL = "https://github.com/turboeliasson/llm-humanoid-tests"
BRANCH = "main"
HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent
ASSET_DIR = HERE / "site"
MARKER = ".log-browser"

STEP_RE = re.compile(r"^step-(\d+)$")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
TEXT_EXTS = {".json", ".jsonl", ".md", ".txt", ".log", ".yaml", ".yml", ".csv", ".py"}
EFFORTS = {"minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent"}
INLINE_TEXT_LIMIT = 64 * 1024        # extra run files shown inline up to this size
BLOCK_LIMIT = 400_000                # longest code or output block shown on a page
OUTPUT_COLLAPSE_LINES = 30
OUTPUT_COLLAPSE_CHARS = 3000

TESTS = [
    {
        "dir": "test1-arms-isaaclab",
        "title": "Test 1: arms and hands only, pelvis fixed",
        "blurb": [
            "Isaac Lab 3 with the Newton (MuJoCo Warp) backend at 400 Hz. Task: pick up a 5 cm cube, "
            "lift it 10 cm and hold it for 2 seconds. The prompt has the finger angles from NVIDIA's "
            "scripted pinch demo, and the second prompt version adds lessons from earlier failed "
            "attempts, so this is not a cold start.",
            "Test 1 run.json files do not record falls or resets, so those columns are left out here.",
        ],
    },
    {
        "dir": "test2-freestanding-mujoco",
        "title": "Test 2: free-standing robot",
        "blurb": [
            "MuJoCo. Three tasks: pick the cube, walk 1 m to the table, and carry the cube to a bin "
            "1.3 m to the left. A reset means the model asked for the robot to be stood back up.",
        ],
    },
]

# Prompt files of test 1, in the order the README lists them.
TEST1_PROMPTS = {
    "system.md": "v1",
    "system_v2.md": "v2 with lessons",
    "system_v3_fullhand.md": "full hand",
    "system_v4_bed.md": "duvet",
}
# Setups of test 2 as the README names them.
TEST2_CONDS = {
    "bare": ("Bare", "prompts/bare.md"),
    "harness": ("Harness 1", "prompts/harness.md"),
    "harness2": ("Harness 2", "prompts/harness2.md"),
}
KNOWN_MODELS = {
    "gpt-6-astra": "GPT-6 Astra",
    "gemini-4-argon": "Gemini 4 Argon",
    "gemini-4-argon-high": "Gemini 4 Argon",
}
# run.json keys shown elsewhere on the page or not useful to readers.
META_KEYS = {
    "id", "name", "label", "task", "model", "status", "steps", "started", "finished",
    "last_tool_return", "max_calls", "harness", "system_prompt", "cond", "scenario",
    "llm_wall_s", "exec_wall_s", "note", "referee", "api", "viewer", "pod", "video_on_pod",
}

INTRO = [
    "Can a general LLM drive a humanoid robot just by writing Python? These are the full run logs of "
    "two small simulation tests from November 2026. Robot: Unitree H2 Plus with two Sharpa Wave hands, "
    "75 actuated joints.",
    "The model gets one tool: run a Python program on the robot and read what it printed. Physics is "
    "frozen while it thinks. A separate referee script reads the simulator state and decides pass or "
    "fail. The model saying \"task complete\" does not count.",
]
FALLBACK_COMPARISON_CAVEAT = (
    "Opus and Fable never ran in the same setup in test 2, so that table is not a model comparison."
)


# ---------------------------------------------------------------------------
# Escaping and small helpers

_CTRL_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f‪-‮⁦-⁩]")


def clean(text: str) -> str:
    """Normalise newlines and make control and bidi characters visible."""
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _CTRL_RE.sub(
        lambda m: ("\\x%02x" if ord(m.group()) < 0x100 else "\\u%04x") % ord(m.group()), text
    )


def esc(value) -> str:
    if value is None:
        return ""
    return html.escape(clean(str(value)), quote=True)


def url_path(rel: str) -> str:
    """Percent-encode a relative path for use in href or src."""
    return quote(rel, safe="/")


def gh(rel: str, is_dir: bool = False) -> str:
    return f"{REPO_URL}/{'tree' if is_dir else 'blob'}/{BRANCH}/{url_path(rel)}"


def num(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_text(path: Path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return None


def fmt_json(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def fmt_dur(seconds, robot: bool = False) -> str:
    if seconds is None:
        return "not recorded"
    if seconds < 120:
        return f"{seconds:.1f} s"
    text = f"{seconds / 60:.1f} min"
    return f"{text} ({seconds:.1f} s)" if robot else text


def fmt_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / 1024 / 1024:.1f} MB"


def png_size(path: Path):
    try:
        with path.open("rb") as fh:
            head = fh.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
            return struct.unpack(">II", head[16:24])
    except OSError:
        pass
    return None


def plain_markdown(text: str) -> str:
    return re.sub(r"\*\*|`", "", " ".join(text.split()))


def shorten(text: str, limit: int = 110) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Data model

@dataclass
class Step:
    n: int
    dirname: str | None = None
    status: str | None = None
    note: str | None = None
    said: list = field(default_factory=list)
    code: str | None = None
    code_source: str | None = None
    harness_lines: int = 0
    output: str | None = None
    output_source: str | None = None
    think: float | None = None
    exec_s: float | None = None
    robot: float | None = None
    t_start: float | None = None
    images: list = field(default_factory=list)
    missing_images: list = field(default_factory=list)
    events: str | None = None
    events_count: int = 0
    events_source: str | None = None
    truth: dict | None = None
    files: list = field(default_factory=list)
    fell: int = 0
    reset: int = 0
    tags: list = field(default_factory=list)


@dataclass
class Run:
    test: dict
    run_id: str
    path: Path
    rel: str
    raw: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    model_raw: str = ""
    model_exact: str | None = None
    model_exact_source: str | None = None
    model_name: str = "unknown"
    model_pretty: str = "unknown"
    effort: str | None = None
    via: str | None = None
    task: str = ""
    task_short: str = ""
    setup_key: str = ""
    setup_label: str = ""
    setup_order: tuple = (99, "")
    prompt_rel: str | None = None
    prompt_note: str | None = None
    run_prompt: str | None = None
    verdict: str | None = None
    referee: dict | None = None
    wall: float | None = None
    wall_source: str = ""
    wall_lower_bound: bool = False
    think: float | None = None
    robot: float | None = None
    programs: int = 0
    falls: int | None = None
    resets: int | None = None
    falls_source: str | None = None
    caveat: str | None = None
    notes: list = field(default_factory=list)
    extras: dict = field(default_factory=dict)
    final_message: str | None = None
    debrief: str | None = None
    run_files: list = field(default_factory=list)
    step_dirs: int = 0
    failed: bool = False

    @property
    def page(self) -> str:
        return f"{self.test['dir']}/{self.run_id}/index.html"


# ---------------------------------------------------------------------------
# Reading the repo

def readme_comparison_caveat(root: Path) -> str:
    text = read_text(root / "README.md") or ""
    section = re.search(r"^## Caveats\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if section:
        for item in re.findall(r"^- (.+(?:\n {2,}.+)*)", section.group(1), re.M):
            if "model comparison" in item:
                return plain_markdown(item)
    return FALLBACK_COMPARISON_CAVEAT


def sdk_caveats(root: Path) -> dict:
    """Runs listed under 'Benchmark caveat' in the test 1 README, label -> text."""
    text = read_text(root / "test1-arms-isaaclab" / "README.md") or ""
    section = re.search(r"^## Benchmark caveat.*?$(.*?)(?=^## |\Z)", text, re.M | re.S)
    found = {}
    if section:
        for m in re.finditer(r"^- ([\w.\-]+): (from turn (\d+) of \d+)", section.group(1), re.M):
            found[m.group(1)] = (m.group(2), int(m.group(3)))
    return found


def git_commit(root: Path):
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:7]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def discover(root: Path):
    for test in TESTS:
        runs_dir = root / test["dir"] / "runs"
        if not runs_dir.is_dir():
            continue
        for path in sorted(runs_dir.iterdir()):
            if path.name.startswith(".") or not path.is_dir():
                continue
            children = list(path.iterdir())
            if (path / "run.json").is_file() or any(STEP_RE.match(c.name) for c in children):
                yield test, path


def model_info(run: Run) -> None:
    raw_model = str(run.raw.get("model") or "")
    run.model_raw = raw_model
    parts = [p for p in raw_model.split(":") if p]
    # The last part is the effort level (low ... xhigh, max, ultra, persistent): plain letters,
    # unlike model names, which have digits or hyphens.
    if len(parts) > 1 and (parts[-1].lower() in EFFORTS or re.fullmatch(r"[a-z]+", parts[-1])):
        run.effort = parts.pop()
    if len(parts) > 1:
        run.via = parts[0]
    run.model_name = parts[-1] if parts else "unknown"
    if parts and parts[0] == "openai-compat":    # openai-compat:<model name>:<effort>; the name may hold colons
        run.via = parts[0]
        run.model_name = ":".join(parts[1:]) or run.model_exact or "unknown"
    label = str(run.raw.get("label") or run.raw.get("name") or run.run_id)
    pretty = None
    for cand in (run.model_exact, run.model_name):
        if not cand:
            continue
        if cand in KNOWN_MODELS:
            pretty = KNOWN_MODELS[cand]
            break
        m = re.fullmatch(r"claude-([a-z]+)-(\d+)-(\d+)", cand)
        if m:
            pretty = f"{m.group(1).title()} {m.group(2)}.{m.group(3)}"
            break
        m = re.fullmatch(r"gpt-(\d+(?:\.\d+)?)-([a-z]+)", cand)
        if m:
            pretty = f"GPT-{m.group(1)} {m.group(2).title()}"
            break
    if pretty is None:
        m = re.search(re.escape(run.model_name) + r"-(\d+(?:\.\d+)+)", label)
        pretty = f"{run.model_name.title()} {m.group(1)}" if m else run.model_name
    run.model_pretty = pretty


def task_info(run: Run) -> None:
    task = run.raw.get("task")
    run.task = str(task) if task is not None else ""
    if run.raw.get("scenario"):
        run.task_short = str(run.raw["scenario"])
        return
    low = run.task.lower()
    if "duvet" in low:
        run.task_short = "duvet cover"
    elif "whole hand" in low:
        run.task_short = "pick, whole hand"
    elif "cube" in low and "pick" in low:
        run.task_short = "pick"
    else:
        run.task_short = " ".join(run.task.split()[:4]) or "unknown"


def setup_info(run: Run, root: Path) -> None:
    raw, test_dir = run.raw, run.test["dir"]
    if not raw:
        run.setup_key, run.setup_label, run.setup_order = "unknown", "Setup not recorded", (999, "")
    elif "cond" in raw or test_dir.startswith("test2"):
        cond = str(raw.get("cond") or "unknown")
        label, prompt = TEST2_CONDS.get(cond, (cond, None))
        order = list(TEST2_CONDS).index(cond) if cond in TEST2_CONDS else len(TEST2_CONDS)
        run.setup_key, run.setup_label, run.setup_order = cond, label, (order, cond)
        run.prompt_rel = f"{test_dir}/{prompt}" if prompt else None
    else:
        recorded = raw.get("system_prompt")
        prompt = str(recorded) if recorded else "system.md"
        harness = str(raw.get("harness") or "per-turn")
        version = TEST1_PROMPTS.get(prompt)
        name = f"{prompt} ({version})" if version else prompt
        run.setup_key = f"{prompt}|{harness}"
        run.setup_label = f"Prompt {name}, {harness} harness"
        order = list(TEST1_PROMPTS).index(prompt) if prompt in TEST1_PROMPTS else len(TEST1_PROMPTS)
        run.setup_order = (order, run.setup_key)
        run.prompt_rel = f"{test_dir}/prompts/{prompt}"
        if not recorded:
            run.prompt_note = (
                "run.json does not name the prompt. The version 1 runs used prompts/system.md, "
                "as the README says."
            )
    if run.prompt_rel and not (root / run.prompt_rel).is_file():
        run.prompt_note = f"{run.prompt_rel} is not in the repo."
        run.prompt_rel = None
    for cand in ("system.md", "prompt.md", "system_prompt.md"):
        if (run.path / cand).is_file():
            run.run_prompt = cand
            break


def load_transcript(path: Path):
    """Read program calls, the messages before them and the final message.

    Handles the Claude Code stream-json format (assistant text and tool_use blocks), the
    Codex exec event format (item.* events with agent_message and mcp_tool_call items) and the
    OpenAI-compatible adapter's format (session, message and response lines, see
    controller/adapters/openai_compat.py). For the last, only calls that ran as a step count.
    """
    tool_uses, pending, seen_items = [], [], set()
    final = exact = None
    oc_calls, oc_final, oc_replied = {}, None, False
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            kind = obj.get("type")
            if kind == "system" and obj.get("subtype") == "init" and isinstance(obj.get("model"), str):
                exact = obj["model"]
            elif kind == "assistant":
                content = (obj.get("message") or {}).get("content") if isinstance(obj.get("message"), dict) else None
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text" and isinstance(block.get("text"), str) and block["text"].strip():
                        pending.append(block["text"])
                    elif block.get("type") == "tool_use":
                        inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                        if isinstance(inp.get("code"), str):
                            tool_uses.append({"code": inp["code"], "texts": pending})
                            pending = []
            elif kind == "result" and isinstance(obj.get("result"), str) and obj["result"].strip():
                final = obj["result"]
            elif kind in ("item.started", "item.completed") and isinstance(obj.get("item"), dict):
                item = obj["item"]
                if item.get("type") == "mcp_tool_call":
                    args = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
                    if isinstance(args.get("code"), str) and item.get("id") not in seen_items:
                        seen_items.add(item.get("id"))
                        tool_uses.append({"code": args["code"], "texts": pending})
                        pending = []
                elif item.get("type") == "agent_message" and kind == "item.completed" \
                        and isinstance(item.get("text"), str) and item["text"].strip():
                    if item.get("phase") == "final_answer":
                        final = item["text"]
                    else:
                        pending.append(item["text"])
            elif kind == "session" and str(obj.get("format", "")).startswith("openai-compat"):
                exact = obj.get("model") if isinstance(obj.get("model"), str) else exact
            elif kind == "response" and obj.get("status") == 200 and "error" not in obj and not oc_replied:
                oc_replied = True
                if isinstance(obj.get("model"), str) and obj["model"]:
                    exact = obj["model"]        # the first reply's model, as the server reported it
            elif kind == "message" and isinstance(obj.get("message"), dict):
                msg = obj["message"]
                text = msg.get("content") if isinstance(msg.get("content"), str) else ""
                if msg.get("role") == "assistant":
                    calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
                    if text.strip():
                        pending.append(text)
                        if not calls:
                            oc_final = text
                    for call in calls:
                        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                            continue
                        try:
                            args = json.loads(call["function"].get("arguments") or "")
                        except (TypeError, ValueError):
                            args = None
                        if isinstance(args, dict) and isinstance(args.get("code"), str):
                            oc_calls[call.get("id")] = {"code": args["code"], "texts": pending}
                            pending = []
                elif msg.get("role") == "tool" and obj.get("step") is not None and msg.get("tool_call_id") in oc_calls:
                    tool_uses.append(oc_calls.pop(msg["tool_call_id"]))
    if oc_final is not None:
        final = oc_final
    if final is None and pending:
        final = "\n\n".join(pending)
    return tool_uses, final, exact


def load_step(run: Run, n: int, s: dict, d: Path | None, caveat_turn) -> Step:
    step = Step(n=n, dirname=d.name if d else None)
    step.status = str(s["status"]) if s.get("status") is not None else None
    note = s.get("note") if s.get("note") is not None else s.get("explanation")
    step.note = str(note) if note is not None else None

    code_file = read_text(d / "code.py") if d else None
    model_code = s.get("code") if isinstance(s.get("code"), str) else None
    if code_file is not None:
        step.code, step.code_source = code_file, "code.py"
        if model_code and model_code.strip():
            pos = code_file.find(model_code.strip("\n"))
            if pos > 0:
                step.harness_lines = code_file[:pos].count("\n")
    elif model_code is not None:
        step.code, step.code_source = model_code, "run.json"

    out_file = read_text(d / "output.txt") if d else None
    if out_file is not None:
        step.output, step.output_source = out_file, "output.txt"
    elif isinstance(s.get("output"), str):
        step.output, step.output_source = s["output"], "run.json"

    step.think = num(s.get("llm_wall_s"))
    step.exec_s = num(s.get("exec_wall_s"))
    step.t_start = num(s.get("t_start"))
    for before, after in (("robot_time_before", "robot_time_after"), ("sim_time_before", "sim_time_after")):
        b, a = num(s.get(before)), num(s.get(after))
        if b is not None and a is not None:
            step.robot = a - b
            break

    files = sorted(p.name for p in d.iterdir() if p.is_file() and not p.name.startswith(".")) if d else []
    step.files = files
    listed = [str(x) for x in s.get("images") or [] if isinstance(x, str)] if isinstance(s.get("images"), list) else []
    images = []
    for name in listed:
        ok = d is not None and name == Path(name).name and not name.startswith(".") \
            and Path(name).suffix.lower() in IMAGE_EXTS and (d / name).is_file()
        if ok:
            images.append(name)
        else:
            step.missing_images.append(name)
    for name in files:
        if Path(name).suffix.lower() in IMAGE_EXTS and name not in images:
            images.append(name)
    step.images = images

    ev_file = read_text(d / "events.jsonl") if d else None
    if ev_file is not None and ev_file.strip():
        step.events, step.events_source = ev_file, "events.jsonl"
        step.events_count = sum(1 for line in ev_file.splitlines() if line.strip())
    elif isinstance(s.get("events"), list) and s["events"]:
        step.events = "\n".join(json.dumps(e, ensure_ascii=False) for e in s["events"])
        step.events_source, step.events_count = "run.json", len(s["events"])

    if isinstance(s.get("truth_after"), dict):
        step.truth = s["truth_after"]
    if caveat_turn is not None and n >= caveat_turn:
        step.tags.append("after the SDK change")
    return step


def load_run(test: dict, path: Path, root: Path, caveats: dict) -> Run:
    rel = path.relative_to(root).as_posix()
    run = Run(test=test, run_id=path.name, path=path, rel=rel)
    rj = path / "run.json"
    if rj.is_file():
        try:
            raw = json.loads(rj.read_text(encoding="utf-8", errors="replace"))
        except ValueError as exc:
            raw = {}
            run.errors.append(f"run.json is not valid JSON: {exc}")
        if not isinstance(raw, dict):
            run.errors.append("run.json is not a JSON object")
            raw = {}
        run.raw = raw
    else:
        run.warnings.append("This folder has no run.json, so only the step files are shown.")

    label = str(run.raw.get("label") or run.raw.get("name") or run.run_id)
    caveat_turn = None
    for key, (text, turn) in caveats.items():
        if test["dir"].startswith("test1") and (label == key or run.run_id.endswith("-" + key)):
            run.caveat, caveat_turn = text, turn

    steps_raw = run.raw.get("steps") if isinstance(run.raw.get("steps"), list) else []
    by_n = {}
    for s in steps_raw:
        if isinstance(s, dict) and num(s.get("n")) is not None:
            by_n[int(num(s["n"]))] = s
    dirs = {}
    for child in path.iterdir():
        m = STEP_RE.match(child.name)
        if m and child.is_dir():
            dirs[int(m.group(1))] = child
    run.step_dirs = len(dirs)
    for n in sorted(set(by_n) | set(dirs)):
        run.steps.append(load_step(run, n, by_n.get(n, {}), dirs.get(n), caveat_turn))

    transcript = path / "agent_transcript.jsonl"
    if transcript.is_file():
        tool_uses, run.final_message, exact = load_transcript(transcript)
        if exact:
            run.model_exact, run.model_exact_source = exact, "agent_transcript.jsonl"
        with_code = [s for s in run.steps if s.code is not None]
        if len(tool_uses) == len(with_code):
            for step, tu in zip(with_code, tool_uses):
                step.said = tu["texts"]
        else:
            free = list(with_code)
            for tu in tool_uses:
                for step in free:
                    if step.code.strip() == tu["code"].strip():
                        step.said = tu["texts"]
                        free.remove(step)
                        break
            run.warnings.append(
                f"agent_transcript.jsonl has {len(tool_uses)} program calls and the run has "
                f"{len(with_code)} programs, so messages were matched by code text."
            )
    if run.model_exact is None:
        for s in steps_raw:
            if isinstance(s, dict) and isinstance(s.get("model"), str):
                run.model_exact, run.model_exact_source = s["model"], "run.json steps"
                break

    model_info(run)
    task_info(run)
    setup_info(run, root)

    referee = run.raw.get("referee")
    if isinstance(referee, dict):
        run.referee = referee
        if referee.get("success") is True:
            run.verdict = "pass"
        elif referee.get("success") is False:
            run.verdict = "fail"
        strict = referee.get("strict")
        if isinstance(strict, dict):     # only runs whose referee wrote a strict verdict (docs/strict-referee.md)
            run.notes.append("strict verdict: " + {True: "pass", False: "fail"}.get(strict.get("success"), "cannot be decided"))

    started = num(run.raw.get("started"))
    if started is not None:
        for key in ("last_tool_return", "finished"):
            end = num(run.raw.get(key))
            if end is not None and end >= started:
                run.wall, run.wall_source = end - started, f"started to {key}"
                break
        if run.wall is None:
            ends = [s.t_start + (s.think or 0) + (s.exec_s or 0) for s in run.steps if s.t_start]
            if ends and max(ends) >= started:
                run.wall = max(ends) - started
                run.wall_source = "started to the end of the last recorded step (the run's end time is not recorded)"
                run.wall_lower_bound = True

    thinks = [s.think for s in run.steps if s.think is not None]
    run.think = sum(thinks) if thinks else num(run.raw.get("llm_wall_s"))
    robots = [s.robot for s in run.steps if s.robot is not None]
    run.robot = sum(robots) if robots else (num(run.referee.get("robot_time_s")) if run.referee else None)
    run.programs = sum(1 for s in run.steps if s.code is not None)

    if run.referee and "falls" in run.referee:
        run.falls, run.resets = run.referee.get("falls"), run.referee.get("resets")
        run.falls_source = "referee"
    else:
        for s in reversed(run.steps):
            stats = (s.truth or {}).get("stats")
            if isinstance(stats, dict) and "falls" in stats:
                run.falls, run.resets = stats.get("falls"), stats.get("resets")
                run.falls_source = f"ground truth after step {s.n} (there is no referee result)"
                break
    prev = {"falls": 0, "resets": 0}
    for s in run.steps:
        stats = (s.truth or {}).get("stats")
        if isinstance(stats, dict):
            f, r = num(stats.get("falls")), num(stats.get("resets"))
            if f is not None and f > prev["falls"]:
                s.fell = int(f - prev["falls"])
            if r is not None and r > prev["resets"]:
                s.reset = int(r - prev["resets"])
            prev = {"falls": f if f is not None else prev["falls"], "resets": r if r is not None else prev["resets"]}

    run.extras = {k: v for k, v in run.raw.items() if k not in META_KEYS}
    run.debrief = read_text(path / "debrief.md")
    for child in sorted(path.iterdir(), key=lambda p: p.name):
        if child.is_file() and not child.name.startswith("."):
            run.run_files.append((child.name, child.stat().st_size))

    if run.errors:
        run.notes.append("problems reading this run, see its page")
    if run.caveat:
        run.notes.append(f"SDK changed during this run ({run.caveat}), so timing is inflated")
    if run.referee is None:
        nums = [f"{k} {v}" for k, v in run.extras.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        run.notes.append("no referee result" + (" (" + ", ".join(nums) + ")" if nums else ""))
    if run.wall_lower_bound:
        run.notes.append("end time not recorded")
    status = run.raw.get("status")
    if status and str(status) not in ("complete", "failed"):
        run.notes.append(f"status: {status}")
    if run.raw.get("note"):
        run.notes.append(str(run.raw["note"]))
    return run


# ---------------------------------------------------------------------------
# HTML pieces

def page(title: str, body: str, depth: int, description: str, commit) -> str:
    up = "../" * depth
    foot_commit = f" at commit {esc(commit)}" if commit else ""
    return (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        f'<meta name="description" content="{esc(description)}">\n'
        f"<title>{esc(title)}</title>\n"
        '<link rel="icon" href="data:,">\n'
        f'<link rel="stylesheet" href="{up}assets/site.css">\n'
        f'<script src="{up}assets/site.js" defer></script>\n'
        "</head>\n<body>\n"
        '<header class="site-head">'
        f'<a class="home" href="{up}index.html">LLM humanoid tests: run logs</a>'
        f'<a href="{REPO_URL}">Repository on GitHub</a>'
        "</header>\n"
        f"<main>\n{body}\n</main>\n"
        '<footer class="site-foot"><p>Built by tools/build_site.py from the run folders in the repository'
        f"{foot_commit}. Everything here is simulation only. Text from the logs is shown as plain text.</p>"
        "</footer>\n</body>\n</html>\n"
    )


def verdict_badge(verdict) -> str:
    if verdict == "pass":
        return '<span class="verdict pass">PASS</span>'
    if verdict == "fail":
        return '<span class="verdict fail">FAIL</span>'
    return '<span class="verdict none">NO VERDICT</span>'


def prose(text: str) -> str:
    paras = [p for p in re.split(r"\n\s*\n", clean(text).strip("\n")) if p.strip()]
    return '<div class="prose">' + "".join(f"<p>{html.escape(p, quote=True)}</p>" for p in paras) + "</div>"


def clip(text: str):
    if len(text) <= BLOCK_LIMIT:
        return text, False
    return text[:BLOCK_LIMIT], True


def code_block(code: str, harness_lines: int) -> str:
    code, cut = clip(code)
    lines = clean(code).split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    width = " w4" if len(lines) >= 1000 else ""
    rows = []
    for i, line in enumerate(lines):
        cls = "l h" if i < harness_lines else "l"
        rows.append(f'<span class="{cls}">{html.escape(line, quote=True)}</span>')
    body = "\n".join(rows)
    note = '<p class="small muted">Cut here, the full file is on GitHub.</p>' if cut else ""
    return f'<pre class="code{width}"><code>{body}</code></pre>{note}'


def text_block(text: str, wrap: bool = False) -> str:
    text, cut = clip(text)
    cls = ' class="wrap"' if wrap else ""
    note = '<p class="small muted">Cut here, the full file is on GitHub.</p>' if cut else ""
    return f"<pre{cls}>{esc(text)}</pre>{note}"


def kv_table(data: dict) -> str:
    rows = "".join(f"<tr><td>{esc(k)}</td><td>{esc(fmt_json(v))}</td></tr>" for k, v in data.items())
    return f'<div class="table-wrap"><table class="kv"><tbody>{rows}</tbody></table></div>'


def strict_html(referee) -> str:
    """The strict verdict (referee.strict, docs/strict-referee.md), for runs whose referee wrote one. Older runs have
    none, and nothing is shown for them."""
    s = (referee or {}).get("strict")
    if not isinstance(s, dict):
        return ""
    word = {True: "PASS", False: "FAIL", None: "CANNOT BE DECIDED"}
    cls = {True: "pass", False: "fail", None: "none"}
    ok = s.get("success")
    head = (f'<h3>Strict verdict</h3><p><span class="verdict {cls.get(ok, "none")}">{esc(word.get(ok, ok))}</span> '
            f'A second, stricter verdict next to the one above, which it does not change. Rules: '
            f'<a href="{esc(gh("docs/strict-referee.md"))}">docs/strict-referee.md</a>.</p>')
    rows = []
    for name, r in (s.get("rules") or {}).items():
        r = r if isinstance(r, dict) else {}
        note = f' <span class="small muted">(missing: {esc(r["missing"])})</span>' if r.get("missing") else ""
        rows.append(f"<tr><td>{esc(name)}</td><td>{esc(word.get(r.get('ok'), r.get('ok')))}{note}</td>"
                    f"<td>{esc(fmt_json(r.get('value')))}</td><td>{esc(fmt_json(r.get('threshold')))}</td></tr>")
    table = ('<div class="table-wrap"><table class="kv"><thead><tr><th>Rule</th><th>Result</th><th>Measured</th>'
             f'<th>Threshold</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
    extra = {k: v for k, v in s.items() if k not in ("success", "rules")}
    return head + table + "<p>Measured but not part of any rule, and the setup the referee was given:</p>" + kv_table(extra)


def nice_step(vmax: float) -> float:
    for stepsize in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1200, 1800, 3600, 7200):
        if vmax / stepsize <= 5:
            return stepsize
    return vmax / 5


def tick_label(v: float) -> str:
    if v == 0:
        return "0"
    if v < 60:
        return f"{v:g} s"
    return f"{v / 60:g} min"


def timeline_svg(steps: list) -> str:
    rows = [s for s in steps if s.think is not None or s.robot is not None]
    if not rows:
        return '<p class="muted">No per-step timing is recorded for this run.</p>'
    vmax = max(max(s.think or 0, s.robot or 0) for s in rows) or 1.0
    x0, span = 8.0, 91.0
    top, row_h, bar = 24, 14, 5
    height = top + row_h * len(rows) + 4
    tick = nice_step(vmax)
    parts = []
    v = 0.0
    while v <= vmax + 1e-9:
        x = x0 + span * v / vmax
        anchor = "end" if x > 94 else ("start" if v == 0 else "middle")
        parts.append(f'<line class="grid" x1="{x:.2f}%" x2="{x:.2f}%" y1="16" y2="{height - 2}"></line>')
        parts.append(f'<text class="tick" x="{x:.2f}%" y="11" text-anchor="{anchor}">{esc(tick_label(v))}</text>')
        v += tick
    for i, s in enumerate(rows):
        y = top + i * row_h
        tw = span * max(s.think or 0, 0) / vmax
        rw = span * max(s.robot or 0, 0) / vmax
        if (s.think or 0) > 0:
            tw = max(tw, 0.3)
        if (s.robot or 0) > 0:
            rw = max(rw, 0.3)
        tip = f"Step {s.n}: thought {fmt_dur(s.think)}, robot moved {fmt_dur(s.robot, robot=True)}"
        parts.append(
            f'<a href="#step-{s.n}"><title>{esc(tip)}</title>'
            f'<rect class="hit" x="0" y="{y - 2}" width="100%" height="{row_h}"></rect>'
            f'<text class="lab" x="{x0 - 1.5:.1f}%" y="{y + 9}" text-anchor="end">{s.n}</text>'
            f'<rect class="think" x="{x0}%" y="{y}" width="{tw:.3f}%" height="{bar}"></rect>'
            f'<rect class="robot" x="{x0}%" y="{y + bar + 1}" width="{rw:.3f}%" height="{bar}"></rect>'
            "</a>"
        )
    label = "Per step: how long the model thought and how long the robot moved, on one time scale."
    return (
        f'<svg class="timeline" width="100%" height="{height}" role="group" aria-label="{esc(label)}">'
        f'{"".join(parts)}</svg>'
    )


# ---------------------------------------------------------------------------
# Run page

def render_step(run: Run, step: Step) -> str:
    out = [f'<section class="step" id="step-{step.n}">']
    tags = []
    if step.status and step.status != "done":
        tags.append(f'<span class="tag warn">status: {esc(step.status)}</span>')
    if step.fell:
        tags.append(f'<span class="tag warn">{step.fell} fall{"s" if step.fell > 1 else ""}</span>')
    if step.reset:
        tags.append(f'<span class="tag">{step.reset} reset{"s" if step.reset > 1 else ""}</span>')
    for t in step.tags:
        tags.append(f'<span class="tag">{esc(t)}</span>')
    out.append(f'<h3><a href="#step-{step.n}">Step {step.n}</a>{"".join(tags)}</h3>')
    meta = [f"thought {fmt_dur(step.think)}"]
    if step.exec_s is not None:
        meta.append(f"program ran {fmt_dur(step.exec_s)}")
    meta.append(f"robot moved {fmt_dur(step.robot, robot=True)}")
    out.append(f'<p class="step-meta">{esc(", ".join(meta))}</p>')
    if step.dirname and step.files:
        links = " ".join(f'<a href="{esc(gh(f"{run.rel}/{step.dirname}/{name}"))}">{esc(name)}</a>' for name in step.files)
        out.append(f'<p class="raw">Raw files: {links}</p>')
    elif not step.dirname:
        out.append('<p class="raw muted">No step folder for this step; shown from run.json.</p>')

    for text in step.said:
        out.append('<span class="label">Message from the model before this program</span>' + prose(text))
    if step.note:
        out.append('<span class="label">The model\'s note for this program</span>' + prose(step.note))

    if step.code is not None:
        n_lines = len(step.code.rstrip("\n").split("\n")) if step.code else 0
        src = "code.py" if step.code_source == "code.py" else "from run.json"
        out.append(f'<span class="label">Program ({esc(src)}, {n_lines} lines)</span>')
        if step.harness_lines:
            out.append(
                f'<p class="small muted">Lines 1 to {step.harness_lines} are the harness header that '
                "imports the robot SDK. The model wrote the rest (run.json has its code without the header).</p>"
            )
        out.append(code_block(step.code, step.harness_lines))
    else:
        out.append('<p class="muted">No program was recorded for this step.</p>')

    if step.output is None:
        if step.code is not None:
            out.append('<p class="muted">No output was recorded for this program.</p>')
    else:
        lines = step.output.count("\n") + (0 if step.output.endswith("\n") or not step.output else 1)
        if not step.output.strip():
            out.append('<span class="label">Output</span><p class="muted">The program printed nothing.</p>')
        elif lines > OUTPUT_COLLAPSE_LINES or len(step.output) > OUTPUT_COLLAPSE_CHARS:
            out.append(
                f'<details><summary>Output, {lines} lines <span class="muted">({fmt_size(len(step.output.encode("utf-8")))}'
                f", {esc(step.output_source)})</span></summary>{text_block(step.output)}</details>"
            )
        else:
            out.append('<span class="label">Output</span>' + text_block(step.output))

    if step.images:
        figs = []
        for name in step.images:
            src = url_path(f"{step.dirname}/{name}")
            dims = png_size(run.path / step.dirname / name)
            size_attr = f' width="{dims[0]}" height="{dims[1]}"' if dims else ""
            alt = f"Camera frame {name} saved by the program in step {step.n}"
            figs.append(
                f'<figure><a href="{esc(src)}"><img src="{esc(src)}" alt="{esc(alt)}" loading="lazy"{size_attr}></a>'
                f"<figcaption>{esc(name)}</figcaption></figure>"
            )
        out.append('<span class="label">Camera frames</span><div class="frames">' + "".join(figs) + "</div>")
    if step.missing_images:
        out.append(
            '<p class="small muted">run.json lists frames that are not in the step folder: '
            + esc(", ".join(step.missing_images)) + "</p>"
        )
    if step.events:
        out.append(
            f"<details><summary>Events logged by the program: {step.events_count} "
            f'<span class="muted">({esc(step.events_source)})</span></summary>{text_block(step.events, wrap=True)}</details>'
        )
    if step.truth:
        out.append(
            "<details><summary>Simulator ground truth after this step "
            '<span class="muted">(recorded by the harness)</span></summary>'
            f"{text_block(json.dumps(step.truth, indent=1, ensure_ascii=False), wrap=True)}</details>"
        )
    out.append("</section>")
    return "\n".join(out)


def render_run_page(run: Run, commit) -> str:
    b = []
    b.append(
        f'<p class="small"><a href="../../index.html">All runs</a> / {esc(run.test["title"])} / {esc(run.setup_label)}</p>'
    )
    b.append(f'<h1 class="runid">{esc(run.run_id)}</h1>')
    claimed = (run.referee or {}).get("ai_claimed_complete")
    claim = ""
    if claimed is True:
        claim = " The model claimed it had finished the task."
    elif claimed is False:
        claim = " The model did not claim to have finished the task."
    verdict_text = "Referee verdict." if run.verdict else "There is no referee result in run.json for this run."
    b.append(f"<p>{verdict_badge(run.verdict)} {esc(verdict_text + claim)}</p>")
    for err in run.errors:
        b.append(f'<p class="caveat"><strong>Problem reading this run:</strong> {esc(err)}</p>')
    for warn in run.warnings:
        b.append(f'<p class="caveat">{esc(warn)}</p>')
    if run.caveat:
        b.append(
            '<div class="caveat"><p>The robot SDK was changed while this run was in progress '
            f"({esc(run.caveat)}). Its motion and timing numbers are inflated and not comparable. See the "
            f'<a href="{esc(gh(run.test["dir"] + "/README.md"))}">test 1 README</a>.</p></div>'
        )

    facts = []

    def fact(name, value_html):
        facts.append(f"<dt>{esc(name)}</dt><dd>{value_html}</dd>")

    model_html = esc(run.model_pretty)
    detail = [f'model field in run.json: <code>{esc(run.model_raw or "missing")}</code>']
    if run.model_exact:
        detail.append(f"model id <code>{esc(run.model_exact)}</code> from {esc(run.model_exact_source)}")
    fact("Model", model_html + f' <span class="small muted">({"; ".join(detail)})</span>')
    fact("Effort", esc(run.effort or "not recorded"))
    if run.via:
        fact("Called through", esc(run.via))
    fact("Task", esc(run.task or "not recorded"))
    prompt_parts = []
    if run.prompt_rel:
        prompt_parts.append(f'<a href="{esc(gh(run.prompt_rel))}"><code>{esc(run.prompt_rel)}</code></a>')
    if run.run_prompt:
        prompt_parts.append(
            f'<a href="{esc(gh(f"{run.rel}/{run.run_prompt}"))}"><code>{esc(run.run_prompt)}</code></a> in this run folder'
        )
    prompt_html = " and ".join(prompt_parts) or "not recorded"
    if run.prompt_note:
        prompt_html += f' <span class="small muted">({esc(run.prompt_note)})</span>'
    fact("Prompt", prompt_html)
    fact("Setup", esc(run.setup_label))
    if run.raw.get("status") is not None:
        fact("Run status", esc(run.raw.get("status")) + ' <span class="small muted">(as the harness wrote it)</span>')
    if run.raw.get("note"):
        fact("Operator note", esc(run.raw["note"]))
    started = num(run.raw.get("started"))
    if started:
        fact("Started", esc(datetime.fromtimestamp(started, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")))
    wall_html = esc(("at least " if run.wall_lower_bound else "") + fmt_dur(run.wall))
    if run.wall is not None:
        wall_html += f' <span class="small muted">({esc(run.wall_source)})</span>'
    fact("Wall time", wall_html)
    fact("Thinking", esc(fmt_dur(run.think)) + ' <span class="small muted">(sum of llm_wall_s over the steps)</span>')
    fact("Robot time", esc(fmt_dur(run.robot, robot=True)) + ' <span class="small muted">(simulated time that passed while the programs ran)</span>')
    max_calls = run.raw.get("max_calls")
    programs = f"{run.programs}"
    if isinstance(max_calls, int) and max_calls < 10000:
        programs += f" (limit {max_calls})"
    fact("Programs run", esc(programs))
    if run.falls is not None or run.resets is not None:
        fact("Falls", esc(run.falls) + f' <span class="small muted">({esc(run.falls_source)})</span>')
        fact("Resets", esc(run.resets))
    b.append('<dl class="facts">' + "".join(facts) + "</dl>")

    b.append("<h2>Referee and ground truth</h2>")
    if run.referee:
        b.append("<p>The <code>referee</code> object in run.json, written by the referee script after the run:</p>")
        b.append(kv_table({k: v for k, v in run.referee.items() if k != "strict"}))
        b.append(strict_html(run.referee))
    else:
        b.append("<p>run.json has no <code>referee</code> object for this run.</p>")
    if run.extras:
        b.append("<p>Other values recorded in run.json:</p>")
        b.append(kv_table(run.extras))
    last_truth = next((s for s in reversed(run.steps) if s.truth), None)
    if last_truth:
        b.append(
            f"<details><summary>Simulator ground truth after the last recorded step (step {last_truth.n})</summary>"
            f"{text_block(json.dumps(last_truth.truth, indent=1, ensure_ascii=False), wrap=True)}</details>"
        )

    if run.final_message:
        b.append("<h2>The model's last message</h2>")
        b.append(
            '<p class="small muted">From agent_transcript.jsonl. This is the model\'s own account. '
            "The referee decides pass or fail.</p>"
        )
        b.append(prose(run.final_message))
    if run.debrief:
        b.append("<h2>Debrief</h2>")
        b.append(
            f'<details><summary>debrief.md, questions and answers after the run <span class="muted">'
            f"({fmt_size(len(run.debrief.encode('utf-8')))})</span></summary>{text_block(run.debrief, wrap=True)}</details>"
        )

    b.append("<h2>Timeline</h2>")
    totals = []
    if run.think is not None:
        totals.append(f"The model thought for {fmt_dur(run.think)} in total.")
    if run.robot is not None:
        totals.append(f"The robot moved for {fmt_dur(run.robot, robot=True)} of simulated time.")
    b.append(
        f"<p>{esc(' '.join(totals))} Physics is frozen while the model thinks. "
        "Each row is one step on the same time scale. Select a row to jump to that step.</p>"
    )
    b.append(
        '<div class="legend"><span><span class="swatch think"></span>Thinking (upper bar)</span>'
        '<span><span class="swatch robot"></span>Robot moving, simulated time (lower bar)</span></div>'
    )
    b.append(timeline_svg(run.steps))

    b.append(f"<h2>Steps ({len(run.steps)})</h2>")
    if not run.steps:
        b.append('<p class="muted">No steps are recorded for this run.</p>')
    for step in run.steps:
        b.append(render_step(run, step))

    b.append("<h2>Files in this run folder</h2>")
    items = []
    for name, size in run.run_files:
        items.append(f'<li><a href="{esc(gh(f"{run.rel}/{name}"))}">{esc(name)}</a> <span class="muted">({fmt_size(size)})</span></li>')
    items.append(
        f'<li><a href="{esc(gh(run.rel, is_dir=True))}">The whole folder on GitHub</a> '
        f'<span class="muted">({run.step_dirs} step folders)</span></li>'
    )
    b.append('<ul class="files">' + "".join(items) + "</ul>")
    known = {"run.json", "agent_transcript.jsonl", "debrief.md"}
    for name, size in run.run_files:
        if name in known or Path(name).suffix.lower() not in TEXT_EXTS or size > INLINE_TEXT_LIMIT:
            continue
        content = read_text(run.path / name) or ""
        b.append(f"<details><summary>{esc(name)}</summary>{text_block(content, wrap=True)}</details>")
    b.append('<p><a href="../../index.html">Back to all runs</a></p>')
    desc = f"Run log of {run.run_id}: {run.task_short}, {run.model_pretty}, {run.setup_label}."
    return page(run.run_id, "\n".join(b), 2, desc, commit)


def render_error_page(test: dict, run_id: str, message: str, commit) -> str:
    body = (
        '<p class="small"><a href="../../index.html">All runs</a></p>'
        f'<h1 class="runid">{esc(run_id)}</h1>'
        f'<p class="caveat"><strong>This run folder could not be rendered.</strong></p>'
        f"{text_block(message, wrap=True)}"
        f'<p><a href="{esc(gh(test["dir"] + "/runs/" + run_id, is_dir=True))}">Open the folder on GitHub</a></p>'
    )
    return page(run_id, body, 2, f"Run folder {run_id} could not be rendered.", commit)


def copy_images(run: Run, run_out: Path) -> int:
    copied = 0
    for step in run.steps:
        for name in step.images:
            dest_dir = run_out / step.dirname
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(run.path / step.dirname / name, dest_dir / name)
            copied += 1
    return copied


# ---------------------------------------------------------------------------
# Index page

def run_row(run: Run, with_falls: bool) -> str:
    def cell(value, sort=None, cls=""):
        attr = f' data-v="{esc(sort)}"' if sort is not None else ' data-v=""'
        c = f' class="{cls}"' if cls else ""
        return f"<td{c}{attr}>{value}</td>"

    def mins(v):
        return "" if v is None else f"{v / 60:.1f}"

    verdict_key = run.verdict or "none"
    wall = mins(run.wall)
    if wall and run.wall_lower_bound:
        wall = "≥ " + wall
    cells = [
        f'<td class="run"><a href="{esc(url_path(run.page))}">{esc(run.run_id)}</a></td>',
        f'<td title="{esc(run.model_raw)}">{esc(run.model_pretty)}</td>',
        f"<td>{esc(run.effort or '-')}</td>",
        f'<td title="{esc(run.task)}">{esc(run.task_short)}</td>',
        f"<td>{esc(run.setup_label)}</td>",
        cell(verdict_badge(run.verdict), {"pass": 0, "fail": 1}.get(run.verdict, 2)),
        cell(esc(wall) if wall else "-", None if run.wall is None else f"{run.wall:.1f}", "num"),
        cell(esc(mins(run.think)) or "-", None if run.think is None else f"{run.think:.1f}", "num"),
        cell(f"{run.robot:.1f}" if run.robot is not None else "-", None if run.robot is None else f"{run.robot:.2f}", "num"),
        cell(str(run.programs), run.programs, "num"),
    ]
    if with_falls:
        cells.append(cell(esc(run.falls) if run.falls is not None else "-", run.falls, "num"))
        cells.append(cell(esc(run.resets) if run.resets is not None else "-", run.resets, "num"))
    notes = "; ".join(run.notes)
    cells.append(f'<td class="notes" title="{esc(notes)}">{esc(shorten(notes, 140))}</td>')
    return f'<tr class="run-row" data-verdict="{verdict_key}">{"".join(cells)}</tr>'


def runs_table(runs: list, caption: str) -> str:
    with_falls = any(r.falls is not None or r.resets is not None for r in runs)
    heads = [
        ("Run", ""), ("Model", ""), ("Effort", ""), ("Task", ""), ("Setup", ""), ("Verdict", ""),
        ("Wall (min)", "num"), ("Thinking (min)", "num"), ("Robot time (s)", "num"), ("Programs", "num"),
    ]
    if with_falls:
        heads += [("Falls", "num"), ("Resets", "num")]
    heads.append(("Notes", ""))
    th = "".join(
        f'<th scope="col"{" class=" + chr(34) + cls + chr(34) if cls else ""}>'
        f'<button type="button">{esc(head)}</button></th>'
        for head, cls in heads
    )
    rows = "".join(run_row(r, with_falls) for r in runs)
    empty = f'<tr class="empty" hidden><td colspan="{len(heads)}">No runs in this table match the filter.</td></tr>'
    return (
        f'<div class="table-wrap"><table class="runs"><caption class="muted small">{esc(caption)}</caption>'
        f"<thead><tr>{th}</tr></thead><tbody>{rows}{empty}</tbody></table></div>"
    )


def render_index(runs: list, root: Path, commit) -> str:
    b = ["<h1>LLM humanoid tests: run logs</h1>"]
    for para in INTRO:
        b.append(f'<p class="lede">{esc(para)}</p>')
    b.append(
        '<div class="caveat"><p>Everything here is simulation only. The pass/fail referee is simple on purpose. '
        "Read the logs before trusting a pass. Each run below links to a page with every program the model "
        "wrote, what it printed, and the referee's numbers.</p></div>"
    )
    b.append(
        '<div class="controls" id="filters" hidden>'
        '<label for="filter-text">Filter runs<input id="filter-text" type="search" '
        'placeholder="model, task, run id, note" autocomplete="off"></label>'
        '<label for="filter-verdict">Verdict<select id="filter-verdict">'
        '<option value="">Any</option><option value="pass">Pass</option>'
        '<option value="fail">Fail</option><option value="none">No verdict</option></select></label>'
        '<output id="filter-count" aria-live="polite"></output></div>'
    )
    b.append(
        "<details><summary>How the numbers in these tables are read</summary><ul>"
        "<li>Verdict: <code>referee.success</code> in run.json. Runs without a referee object show NO VERDICT.</li>"
        "<li>Wall time: from <code>started</code> to <code>last_tool_return</code> (when the last program returned), "
        "or to <code>finished</code> when that is missing. Thinking is included.</li>"
        "<li>Thinking: the sum of <code>llm_wall_s</code> over the steps, the time the model took before each program.</li>"
        "<li>Robot time: the simulated seconds that passed while the programs ran, summed over the steps "
        "(<code>sim_time_after - sim_time_before</code> in test 1, <code>robot_time_after - robot_time_before</code> "
        "in test 2).</li>"
        "<li>Programs: steps that have a program.</li>"
        "<li>Falls and resets: the referee's counts, or the last step's ground truth when a run has no referee result.</li>"
        "</ul><p>Click a column heading to sort. The default order is the order the runs started in.</p></details>"
    )
    comparison = readme_comparison_caveat(root)
    for test in TESTS:
        test_runs = [r for r in runs if r.test is test]
        if not test_runs:
            continue
        b.append(f'<h2 id="{esc(test["dir"])}">{esc(test["title"])}</h2>')
        b.append(
            f'<p class="small"><a href="{esc(gh(test["dir"], is_dir=True))}">{esc(test["dir"])}/ on GitHub</a>, '
            f"{len(test_runs)} run folders.</p>"
        )
        for para in test["blurb"]:
            b.append(f"<p>{esc(para)}</p>")
        if test["dir"].startswith("test1"):
            b.append(
                '<div class="caveat"><p>Three version 1 runs had the SDK changed under them, so their timing '
                "numbers are inflated. They are marked in the notes. See the benchmark caveat in the "
                f'<a href="{esc(gh(test["dir"] + "/README.md"))}">test 1 README</a>.</p></div>'
            )
        else:
            b.append(
                f'<div class="caveat"><p>From the README: {esc(comparison)} Most cells are a single run.</p></div>'
            )
        groups = {}
        for r in test_runs:
            groups.setdefault(r.setup_key, []).append(r)
        for key in sorted(groups, key=lambda k: groups[k][0].setup_order):
            group = sorted(groups[key], key=lambda r: r.run_id)
            label = group[0].setup_label
            b.append(f"<h3>{esc(label)}</h3>")
            prompt = group[0].prompt_rel
            if prompt:
                b.append(f'<p class="small">Prompt: <a href="{esc(gh(prompt))}"><code>{esc(prompt)}</code></a></p>')
            b.append(runs_table(group, f"{test['title']}, {label}. One row per run."))
    desc = "Browse every run of two LLM humanoid control tests: the programs, their output and the referee's verdict."
    return page("LLM humanoid run logs", "\n".join(b), 0, desc, commit)


# ---------------------------------------------------------------------------
# Build

def prepare_out(out: Path) -> None:
    if out.exists():
        if not out.is_dir():
            raise SystemExit(f"{out} exists and is not a directory")
        entries = [p for p in out.iterdir()]
        if entries and not (out / MARKER).exists():
            raise SystemExit(f"refusing to write into {out}: it is not empty and was not made by this script")
        if entries:
            shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("Built by tools/build_site.py. This folder is replaced on every build.\n", encoding="utf-8")


def build(root: Path, out: Path) -> dict:
    t0 = time.perf_counter()
    prepare_out(out)
    commit = git_commit(root)
    caveats = sdk_caveats(root)
    (out / "assets").mkdir()
    for name in ("site.css", "site.js"):
        shutil.copyfile(ASSET_DIR / name, out / "assets" / name)

    runs, failed, per_test, images = [], [], {}, 0
    for test, path in discover(root):
        per_test.setdefault(test["dir"], {"found": 0, "rendered": 0})
        per_test[test["dir"]]["found"] += 1
        run_out = out / test["dir"] / path.name
        run_out.mkdir(parents=True, exist_ok=True)
        try:
            run = load_run(test, path, root, caveats)
            (run_out / "index.html").write_text(render_run_page(run, commit), encoding="utf-8")
            images += copy_images(run, run_out)
            runs.append(run)
            if run.errors:
                failed.append((f"{test['dir']}/runs/{path.name}", "; ".join(run.errors)))
            else:
                per_test[test["dir"]]["rendered"] += 1
        except Exception:  # keep building the other runs, report this one
            message = traceback.format_exc()
            failed.append((f"{test['dir']}/runs/{path.name}", message.strip().splitlines()[-1]))
            (run_out / "index.html").write_text(render_error_page(test, path.name, message, commit), encoding="utf-8")
            stub = Run(test=test, run_id=path.name, path=path, rel=path.relative_to(root).as_posix())
            stub.notes.append("could not be rendered")
            stub.setup_label, stub.setup_key, stub.task_short = "unknown", "unknown", "unknown"
            runs.append(stub)
    (out / "index.html").write_text(render_index(runs, root, commit), encoding="utf-8")

    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {
        "per_test": per_test,
        "failed": failed,
        "images": images,
        "bytes": total,
        "seconds": time.perf_counter() - t0,
        "runs": len(runs),
    }


# ---------------------------------------------------------------------------
# Check

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
BLOCK_IN_P = {"div", "pre", "table", "ul", "ol", "dl", "section", "figure", "details", "p",
              "h1", "h2", "h3", "h4", "h5", "h6", "header", "footer", "main"}


class PageChecker(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.errors, self.ids, self.links, self.scripts = [], [], set(), [], []

    def _start(self, tag, attrs, closed):
        attrs_d = dict(attrs)
        if tag in BLOCK_IN_P and "p" in self.stack:
            self.errors.append(f"<{tag}> inside <p>")
        for name, _ in attrs:
            if name.startswith("on"):
                self.errors.append(f"event handler attribute {name} on <{tag}>")
        if "id" in attrs_d:
            if attrs_d["id"] in self.ids:
                self.errors.append(f"duplicate id {attrs_d['id']!r}")
            self.ids.add(attrs_d["id"])
        if tag == "script":
            self.scripts.append(attrs_d.get("src"))
        for name in ("href", "src"):
            if attrs_d.get(name) is not None:
                self.links.append((tag, name, attrs_d[name], attrs_d.get("rel")))
        if tag not in VOID and not closed:
            self.stack.append(tag)

    def handle_starttag(self, tag, attrs):
        self._start(tag, attrs, False)

    def handle_startendtag(self, tag, attrs):
        self._start(tag, attrs, True)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
            return
        self.errors.append(f"unexpected </{tag}>, open elements end with {self.stack[-3:]}")
        if tag in self.stack:
            while self.stack and self.stack.pop() != tag:
                pass

    def finish(self):
        self.close()
        if self.stack:
            self.errors.append(f"elements left open: {self.stack}")


def check_site(out: Path) -> list:
    problems, pages = [], {}
    for path in sorted(out.rglob("*.html")):
        checker = PageChecker()
        checker.feed(path.read_text(encoding="utf-8"))
        checker.finish()
        pages[path.resolve()] = checker
        rel = path.relative_to(out).as_posix()
        problems += [f"{rel}: {e}" for e in checker.errors]
        for src in checker.scripts:
            if src is None or not src.endswith("assets/site.js"):
                problems.append(f"{rel}: unexpected script {src!r}")
    root = out.resolve()
    for path, checker in pages.items():
        rel = path.relative_to(root).as_posix()
        for tag, attr, url, rel_attr in checker.links:
            if re.match(r"^(https?:)?//", url):
                if not (tag == "a" and attr == "href"):
                    problems.append(f"{rel}: <{tag} {attr}> loads an external resource {url}")
                continue
            if url == "data:," and tag == "link" and rel_attr == "icon":
                continue
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", url):
                problems.append(f"{rel}: unexpected URL scheme in {url!r}")
                continue
            target_part, _, frag = url.partition("#")
            target_part = target_part.split("?")[0]
            target = path if not target_part else (path.parent / unquote(target_part)).resolve()
            if root != target and root not in target.parents:
                problems.append(f"{rel}: link leaves the site: {url}")
                continue
            if target.is_dir():
                target = target / "index.html"
            if not target.is_file():
                problems.append(f"{rel}: broken link {url}")
                continue
            if frag and target.suffix == ".html":
                ids = pages.get(target)
                if ids is None or unquote(frag) not in ids.ids:
                    problems.append(f"{rel}: missing anchor {url}")
    return problems


def summary(stats: dict, out: Path) -> str:
    lines = []
    for test, c in stats["per_test"].items():
        lines.append(f"{test}: {c['rendered']} of {c['found']} run folders rendered")
    lines.append(f"camera frames copied: {stats['images']}")
    lines.append(f"output: {out} ({fmt_size(stats['bytes'])})")
    lines.append(f"build time: {stats['seconds']:.2f} s")
    for where, why in stats["failed"]:
        lines.append(f"FAILED {where}: {why}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the static log browser for the run folders.")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: _site/ at the repo root)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="repository root to read (default: this repo)")
    parser.add_argument("--check", action="store_true",
                        help="build into a temporary directory and check pages and links; exit 1 on any problem")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.check:
        with tempfile.TemporaryDirectory(prefix="log-browser-check-") as tmp:
            out = Path(tmp) / "site"
            stats = build(root, out)
            print(summary(stats, out))
            problems = check_site(out)
            pages = sum(1 for _ in out.rglob("*.html"))
        for p in problems[:200]:
            print("PROBLEM", p)
        if len(problems) > 200:
            print(f"... and {len(problems) - 200} more problems")
        ok = not problems and not stats["failed"]
        print(f"check: {pages} pages, {len(problems)} problems, {len(stats['failed'])} failed runs: {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1

    out = (args.out if args.out is not None else root / "_site").resolve()
    stats = build(root, out)
    print(summary(stats, out))
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
