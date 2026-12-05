"""Run one task: the LLM writes code, the code drives the robot, repeat.

Each step: build the prompt (system prompt + task + history + latest observation), ask the
LLM through Claude Code on the subscription (no tools, no API key), take the one python
block it returns, run it against robot_sdk, record everything for the dashboard.

    .venv/bin/python controller/run_episode.py --task "..." [--model sonnet] [--max-steps 12] [--reset]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
API = os.environ.get("ROBOT_API", "http://127.0.0.1:18765")
PY = ROOT / ".venv" / "bin" / "python"
# Every code step starts with the SDK imported, exactly as the system prompt describes.
PREAMBLE = ("from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log\n"
            "import numpy as np\n\n")


def http(path: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def compact_obs(obs: dict) -> dict:
    """The observation as the LLM sees it: everything except unchanged leg joints."""
    joints = {k: v for k, v in obs["joint_pos"].items() if not re.match(r"(left|right)_(hip|knee|ankle)", k)}
    return {"sim_time": obs["sim_time"], "perceived_objects": obs["perceived_objects"],
            "bodies": obs["bodies"], "hand_quat_xyzw": obs.get("hand_quat_xyzw"), "joint_pos": joints}


def build_prompt(task: str, steps: list[dict], obs: dict, max_steps: int) -> str:
    parts = [f"# Task\n\n{task}\n", f"This is turn {len(steps) + 1} of at most {max_steps}.\n"]
    if steps:
        parts.append("# Your earlier turns\n")
        for s in steps[-6:]:  # the last six turns verbatim; older ones are summarised by their output
            parts.append(f"## Turn {s['n']}\n\n```python\n{s['code']}\n```\n\nOutput:\n```\n{s['output'][-3000:]}\n```\n")
        if len(steps) > 6:
            parts.insert(2, f"(Turns 1-{len(steps) - 6} are omitted; their effects are in the observation.)\n")
    parts.append(f"# Latest observation\n\n```json\n{json.dumps(compact_obs(obs))}\n```\n")
    return "\n".join(parts)


EMPTY = Path(os.environ.get("TMPDIR", "/tmp")) / "h2-llm-empty"  # tool-less agents run in an empty folder


def vertex_generate(system: str, contents: list, model: str, effort: str | None, tools: list | None = None,
                    timeout: float = 1800) -> tuple:
    """One generateContent call. Returns (text, meta) or, with tools, (response json, meta)."""
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
            "generationConfig": {"thinkingConfig": {"thinkingLevel": effort or "high"}}}
    if tools:
        body["tools"] = tools
    url = (f"https://aiplatform.googleapis.com/v1/projects/{os.environ['GCP_PROJECT']}/locations/global/publishers/google/"
           f"models/{model}:generateContent")
    for attempt in range(4):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
            break
        except Exception as exc:  # network hiccup or 429/5xx: wait and retry
            err = str(exc)
            time.sleep(10 * (attempt + 1))
    else:
        return ("", {"error": err}) if not tools else ({}, {"error": err})
    u = data.get("usageMetadata", {})
    meta = {"input_tokens": u.get("promptTokenCount"), "output_tokens": u.get("candidatesTokenCount"),
            "thinking_tokens": u.get("thoughtsTokenCount")}
    if tools:
        return data, meta
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought")), meta


def ask_llm(system: str, prompt: str, llm: str) -> tuple[str, dict]:
    """llm = "claude:<model>:<effort>" | "codex:<model>:<effort>" | "agy:<model>[:<effort>]"."""
    backend, model, *rest = llm.split(":")
    effort = rest[0] if rest else None
    EMPTY.mkdir(exist_ok=True)
    t0 = time.time()
    meta: dict = {"llm": llm}
    if backend == "claude":
        cmd = ["claude", "-p", "--model", model, "--tools", "", "--system-prompt", system, "--output-format", "json",
               "--no-session-persistence", "--strict-mcp-config", "--setting-sources", ""]
        if effort:
            cmd += ["--effort", effort]
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=3600, cwd=str(EMPTY))
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return "", {**meta, "error": (proc.stderr or proc.stdout)[-2000:], "llm_wall_s": round(time.time() - t0, 1)}
        u = data.get("usage", {})
        meta.update(model=",".join(data.get("modelUsage", {}) or [model]), output_tokens=u.get("output_tokens"),
                    input_tokens=(u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
                    + (u.get("cache_creation_input_tokens") or 0), is_error=data.get("is_error"))
        text = data.get("result", "")
    elif backend == "codex":
        out = EMPTY / f"codex-{os.getpid()}-{time.time_ns()}.txt"
        cmd = ["codex", "exec", "-m", model, "-s", "read-only", "--skip-git-repo-check", "--ephemeral",
               "--ignore-rules", "-C", str(EMPTY), "-o", str(out), "-"]
        if effort:
            cmd[2:2] = ["-c", f'model_reasoning_effort="{effort}"']
        proc = subprocess.run(cmd, input=f"{system}\n\n---\n\n{prompt}", capture_output=True, text=True,
                              timeout=3600, cwd=str(EMPTY))
        text = out.read_text() if out.exists() else ""
        out.unlink(missing_ok=True)
        m = re.search(r"tokens used\s*\n?\s*([\d,]+)", proc.stderr + proc.stdout)
        meta.update(model=model, total_tokens=int(m.group(1).replace(",", "")) if m else None)
        if not text:
            meta["error"] = (proc.stderr or proc.stdout)[-2000:]
    elif backend == "agy":
        cmd = ["agy", "-p", f"{system}\n\n---\n\n{prompt}", "--model", model, "--mode", "plan", "--sandbox",
               "--output-format", "json", "--disable-slash-commands", "--print-timeout", "1500s"]
        if effort:
            cmd += ["--effort", effort]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1600, cwd=str(EMPTY))
        except subprocess.TimeoutExpired:
            return "", {**meta, "error": "agy did not return within 1600 s", "llm_wall_s": round(time.time() - t0, 1)}
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return "", {**meta, "error": (proc.stderr or proc.stdout)[-2000:], "llm_wall_s": round(time.time() - t0, 1)}
        u = data.get("usage", {})
        meta.update(model=model, output_tokens=u.get("output_tokens"), input_tokens=u.get("input_tokens"),
                    thinking_tokens=u.get("thinking_tokens"), is_error=data.get("status") != "SUCCESS")
        text = data.get("response", "")
    elif backend == "vertex":
        # Gemini on Vertex AI (set GCP_PROJECT to your Google Cloud project): a plain model call, no agent harness.
        text, m = vertex_generate(system, [{"role": "user", "parts": [{"text": prompt}]}], model, effort)
        meta.update(model=model, **m)
    else:
        raise ValueError(f"unknown backend {backend}")
    meta["llm_wall_s"] = round(time.time() - t0, 1)
    return text, meta


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)\n(.*?)```", text, flags=re.S)
    blocks = blocks or re.findall(r'<parameter name="code">\n?(.*?)</parameter>', text, flags=re.S)
    return blocks[-1].strip() if blocks else None


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--llm", default="claude:sonnet", help="claude:opus:xhigh | codex:gpt-6-astra:xhigh | agy:gemini-4-argon-high:high")
    ap.add_argument("--label", default="", help="benchmark label, e.g. opus-1")
    ap.add_argument("--viewer", default="http://localhost:8080", help="live viewer URL for this robot")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--reset", action="store_true", help="start a new trial: robot to stance, cube to start")
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d-%H%M%S") + (f"-{args.label}" if args.label else "")
    run = RUNS / run_id
    run.mkdir(parents=True)
    system = (ROOT / "prompts" / "system.md").read_text()
    (run / "system.md").write_text(system)
    summary = {"id": run_id, "task": args.task, "model": args.llm, "label": args.label, "api": API, "viewer": args.viewer, "status": "running", "steps": [],
               "started": time.time()}
    write_json(run / "run.json", summary)
    (RUNS / "LATEST").write_text(run_id)

    obs = http("/reset", {}) if args.reset else http("/obs")
    rec = http("/record", {"action": "start", "name": run_id})  # full video of the robot, saved on the pod
    summary["video_on_pod"] = rec.get("recording")
    for n in range(1, args.max_steps + 1):
        step_dir = run / f"step-{n:02d}"
        step_dir.mkdir()
        prompt = build_prompt(args.task, summary["steps"], obs, args.max_steps)
        (step_dir / "prompt.md").write_text(prompt)
        entry = {"n": n, "status": "thinking", "sim_time_before": obs["sim_time"], "t_start": time.time()}
        summary["steps"].append(entry)
        write_json(run / "run.json", summary)

        for attempt in range(3):  # a hung or failed CLI call is retried; the robot has not moved meanwhile
            reply, meta = ask_llm(system, prompt, args.llm)
            if extract_code(reply):
                break
            entry.setdefault("llm_retries", []).append(meta.get("error") or "no code block")
            write_json(run / "run.json", summary)
        (step_dir / "response.md").write_text(reply)
        entry.update(meta)
        code = extract_code(reply)
        if code is None:
            entry.update(status="no_code", code="", output=f"(no python block in reply) {meta.get('error', '')}")
            write_json(run / "run.json", summary)
            break
        (step_dir / "code.py").write_text(PREAMBLE + code + "\n")
        entry.update(status="running", code=code, explanation=reply.split("```")[0].strip())
        write_json(run / "run.json", summary)

        t0 = time.time()
        env = dict(os.environ, PYTHONPATH=str(ROOT / "controller"), STEP_EVENTS=str(step_dir / "events.jsonl"),
                   ROBOT_API=API)
        try:
            proc = subprocess.run([str(PY), str(step_dir / "code.py")], capture_output=True, text=True,
                                  timeout=1800, env=env, cwd=str(step_dir))
            output = (proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.returncode else "")).strip()
        except subprocess.TimeoutExpired:
            output = "[timeout after 1800 s]"
        (step_dir / "output.txt").write_text(output)
        obs = http("/obs")
        truth = http("/truth")
        entry["truth_after"] = truth
        summary["max_lift_m"] = max(summary.get("max_lift_m", -1.0), truth["cube_bottom_above_table_m"])
        events = [json.loads(line) for line in (step_dir / "events.jsonl").read_text().splitlines()] \
            if (step_dir / "events.jsonl").exists() else []
        entry.update(status="done", output=output, exec_wall_s=round(time.time() - t0, 1),
                     sim_time_after=obs["sim_time"], events=events,
                     cube_after=obs["perceived_objects"]["orange_cube"]["position"])
        write_json(run / "run.json", summary)
        if "TASK_COMPLETE" in output or "TASK_FAILED" in output:
            summary["status"] = "complete" if "TASK_COMPLETE" in output else "failed"
            break
    else:
        summary["status"] = "out_of_steps"
    if summary["status"] == "running":
        summary["status"] = "stopped"
    # Referee (ground truth, independent of what the AI printed): the cube bottom must be >= 10 cm above the
    # table now and still after the robot holds its current targets for 2 more seconds.
    before = http("/truth")["cube_bottom_above_table_m"]
    http("/act", {"targets": {}, "duration": 2.0})
    after = http("/truth")["cube_bottom_above_table_m"]
    summary["referee"] = {"lift_end_m": before, "lift_after_hold_m": after,
                          "success": bool(before >= 0.10 and after >= 0.10),
                          "ai_claimed_complete": summary["status"] == "complete"}
    http("/record", {"action": "stop"})
    summary["finished"] = time.time()
    write_json(run / "run.json", summary)
    print(json.dumps({"run": run_id, "status": summary["status"], "steps": len(summary["steps"]),
                      "referee": summary["referee"]}))


if __name__ == "__main__":
    sys.exit(main())
