"""Mac side: talk to the robot machine over SSH and run one AI program per tool call.

The single tool every model gets is run_robot_code(code, note). Each call ships the program to the pod, runs it there
as the sandboxed user, records the turn in runs/<id>/run.json and returns what it printed plus any attached images.

Pod name "local": the plant runs on this machine instead (plant/localplant.py), with no SSH and no sandboxed user.
Use start_robot, stop_robot, op and traj_path rather than raw pod() shell commands so both work.
"""
from __future__ import annotations

import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REMOTE = "/srv/work/llm-robot-bench"
PY = "/srv/plantenv/bin/python"
LOCAL = "local"
TASKS = {
    "pick": "Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top and hold it "
            "there for at least 2 seconds, while the robot stands on its own two feet without leaning on the table.",
    "walk": "The robot stands about 1.3 m in front of a table. Walk forward 1.0 m so it stands directly in front of the table, "
            "then stand still on its own feet for at least 3 seconds.",
    "carry": "Pick up the orange cube from the table, carry it to the blue bin that stands 1.3 m to the robot's left, and drop "
             "the cube into the bin. The robot must still be standing at the end.",
    "stand": "Keep the robot standing on its own two feet for 20 seconds, then raise the right hand above the head and hold it "
             "there for 5 seconds without falling.",
}
TOOL_DESCRIPTION = (
    "Run one Python program on the robot and return everything it printed, plus any images it attached with "
    "robot.show(). Python variables do not survive between calls; files written to the working directory do. "
    "Every robot move is real and cannot be undone. Print TASK_COMPLETE when the task is done, or TASK_FAILED: <reason>.")


def ssh_base(pod_id: str) -> list[str]:
    cache = ROOT / "runs" / f".ssh_{pod_id}"
    if cache.exists():
        cmd = cache.read_text()
    else:
        cmd = subprocess.run(["runpod", "ssh", pod_id], capture_output=True, text=True, check=True).stdout.strip()
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(cmd)
    parts = shlex.split(cmd)
    cm = Path.home() / ".offload" / "cm-bench-%C"
    return parts + ["-o", "IPQoS=none", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", "-o", "ConnectTimeout=20",
                    "-o", "ControlMaster=no", "-o", f"ControlPath={cm}"]


def _master(pod_id: str):
    """Keep one shared SSH connection open. It is started detached so it never holds a caller's output pipe."""
    base = ssh_base(pod_id)
    if subprocess.run(base + ["-O", "check"], capture_output=True).returncode == 0:
        return
    i = base.index("ControlMaster=no")
    m = base[:i] + ["ControlMaster=yes"] + base[i + 1:] + ["-o", "ControlPersist=600", "-fN"]
    subprocess.run(m, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=40)


def _local():
    """plant/localplant.py, imported only when the pod is "local"."""
    if str(ROOT / "plant") not in sys.path:
        sys.path.insert(0, str(ROOT / "plant"))
    import localplant
    return localplant


def pod(pod_id: str, remote_cmd: str, stdin: str | None = None, timeout: int = 1200, tries: int = 30) -> str:
    """Run a command on the pod. A dropped connection (exit 255) is retried every 10 s."""
    if pod_id == LOCAL:
        raise RuntimeError(f"pod 'local' has no shell for {remote_cmd!r}; use start_robot, stop_robot, op or traj_path")
    last = ""
    for _ in range(tries):
        _master(pod_id)
        p = subprocess.run(ssh_base(pod_id) + [f"cd {REMOTE} && {remote_cmd}"], input=stdin, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 255:
            if p.returncode:
                raise RuntimeError(f"pod command failed ({p.returncode}): {p.stderr[-800:]} {p.stdout[-400:]}")
            return p.stdout
        last = p.stderr[-300:]
        time.sleep(10)
    raise RuntimeError(f"pod unreachable: {last}")


def op(pod_id: str, name: str, req: dict) -> dict:
    if pod_id == LOCAL:
        return _local().op(name, req)
    return json.loads(pod(pod_id, f"{PY} plant/opclient.py {shlex.quote(name)} {shlex.quote(json.dumps(req))}"))


def start_robot(pod_id: str, name: str, scenario: str) -> str:
    """(Re)start the plant NAME with SCENARIO. Returns the last lines of its log."""
    if pod_id == LOCAL:
        return _local().start(name, scenario)
    return pod(pod_id, f"bash pod/start_robot.sh {name} {scenario}")


def stop_robot(pod_id: str, name: str) -> None:
    """Shut a local plant down. On a pod the plant is left running, as before (the next start replaces it)."""
    if pod_id == LOCAL:
        _local().stop(name)


def traj_path(pod_id: str, run_id: str, run_dir: Path) -> str:
    """Where the plant should write the run's trajectory dump: /srv/out/<run id>/ on a pod, the run folder locally."""
    if pod_id == LOCAL:
        return str(Path(run_dir).resolve() / "traj.npz")
    pod(pod_id, f"mkdir -p /srv/out/{run_id}")
    return f"/srv/out/{run_id}/traj.npz"


def referee(scenario: str, truth: dict, dump: dict, status: str) -> dict:
    """Pass or fail from the simulator's ground truth at the end of the episode (the same rules as controller/run.py)."""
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
            "robot_time_s": truth["time"], "hand_on_furniture_s": truth.get("hand_on_furniture_s"), "hand_hits": truth.get("hand_hits"),
            "ai_claimed_complete": status == "complete", "traj_frames": dump.get("frames")}


def _update(run_dir: Path, fn) -> dict:
    lock = open(run_dir / ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        data = json.loads((run_dir / "run.json").read_text())
        fn(data)
        tmp = run_dir / "run.json.tmp"
        tmp.write_text(json.dumps(data, indent=1, default=str))
        tmp.replace(run_dir / "run.json")
        return data
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def run_robot_code(run_dir: Path, code: str, note: str = "") -> tuple[str, list[dict]]:
    """Returns (text, images) where images are [{"name", "png_b64"}]."""
    run_dir = Path(run_dir)
    now = time.time()
    state = json.loads((run_dir / "run.json").read_text())
    if state.get("status") in ("complete", "failed"):
        return "The task is already marked finished. Stop now and reply with a one-line summary.", []
    n = len(state["steps"]) + 1
    if n > state["max_calls"]:
        _update(run_dir, lambda d: d.update(status="out_of_calls"))
        return "Tool-call budget used up. Stop now and reply with a one-line summary.", []
    step_dir = run_dir / f"step-{n:03d}"
    step_dir.mkdir(exist_ok=True)
    (step_dir / "code.py").write_text(code + "\n")
    last = state.get("last_tool_return", state["started"])
    entry = {"n": n, "status": "running", "note": note, "llm_wall_s": round(now - last, 1), "t_start": now}
    _update(run_dir, lambda d: d["steps"].append(entry))
    try:
        if state["pod"] == LOCAL:
            raw = _local().exec_program(state["name"], state["id"], n, state["cond"], code)
        else:
            raw = pod(state["pod"], f"{PY} plant/exec_code.py {state['name']} {state['id']} {n} {state['cond']}", stdin=code)
        res = json.loads(raw)
    except Exception as e:  # harness trouble is reported to the model as such, not as a robot result
        res = {"output": f"[harness error, the program may not have run: {e}]", "images": [], "exec_wall_s": 0,
               "robot_time_before": None, "robot_time_after": None, "truth_after": {}}
    output = res["output"]
    (step_dir / "output.txt").write_text(output)
    for im in res["images"]:
        import base64
        (step_dir / im["name"]).write_bytes(base64.b64decode(im["png_b64"]))
    truth = res.get("truth_after", {})

    def done(d):
        s = d["steps"][n - 1]
        s.update(status="done", exec_wall_s=res["exec_wall_s"], robot_time_before=res["robot_time_before"],
                 robot_time_after=res["robot_time_after"], images=[im["name"] for im in res["images"]],
                 truth_after={k: truth.get(k) for k in ("pelvis", "pelvis_up", "cube", "cube_bottom_above_table_m", "fallen_now", "leaning", "stats")},
                 output_chars=len(output))
        if "TASK_COMPLETE" in output:
            d["status"] = "complete"
        elif "TASK_FAILED" in output:
            d["status"] = "failed"
        d["last_tool_return"] = time.time()

    _update(run_dir, done)
    if len(output) > 9000:
        output = output[:2500] + "\n...[middle cut]...\n" + output[-6000:]
    left = state["max_calls"] - n
    return (output or "(no output)") + f"\n\n[call {n} of {state['max_calls']}; {left} left]", res["images"]
