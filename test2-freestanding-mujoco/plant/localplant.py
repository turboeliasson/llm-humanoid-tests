"""Local mode: the plant and the AI's programs on this machine, without SSH or a cloud machine.

    python plant/localplant.py start NAME [SCENARIO [SEED]]  start (or restart) a plant in the background
    python plant/localplant.py op NAME '{"op":"truth"}'    operator request, prints the JSON reply
    python plant/localplant.py exec NAME RUN_ID STEP COND < program.py
    python plant/localplant.py stop NAME
    python plant/localplant.py status                      list the local plants that are running

controller/core.py uses this when the pod name is "local". Sockets, camera frames, the AI's working folders and
the plant logs live under ROBOT_LOCAL_DIR (default: <system temp dir>/llm-humanoid-<uid>).

This is not a sandbox. On the pod the AI's programs run as a separate locked-down user (pod/install.sh,
plant/exec_code.py). Here they run as you. See docs/quickstart-local.md.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import opclient  # noqa: E402

SOCK_MAX = 100      # Unix socket paths may be at most 103 bytes on macOS and 107 on Linux


def state_dir() -> Path:
    d = Path(os.environ.get("ROBOT_LOCAL_DIR") or Path(tempfile.gettempdir()) / f"llm-humanoid-{os.getuid()}")
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d.resolve()


def run_dir() -> Path:
    d = state_dir() / "run"
    d.mkdir(mode=0o700, exist_ok=True)
    return d


def _sock(name: str, operator: bool) -> str:
    p = str(run_dir() / f"{name}{'.op' if operator else ''}.sock")
    if len(p) > SOCK_MAX:
        raise RuntimeError(f"socket path too long for Unix sockets ({len(p)} > {SOCK_MAX} bytes): {p}. "
                           "Use a shorter plant name or set ROBOT_LOCAL_DIR to a short folder such as /tmp/llmh.")
    return p


def _env() -> dict:
    env = dict(os.environ, ROBOT_LOCAL_DIR=str(state_dir()), ROBOT_RUN_DIR=str(run_dir()))
    if sys.platform.startswith("linux") and "MUJOCO_GL" not in env:
        env["MUJOCO_GL"] = "egl"        # headless camera rendering; MUJOCO_GL=osmesa also works (the pod used it)
    return env


def _command(pid: int) -> str:
    """The process state and command line, "STAT COMMAND", or "" if the process is gone."""
    if sys.platform.startswith("linux"):        # read /proc: slim Linux containers have no ps
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            args = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except FileNotFoundError:
            return ""
        return stat[stat.rindex(")") + 1:].split()[0] + " " + args
    return subprocess.run(["ps", "-p", str(pid), "-o", "stat=,command="], capture_output=True, text=True).stdout


def _pid(name: str) -> int | None:
    f = run_dir() / f"{name}.pid"
    if not f.exists():
        return None
    try:
        pid = int(f.read_text())
        os.kill(pid, 0)
        cmd = _command(pid)
        if "server.py" in cmd and f"--name {name}" in cmd and not cmd.lstrip().startswith("Z"):
            return pid
    except (ValueError, ProcessLookupError, PermissionError):
        pass
    f.unlink(missing_ok=True)       # stale: the process is gone, finished, or the pid now belongs to something else
    return None


def op(name: str, req: dict) -> dict:
    return opclient.op(name, req, sock=_sock(name, True))


def stop(name: str, timeout: float = 15.0) -> bool:
    """Shut a local plant down. Returns True if one was running."""
    pid = _pid(name)
    if pid is None:
        return False
    try:
        op(name, {"op": "shutdown"})
    except OSError:
        pass
    end = time.time() + timeout
    while time.time() < end and _pid(name) is not None:
        time.sleep(0.1)
        try:
            os.waitpid(pid, os.WNOHANG)     # reap it if this process started it
        except ChildProcessError:
            pass
    if _pid(name) is not None:
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.2)
    (run_dir() / f"{name}.pid").unlink(missing_ok=True)
    for s in (_sock(name, False), _sock(name, True)):
        Path(s).unlink(missing_ok=True)
    return True


def start(name: str, scenario: str = "pick", timeout: float = 180.0, seed: int = 0) -> str:
    """(Re)start one plant in the background, like pod/start_robot.sh. Returns the last lines of its log.
    SEED seeds the plant's sensor noise (plant/server.py --seed)."""
    for f in ("scene.mjb", "robot_only.mjb"):
        if not (ROOT / "model" / f).exists():
            raise RuntimeError(f"model/{f} is missing. Build it first: python {ROOT.name}/plant/export_model.py --mjb-only")
    _sock(name, True)
    stop(name)
    log = state_dir() / "logs" / f"{name}.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("w") as out:
        p = subprocess.Popen([sys.executable, str(HERE / "server.py"), "--name", name, "--scenario", scenario, "--seed", str(int(seed))],
                             stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=_env(),
                             cwd=str(log.parent), start_new_session=True)   # MuJoCo writes MUJOCO_LOG.TXT here
    (run_dir() / f"{name}.pid").write_text(str(p.pid))
    end = time.time() + timeout
    while time.time() < end:
        text = log.read_text()
        if "ready" in text:
            return "\n".join(text.strip().splitlines()[-2:])
        if p.poll() is not None:
            (run_dir() / f"{name}.pid").unlink(missing_ok=True)
            raise RuntimeError(f"the plant exited during start (code {p.returncode}):\n{text[-2000:]}")
        time.sleep(0.2)
    stop(name)
    raise RuntimeError(f"the plant did not start within {timeout:.0f} s; log: {log}")


def exec_program(name: str, run_id: str, step: int, cond: str, code: str, timeout: int = 1200) -> str:
    """Run one program through plant/exec_code.py, exactly as the pod does, minus the locked-down user.
    Returns exec_code.py's JSON output."""
    p = subprocess.run([sys.executable, str(HERE / "exec_code.py"), name, run_id, str(step), cond], input=code,
                       capture_output=True, text=True, timeout=timeout, env=_env(), cwd=str(state_dir()))
    if p.returncode:
        raise RuntimeError(f"exec_code failed ({p.returncode}): {p.stderr[-800:]} {p.stdout[-400:]}")
    return p.stdout


def running() -> list[str]:
    return sorted(f.stem for f in run_dir().glob("*.pid") if _pid(f.stem) is not None)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["start"]:
        print(start(a[1], a[2] if len(a) > 2 else "pick", seed=int(a[3]) if len(a) > 3 else 0))
    elif a[:1] == ["stop"]:
        print("stopped" if stop(a[1]) else "not running")
    elif a[:1] == ["op"]:
        print(json.dumps(op(a[1], json.loads(a[2]))))
    elif a[:1] == ["exec"]:
        print(exec_program(a[1], a[2], int(a[3]), a[4], sys.stdin.read()), end="")
    elif a[:1] == ["status"]:
        print("\n".join(running()) or "no local plants running")
    else:
        sys.exit(__doc__)
