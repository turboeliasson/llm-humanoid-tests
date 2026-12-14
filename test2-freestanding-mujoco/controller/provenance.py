"""What a test 2 run was made with: the "provenance" block that run.py and run_scripted.py write into run.json.

collect() builds it at the start of a run. It records the git commit of this checkout and whether the tree had
uncommitted changes, the SHA-256 of every file that decides what the run measures (prompt, controller, referee,
plant, the SDK and harness the programs import, the model files the plant and the programs load), the Python,
MuJoCo, NumPy and onnxruntime versions on the plant side, the agent CLI version, the limits in force and the
noise seed. docs/run-format.md describes each field. tools/verify_run.py compares a run with a checkout.

Every key is always there. A value that could not be found out is null, and null_reasons says why, keyed by the
field name or, for a file, by its path. File paths are relative to the test 2 folder.

probe() is the plant-side half and needs only the standard library. For a pod, this file is sent over SSH and run
by the plant's own Python there, so the hashes and versions are those of the copies the pod actually used.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path

FORMAT = 1
ROOT = Path(__file__).resolve().parent.parent          # test2-freestanding-mujoco/
# What the plant loads or runs. On a pod: the synced project folder (core.REMOTE, the working folder of core.pod).
PLANT_FILES = ("plant/server.py", "plant/exec_code.py", "plant/opclient.py", "plant/walk/walker.py",
               "plant/walk/policy.onnx", "plant/walk/policy_spec.json", "model/scene.mjb", "model/standing_qpos.npy")
LOCAL_ONLY = ("plant/localplant.py",)
# What the programs read: the bare SDK, the harness folder of their setup, kinematics.json (robot_sdk.py) and
# robot_only.mjb (the harnesses). On a pod these are the copies pod/install.sh puts in /srv/sdk and /srv/ai/share.
SDK = "sdk/robot_sdk.py"
SHARE = ("model/kinematics.json", "model/robot_only.mjb")
POD_COPIES = {SDK: "/srv/sdk/bare/robot_sdk.py", "model/kinematics.json": "/srv/ai/share/kinematics.json",
              "model/robot_only.mjb": "/srv/ai/share/robot_only.mjb"}
# Controller side, always hashed in this checkout. run.py adds the prompt, the MCP server and the adapter.
CONTROLLER = ("controller/core.py", "controller/referee.py")
MODEL_RUN = ("controller/robot_mcp.py", "controller/adapters/__init__.py")
EXEC_LIMITS = {"BUDGET": "program_robot_s", "WALL": "program_wall_s"}
PLANT_VERSIONS = ("mujoco", "numpy", "onnxruntime")
SKIP = {"__pycache__"}
CHANGED_MAX = 200


def seed_arg(text: str) -> int:
    """argparse type for --seed: a whole number of 0 or more (what numpy.random.default_rng accepts)."""
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"not a whole number of 0 or more: {text!r}")
    return value


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Hash of a text as UTF-8, which is how the controller writes prompt files and sends prompts."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def folder_files(folder: Path) -> list[str]:
    """Files under FOLDER, as sorted relative POSIX paths, without __pycache__ and .pyc files."""
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and p.suffix != ".pyc" and not SKIP & set(p.relative_to(folder).parts))


def sdk_folders(cond: str) -> list[str]:
    """Folders on the programs' import path besides sdk/: the harness folder of the setup (none for bare)."""
    return [] if cond == "bare" else [cond]


def program_limits(exec_code_source: str, cond: str) -> tuple[dict, dict]:
    """BUDGET (robot seconds a program may use) and WALL (wall seconds) from plant/exec_code.py, read without running
    it. A value given per setup as a dict literal is looked up for COND. Returns (values, reasons for the nulls)."""
    out, why = {v: None for v in EXEC_LIMITS.values()}, {}
    found = {}
    try:
        tree = ast.parse(exec_code_source)
    except SyntaxError:
        tree = ast.Module(body=[], type_ignores=[])
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                pairs = [(target, node.value)]
            elif isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple) and len(target.elts) == len(node.value.elts):
                pairs = list(zip(target.elts, node.value.elts))
            else:
                pairs = []
            for name, value in pairs:
                if isinstance(name, ast.Name) and name.id in EXEC_LIMITS:
                    found[name.id] = value
    for const, key in EXEC_LIMITS.items():
        if const not in found:
            why[key] = f"no {const} = ... assignment at the top level of plant/exec_code.py"
            continue
        try:
            value = ast.literal_eval(found[const])
        except ValueError:
            why[key] = f"{const} in plant/exec_code.py is not a plain value"
            continue
        if isinstance(value, dict):
            value = value.get(cond)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            why[key] = f"{const} in plant/exec_code.py gives no number for setup {cond!r}"
            continue
        out[key] = value
    return out, why


def probe(spec: dict) -> dict:
    """Plant side: hash spec["files"] ({key: path}) and every file under spec["dirs"] ({key: folder}, one entry per
    file as "<key>/<path in the folder>"), report this interpreter's Python, MuJoCo, NumPy and onnxruntime versions,
    and read the program limits from spec["exec_code"]. spec["where"] names the place in the reasons for nulls."""
    where = spec.get("where", "here")
    sha, why = {}, {}
    for key, path in spec.get("files", {}).items():
        try:
            sha[key] = sha256_file(path)
        except FileNotFoundError:
            sha[key], why[key] = None, f"not found {where}"
        except OSError as e:
            sha[key], why[key] = None, f"could not be read {where} ({type(e).__name__})"
    for key, folder in spec.get("dirs", {}).items():
        folder = Path(folder)
        if not folder.is_dir():
            sha[key + "/"], why[key + "/"] = None, f"folder not found {where}"
            continue
        for rel in folder_files(folder):
            try:
                sha[f"{key}/{rel}"] = sha256_file(folder / rel)
            except OSError as e:
                sha[f"{key}/{rel}"], why[f"{key}/{rel}"] = None, f"could not be read {where} ({type(e).__name__})"
    out = {"plant_python": platform.python_version()}
    for dist in PLANT_VERSIONS:
        try:
            out[f"plant_{dist}"] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out[f"plant_{dist}"], why[f"plant_{dist}"] = None, f"{dist} is not installed for the plant's Python {where}"
    try:
        source = Path(spec["exec_code"]).read_text()
    except (KeyError, OSError):
        source = None
    if source is None:
        out.update({v: None for v in EXEC_LIMITS.values()})
        why.update({v: f"plant/exec_code.py not found {where}" for v in EXEC_LIMITS.values()})
    else:
        limits, reasons = program_limits(source, spec.get("cond", ""))
        out.update(limits)
        why.update(reasons)
    out["sha256"], out["null_reasons"] = sha, why
    return out


def plant_spec(cond: str, local: bool, root: Path = ROOT) -> dict:
    """What probe() should look at for a run in setup COND: this checkout for a local plant, the pod's copies otherwise."""
    rels = PLANT_FILES + (LOCAL_ONLY if local else ()) + (SDK,) + SHARE
    if local:
        return {"files": {r: str(root / r) for r in rels}, "dirs": {d: str(root / d) for d in sdk_folders(cond)},
                "exec_code": str(root / "plant" / "exec_code.py"), "cond": cond, "where": "in this checkout"}
    return {"files": {r: POD_COPIES.get(r, r) for r in rels}, "dirs": {d: f"/srv/sdk/{d}" for d in sdk_folders(cond)},
            "exec_code": "plant/exec_code.py", "cond": cond, "where": "on the pod"}


def git_state(root: Path = ROOT) -> tuple[dict, dict]:
    """Commit of the checkout and its uncommitted changes. Changes under runs/ and runs-local/ are left out: run
    folders are not code, and a run that is being written would otherwise mark every tree dirty."""
    out, why = {"git_commit": None, "git_dirty": None, "git_changed": None}, {}

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60, check=True).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        raw = git("status", "--porcelain=v1", "-z")
    except FileNotFoundError:
        reason = "git is not installed"
    except subprocess.CalledProcessError:
        reason = "not a git checkout (git rev-parse or git status failed)"
    except subprocess.TimeoutExpired:
        reason = "git did not answer within 60 s"
    else:
        entries, changed = raw.split("\0"), []
        i = 0
        while i < len(entries):
            entry = entries[i]
            i += 1
            if len(entry) < 4:
                continue
            code, path = entry[:2], entry[3:]
            if code[0] in "RC":
                i += 1                              # -z puts the original path of a rename or copy next
            if {"runs", "runs-local"} & set(path.rstrip("/").split("/")):
                continue
            changed.append(f"{code.strip()} {path}")
        changed.sort(key=lambda e: e.split(" ", 1)[1])
        if len(changed) > CHANGED_MAX:
            changed = changed[:CHANGED_MAX] + [f"... and {len(changed) - CHANGED_MAX} more"]
        out.update(git_commit=commit, git_dirty=bool(changed), git_changed=changed)
        return out, why
    return out, {k: reason for k in out}


def seed_from_start_line(text: str) -> int | None:
    """The seed the plant printed in its start line ("robot NAME ready, scenario S, seed N"), if it printed one."""
    m = re.search(r"ready, scenario \S+, seed (\d+)", text or "")
    return int(m.group(1)) if m else None


def _pod_probe(pod_id: str, spec: dict, ask_pod=None) -> dict:
    """Run probe() with the pod's plant Python: this file goes over SSH as the program on standard input and the spec
    as its argument (python - SPEC). ASK_POD(spec_json, program) stands in for that in tests."""
    source, arg = Path(__file__).read_text(), json.dumps(spec)
    if ask_pod is not None:
        return json.loads(ask_pod(arg, source))
    from core import PY, pod
    return json.loads(pod(pod_id, f"{PY} - {shlex.quote(arg)}", stdin=source, tries=3))


def collect(entry: str, cond: str, pod_id: str, seed: int, max_calls: int, plant_start: str = "",
            adapter=None, session=None, root: Path = ROOT, ask_pod=None) -> dict:
    """The provenance block for one run.

    ENTRY is the controller script ("run.py" or "run_scripted.py"), POD_ID "local" or a pod id, PLANT_START what
    core.start_robot returned. ADAPTER and SESSION are the model adapter module and its Session for a model run,
    None for a scripted run. ASK_POD(spec_json, program) replaces the SSH call to the pod in tests.
    """
    local = pod_id == "local"
    block, why, sha = {"format": FORMAT, "entry_point": entry}, {}, {}

    def guarded(keys, fn):
        """Run one part; if it fails in an unforeseen way, its keys become null instead of stopping the run."""
        try:
            fn()
        except Exception as e:  # a run must never fail because its record could not be completed
            for k in keys:
                block[k] = None
                why[k] = f"provenance.py failed here ({type(e).__name__})"
            print(f"provenance: {keys[0]}...: {type(e).__name__}: {e}", file=sys.stderr)

    def git_part():
        values, reasons = git_state(root)
        block.update(values)
        why.update(reasons)
    guarded(["git_commit", "git_dirty", "git_changed"], git_part)

    block["seed"] = int(seed)
    block["seed_plant_reported"] = seed_from_start_line(plant_start)
    if block["seed_plant_reported"] is None:
        why["seed_plant_reported"] = "the plant's start line names no seed (plant code from before the --seed option?)"
    elif block["seed_plant_reported"] != block["seed"]:
        print(f"provenance: asked for seed {seed}, the plant reports seed {block['seed_plant_reported']}", file=sys.stderr)
    block["max_calls"] = int(max_calls)
    block["session_timeout_s"] = None
    block["program_robot_s"] = block["program_wall_s"] = None      # filled from the plant side below

    files = list(CONTROLLER) + [f"controller/{entry}"]
    no_model = "scripted run: no model, no agent CLI and no prompt"
    for k in ("adapter", "agent_cli_version", "prompt_file", "prompt_via", "first_message_sha256"):
        block[k] = None
    if adapter is None:
        why.update({k: no_model for k in ("adapter", "agent_cli_version", "prompt_file", "prompt_via", "first_message_sha256",
                                          "session_timeout_s")})
    else:
        def model_part():
            name = adapter.__name__.rsplit(".", 1)[-1]
            block["adapter"] = name
            files.extend(MODEL_RUN + (f"controller/adapters/{name}.py",))
            block["session_timeout_s"] = float(session.timeout_s)
            block["prompt_file"] = f"prompts/{cond}.md"
            files.append(block["prompt_file"])
            if hasattr(adapter, "cli_version"):
                try:
                    block["agent_cli_version"] = adapter.cli_version()
                except FileNotFoundError:
                    why["agent_cli_version"] = "the agent CLI was not found on PATH"
                except subprocess.TimeoutExpired:
                    why["agent_cli_version"] = "the agent CLI did not print its version within the time limit"
                except subprocess.CalledProcessError as e:
                    why["agent_cli_version"] = f"the agent CLI's version command exited {e.returncode}"
            else:
                why["agent_cli_version"] = f"adapter {name} has no cli_version()"
            if hasattr(adapter, "sent_prompt"):
                system, first = adapter.sent_prompt(session)
                block["prompt_via"] = "first_message" if system is None else "system_prompt"
                block["first_message_sha256"] = sha256_text(first)
            else:
                for k in ("prompt_via", "first_message_sha256"):
                    why[k] = f"adapter {name} has no sent_prompt()"
        guarded(["adapter", "agent_cli_version", "prompt_file", "prompt_via", "first_message_sha256", "session_timeout_s"],
                model_part)

    block["controller_python"] = platform.python_version()
    block["plant_side"] = "local" if local else "pod"
    for v in PLANT_VERSIONS:
        block[f"plant_{v}"] = None
    block["plant_python"] = None
    plant_keys = ["plant_python"] + [f"plant_{v}" for v in PLANT_VERSIONS] + list(EXEC_LIMITS.values())

    def plant_part():
        spec = plant_spec(cond, local, root)
        if local:
            res = probe(spec)
        else:
            try:
                res = _pod_probe(pod_id, spec, ask_pod)
            except Exception as e:  # SSH trouble, an old pod, bad JSON: record it and go on
                print(f"provenance: could not ask the pod: {type(e).__name__}: {e}", file=sys.stderr)
                reason = f"could not ask the pod ({type(e).__name__}); the controller printed the error"
                why.update({k: reason for k in plant_keys})
                why.update({r: reason for r in spec["files"]})
                why.update({d + "/": reason for d in spec["dirs"]})
                sha.update({r: None for r in spec["files"]})
                sha.update({d + "/": None for d in spec["dirs"]})
                return
        for k in plant_keys:
            block[k] = res.get(k)
        sha.update(res["sha256"])
        why.update(res["null_reasons"])
    guarded(plant_keys, plant_part)

    for rel in files:
        try:
            sha[rel] = sha256_file(root / rel)
        except OSError as e:
            sha[rel], why[rel] = None, f"not readable in this checkout ({type(e).__name__})"
    # keep the JSON key order stable and readable
    order = ["format", "entry_point", "git_commit", "git_dirty", "git_changed", "seed", "seed_plant_reported", "max_calls",
             "session_timeout_s", "program_robot_s", "program_wall_s", "adapter", "agent_cli_version", "prompt_file",
             "prompt_via", "first_message_sha256", "controller_python", "plant_side", "plant_python"] + \
            [f"plant_{v}" for v in PLANT_VERSIONS]
    out = {k: block.get(k) for k in order}
    out["sha256"] = dict(sorted(sha.items()))
    nulls = [k for k, v in out.items() if v is None] + [k for k, v in sha.items() if v is None]
    out["null_reasons"] = {k: why.get(k, "not determined") for k in sorted(nulls)}
    return out


if __name__ == "__main__":       # on a pod: python - '<spec as JSON>' < provenance.py
    print(json.dumps(probe(json.loads(sys.argv[1]))))
