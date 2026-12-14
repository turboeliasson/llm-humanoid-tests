"""Paths and loaders shared by the tests. Nothing here needs a simulator, a GPU, the network or a model."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
TEST1 = ROOT / "test1-arms-isaaclab"
TEST2 = ROOT / "test2-freestanding-mujoco"
RUNS1 = TEST1 / "runs"
RUNS2 = TEST2 / "runs"
SCHEMAS = ROOT / "schemas"

# The pick-the-cube task as run_harness.py and bench.py state it. The duvet and "whole hand" runs used other tasks.
TEST1_PICK_TASK = ("Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top, "
                   "and hold it there for 2 seconds. Then print TASK_COMPLETE.")


def run_dirs(runs: Path) -> list[Path]:
    return sorted(p for p in runs.iterdir() if p.is_dir())


RUN_DIRS1 = run_dirs(RUNS1)
RUN_DIRS2 = run_dirs(RUNS2)


@lru_cache(maxsize=None)
def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def load_run(run_dir: Path) -> dict:
    """run.json of one run (cached; do not mutate the result)."""
    return _load(str(run_dir / "run.json"))


def runs1() -> list[dict]:
    return [load_run(d) for d in RUN_DIRS1]


def runs2() -> list[dict]:
    return [load_run(d) for d in RUN_DIRS2]


def step_dir(run_dir: Path, n: int) -> Path:
    """Test 1 numbers step folders with two digits, test 2 with three."""
    width = 2 if run_dir.parent == RUNS1 else 3
    return run_dir / f"step-{n:0{width}d}"


def is_continuous(run: dict) -> bool:
    """Test 1 runs made with run_harness.py (one long agent session) rather than run_episode.py."""
    return run.get("harness") == "continuous"


def prompt_version(run: dict) -> str:
    """Prompt file of a test 1 run. run_episode.py runs used prompts/system.md and did not record it."""
    return run.get("system_prompt", "system.md")


def run_minutes(run: dict) -> float:
    """Wall-clock minutes from the start to the moment the last program's result was back (thinking included).

    Continuous-harness and test 2 runs record that moment as last_tool_return. run_episode.py runs do not; for them
    it is the last step's start plus its model time and program time.
    """
    if "last_tool_return" in run:
        end = run["last_tool_return"]
    else:
        last = run["steps"][-1]
        end = last["t_start"] + last.get("llm_wall_s", 0.0) + last.get("exec_wall_s", 0.0)
    return (end - run["started"]) / 60.0


def observation_from_prompt(text: str) -> dict:
    """The observation JSON a run_episode.py prompt.md ends with."""
    m = re.search(r"# Latest observation\n\n```json\n(.*?)\n```\n", text, re.S)
    assert m, "prompt.md has no observation block"
    return json.loads(m.group(1))


def load_module(path: Path, name: str):
    """Import one source file under a unique module name, with its folder on sys.path for its sibling imports."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    sys.modules[name] = mod
    return mod


@lru_cache(maxsize=None)
def module(key: str):
    """The pure modules the tests use, imported once each."""
    paths = {
        "kin": TEST1 / "controller" / "kin.py",
        "robot_sdk1": TEST1 / "controller" / "robot_sdk.py",
        "run_episode": TEST1 / "controller" / "run_episode.py",
        "harness_core": TEST1 / "controller" / "harness_core.py",
        "bed": TEST1 / "sim" / "bed.py",
        "referee": TEST2 / "controller" / "referee.py",
        "setups": TEST2 / "plant" / "setups.py",
        "core": TEST2 / "controller" / "core.py",
    }
    return load_module(paths[key], f"_bench_{key}")
