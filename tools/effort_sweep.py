"""Results table for the GPT-6.3 Astra effort sweep on the test 2 carry task (Harness 2), with the Fable 5.2 baseline.

    python3 tools/effort_sweep.py              print the table as Markdown
    python3 tools/effort_sweep.py --write      also replace the table in docs/astra-6.3-effort-sweep.md
    python3 tools/effort_sweep.py --check      exit 1 if the table in that doc does not match the run folders
    python3 tools/effort_sweep.py --csv FILE   also write the rows as CSV

It reads only run.json in each run folder (standard library, no simulator, no trajectories) and stops with an
error if the runs are not comparable: same task text, setup harness2, scenario carry, 60-call budget, one model
across the sweep, and the effort recorded in run.json must match the folder name. --glob and --baseline make
the same table for another model's sweep.

Column meanings, all taken from run.json:
  Wall time        last_tool_return - started: from session start to the end of the last completed tool call
  Planner          sum of llm_wall_s: time between tool calls, when the model was thinking
  Execution        sum of exec_wall_s: time the robot machine spent running the model's programs
  Robot time       simulated seconds (referee robot_time_s)
  Tool calls       completed run_robot_code calls
  Falls, Resets    referee counts
  Hand on furniture  seconds with any finger or palm touching the table or the bin (referee hand_on_furniture_s)

A run without a referee block did not complete. For those, the numbers come from the ground-truth snapshot the
harness saved after the last completed tool call, and hand-on-furniture time is hand_furniture_ticks * 0.02 s,
the same formula the referee uses (plant/server.py). The script checks that formula against every finished run.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "test2-freestanding-mujoco" / "runs"
DOC = ROOT / "docs" / "astra-6.3-effort-sweep.md"
BASELINE = "20261115-214121-h2-carry-fable-2"
SWEEP_GLOB = "*-astra63-carry-*"
LEVELS = ("low", "medium", "high", "xhigh", "max", "ultra", "persistent")
TICK = 0.02  # seconds per simulator tick, plant/server.py
START, END = "<!-- effort-sweep-table:start -->", "<!-- effort-sweep-table:end -->"
NAMES = {"gpt-6.3-astra": "GPT-6.3 Astra", "claude-fable-5-2": "Fable 5.2"}


def check(ok: bool, msg: str):
    if not ok:
        sys.exit(f"effort_sweep: {msg}")


def row(folder: Path, base_task: str, sweep: bool) -> dict:
    d = json.loads((folder / "run.json").read_text())
    model, effort = d["model"].rsplit(":", 1)
    check(d["task"] == base_task, f"{folder.name}: task text differs from the baseline")
    check((d["cond"], d["scenario"], d["max_calls"]) == ("harness2", "carry", 60), f"{folder.name}: not a harness2 carry run with 60 calls")
    check(len(d["steps"]) <= d["max_calls"], f"{folder.name}: more steps than the call budget")
    if sweep:
        check(folder.name.endswith(f"-{effort}"), f"{folder.name}: run.json says effort {effort}")
    done = [s for s in d["steps"] if s["status"] == "done"]
    check(bool(done), f"{folder.name}: no completed tool call")
    last = done[-1]
    stats = last["truth_after"]["stats"]
    ref = d.get("referee")
    planner = sum(s["llm_wall_s"] for s in done)
    execution = sum(s["exec_wall_s"] for s in done)
    if ref:
        check(len(done) == len(d["steps"]), f"{folder.name}: finished run with an unfinished step")
        check(last["robot_time_after"] == ref["robot_time_s"], f"{folder.name}: last step and referee disagree on robot time")
        check((stats["falls"], stats["resets"]) == (ref["falls"], ref["resets"]), f"{folder.name}: last step and referee disagree on falls/resets")
        check(round(stats.get("hand_furniture_ticks", 0) * TICK, 2) == ref["hand_on_furniture_s"], f"{folder.name}: hand contact formula does not match the referee")
        check(abs(planner - d["llm_wall_s"]) < 0.05 and abs(execution - d["exec_wall_s"]) < 0.05, f"{folder.name}: step times do not add up to run.json totals")
        check(ref["success"] == (ref["cube_in_bin"] and ref["upright_at_end"]), f"{folder.name}: referee verdict is inconsistent")
        outcome = "pass" if ref["success"] else "fail"
        robot, falls, resets, hand = ref["robot_time_s"], ref["falls"], ref["resets"], ref["hand_on_furniture_s"]
    else:
        outcome = "did not complete"
        robot, falls, resets = last["robot_time_after"], stats["falls"], stats["resets"]
        hand = round(stats.get("hand_furniture_ticks", 0) * TICK, 2)
    return {"model": NAMES.get(model, model), "effort": effort, "date": f"{folder.name[:4]}-{folder.name[4:6]}-{folder.name[6:8]}",
            "outcome": outcome, "wall_min": round((d["last_tool_return"] - d["started"]) / 60, 1),
            "planner_min": round(planner / 60, 1), "execution_min": round(execution / 60, 1), "robot_time_s": robot,
            "tool_calls": len(done), "falls": falls, "resets": resets, "hand_on_furniture_s": hand, "run": folder.name,
            "unfinished_call": len(d["steps"]) if len(done) < len(d["steps"]) else None, "status": d["status"]}


def collect(runs: Path, pattern: str = SWEEP_GLOB, baseline: str = BASELINE) -> list[dict]:
    base = runs / baseline
    check(base.is_dir(), f"baseline run folder {base} not found")
    base_task = json.loads((base / "run.json").read_text())["task"]
    sweep = [row(f, base_task, True) for f in runs.glob(pattern) if (f / "run.json").exists() and f.name != baseline]
    check(bool(sweep), f"no {pattern} run folders in {runs}")
    check(len({r["model"] for r in sweep}) == 1, f"{pattern} matches runs of more than one model")
    order = {lvl: i for i, lvl in enumerate(LEVELS)}
    sweep.sort(key=lambda r: (order.get(r["effort"], len(LEVELS)), r["run"]))
    return sweep + [row(base, base_task, False)]


def markdown(rows: list[dict]) -> str:
    head = ["Model", "Effort", "Date", "Outcome", "Wall time (min)", "Planner (min)", "Execution (min)", "Robot time (s)",
            "Tool calls", "Falls", "Resets", "Hand on furniture (s)", "Run folder"]
    keys = ["model", "effort", "date", "outcome", "wall_min", "planner_min", "execution_min", "robot_time_s",
            "tool_calls", "falls", "resets", "hand_on_furniture_s", "run"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [f"`{r[k]}`" if k == "run" else str(r[k]) for k in keys]
        out.append("| " + " | ".join(cells) + " |")
    notes = [r for r in rows if r["outcome"] == "did not complete"]
    if notes:
        out.append("")
        for r in notes:
            out.append(f"- {r['effort']}: no referee ran (run.json status `{r['status']}`). The session was stopped during tool call "
                       f"{r['unfinished_call']}, so the numbers describe the robot after call {r['tool_calls']}, the last one that finished.")
    return "\n".join(out) + "\n"


def doc_block(text: str) -> tuple[int, int]:
    i, j = text.find(START), text.find(END)
    check(i >= 0 and j > i, f"{DOC.name} has no {START} ... {END} block")
    return i + len(START), j


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, default=RUNS, help="run folder directory (default: test2-freestanding-mujoco/runs)")
    ap.add_argument("--glob", default=SWEEP_GLOB, help=f"run folders of the sweep, one model (default: {SWEEP_GLOB})")
    ap.add_argument("--baseline", default=BASELINE, help=f"run folder for the reference row (default: {BASELINE})")
    ap.add_argument("--write", action="store_true", help=f"replace the table in {DOC.relative_to(ROOT)}")
    ap.add_argument("--check", action="store_true", help=f"exit 1 if the table in {DOC.relative_to(ROOT)} is out of date")
    ap.add_argument("--csv", type=Path, help="also write the rows to this CSV file")
    a = ap.parse_args()
    rows = collect(a.runs, a.glob, a.baseline)
    if (a.write or a.check) and (a.glob, a.baseline) != (SWEEP_GLOB, BASELINE):
        check(False, "--write and --check are for the default Astra sweep only")
    table = markdown(rows)
    print(table, end="")
    if a.csv:
        with a.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if a.write or a.check:
        text = DOC.read_text()
        i, j = doc_block(text)
        current = text[i:j].strip("\n") + "\n"
        if a.check:
            if current != table:
                sys.exit(f"effort_sweep: the table in {DOC.relative_to(ROOT)} is out of date; run with --write")
            print(f"{DOC.relative_to(ROOT)} is up to date", file=sys.stderr)
        if a.write and current != table:
            DOC.write_text(text[:i] + "\n" + table + text[j:])
            print(f"updated {DOC.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()
