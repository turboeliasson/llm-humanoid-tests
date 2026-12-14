"""Check test 2 run folders against a checkout, hash by hash.

    python3 tools/verify_run.py RUN_DIR [RUN_DIR ...] [--checkout DIR]

RUN_DIR is a run folder (runs/<id> or runs-local/<id>). DIR is the repository to compare with, by default the one
this tool is in. For every file the run recorded in the provenance block of its run.json (docs/run-format.md), it
prints whether the checkout has the same file. It also lists files in the checkout's harness folder that the run
did not have, checks the run folder's own system.md and prompt.txt against the recorded hashes, checks that the
plant reported the seed the run asked for, and compares the commit (for information: the hashes decide).

Runs written before runs recorded their provenance, which is every published run, have nothing to check. They are
reported as "no provenance recorded", which is not a failure.

Exit code 0: every recorded hash matches, or nothing was recorded. 1: something differs or is missing.
2: a RUN_DIR has no run.json. Standard library only; no simulator needed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST2 = "test2-freestanding-mujoco"
sys.path.insert(0, str(ROOT / TEST2 / "controller"))
from provenance import folder_files, sdk_folders, sha256_file  # noqa: E402

FAIL = ("DIFFERS", "MISSING", "NEW")


def test2_folder(checkout: Path) -> Path:
    """The test 2 folder of a checkout; a test 2 folder given directly is used as it is."""
    return checkout / TEST2 if (checkout / TEST2).is_dir() else checkout


def git_head(checkout: Path) -> str | None:
    """HEAD of CHECKOUT, or None if it is not the top of a git checkout."""
    try:
        top, head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "--show-toplevel", "HEAD"], capture_output=True,
                                   text=True, timeout=60, check=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return head if Path(top).resolve() == checkout.resolve() else None


def compare(path: Path, want: str, what: str) -> tuple[str, str, str]:
    if not path.is_file():
        hint = " (build it: python3 test2-freestanding-mujoco/plant/export_model.py --mjb-only)" if what.endswith(".mjb") else ""
        return "MISSING", what, "not there" + hint
    got = sha256_file(path)
    if got != want:
        return "DIFFERS", what, f"recorded {want[:12]}, now {got[:12]}"
    return "same", what, ""


def verify(run_dir: Path, checkout: Path) -> dict:
    """Compare one run folder with a checkout. Returns {"provenance": bool, "ok": bool, "rows": [(status, what,
    detail)], "header": [lines]}. Status is same, DIFFERS, MISSING, NEW or "not recorded"; the first three
    in capitals make ok False."""
    data = json.loads((run_dir / "run.json").read_text())
    p = data.get("provenance")
    if not isinstance(p, dict):
        return {"provenance": False, "ok": True, "rows": [], "header": []}
    base = test2_folder(checkout)
    sha, reasons = p.get("sha256") or {}, p.get("null_reasons") or {}
    rows = []
    for rel, want in sorted(sha.items()):
        if want is None:
            rows.append(("not recorded", rel, reasons.get(rel, "")))
        else:
            rows.append(compare(base / rel, want, rel))
    for folder in sdk_folders(data.get("cond", "")):
        if f"{folder}/" not in sha and (base / folder).is_dir():
            rows += [("NEW", f"{folder}/{rel}", "in the checkout, not in the run")
                     for rel in folder_files(base / folder) if f"{folder}/{rel}" not in sha]
    # the run folder itself: the prompt file as the run saved it, and the first message as it was sent
    if p.get("prompt_file") and sha.get(p["prompt_file"]):
        rows.append(compare(run_dir / "system.md", sha[p["prompt_file"]], f"system.md in the run folder (= {p['prompt_file']})"))
    if p.get("first_message_sha256"):
        rows.append(compare(run_dir / "prompt.txt", p["first_message_sha256"], "prompt.txt in the run folder"))
    if p.get("seed_plant_reported") is not None and p["seed_plant_reported"] != p.get("seed"):
        rows.append(("DIFFERS", "seed", f"the run asked for {p.get('seed')}, the plant reported {p['seed_plant_reported']}"))
    head = git_head(checkout)
    rec = p.get("git_commit")
    changed = p.get("git_changed") or []
    header = [
        f"recorded: commit {rec[:12] if rec else 'unknown'}"
        + (f", with uncommitted changes in {len(changed)} files" if p.get("git_dirty") else ", clean tree" if p.get("git_dirty") is False else "")
        + f"; seed {p.get('seed')}; plant {p.get('plant_side')} (Python {p.get('plant_python')}, MuJoCo {p.get('plant_mujoco')}, "
          f"NumPy {p.get('plant_numpy')})",
        f"checkout: commit {head[:12] if head else 'unknown (not the top folder of a git checkout)'}"
        + ("" if not (head and rec) else " (the same commit)" if head == rec else " (a different commit)"),
    ]
    return {"provenance": True, "ok": not any(r[0] in FAIL for r in rows), "rows": rows, "header": header}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="run folders")
    ap.add_argument("--checkout", type=Path, default=ROOT, help="repository to compare with (default: this one)")
    a = ap.parse_args(argv)
    code = 0
    for run_dir in a.runs:
        if not (run_dir / "run.json").is_file():
            print(f"{run_dir}: no run.json", file=sys.stderr)
            code = 2
            continue
        res = verify(run_dir, a.checkout)
        if not res["provenance"]:
            print(f"{run_dir.name}: no provenance recorded (this run was written before runs recorded their code)")
            continue
        print(f"{run_dir.name}")
        for line in res["header"]:
            print(f"  {line}")
        for status, what, detail in res["rows"]:
            print(f"  {status:13} {what}" + (f"  ({detail})" if detail else ""))
        counts = {s: sum(r[0] == s for r in res["rows"]) for s in ("same", *FAIL, "not recorded")}
        tail = f", {counts['not recorded']} not recorded by the run" if counts["not recorded"] else ""
        if res["ok"]:
            print(f"  result: the checkout matches this run ({counts['same']} same{tail})")
        else:
            print(f"  result: the checkout does NOT match this run ({counts['DIFFERS']} differ, {counts['MISSING']} missing, "
                  f"{counts['NEW']} new, {counts['same']} same{tail})")
            code = max(code, 1)
    return code


if __name__ == "__main__":
    sys.exit(main())
