"""Ask the model that did a run a question about it, through the same backend it ran on.

    .venv/bin/python controller/ask_run.py RUN_ID --llm claude:opus:xhigh --question "..." --out NAME
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_episode import ask_llm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--llm", required=True)
ap.add_argument("--question", required=True)
ap.add_argument("--out", default="question")
args = ap.parse_args()

run_dir = ROOT / "runs" / args.run
run = json.loads((run_dir / "run.json").read_text())
parts = [f"# Your run\n\nTask: {run['task']}\n\n<system_prompt>\n{(run_dir / 'system.md').read_text()}\n</system_prompt>\n"]
for s in run["steps"]:
    parts.append(f"## Turn {s['n']}\n\nYour note: {s.get('explanation', '')}\n\n```python\n{s.get('code', '')}\n```\n\n"
                 f"Output:\n```\n{(s.get('output') or '')[-3000:]}\n```\n")
parts.append(f"Referee result: {json.dumps(run.get('referee'))}\n\n# Question\n\n{args.question}")
system = ("You are the model that controlled this robot in the run below; you wrote every code block. "
          "Answer as yourself, honestly, from the evidence in the transcript. You have no tools. "
          "Reply in plain text, no code.")
text, meta = ask_llm(system, "\n".join(parts), args.llm)
out = run_dir / f"{args.out}.md"
out.write_text(f"# {args.out}\n\nModel: {args.llm}\n\n## Question\n\n{args.question}\n\n## Answer\n\n{text}\n")
print(text or meta)
