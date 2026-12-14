#!/usr/bin/env python3
"""Check (and move) the code links in the docs, so each one still points at the code its sentence is about.

    python3 tools/doc_links.py            # list every code link that no longer points at its text; exit 1 if any
    python3 tools/doc_links.py --fix      # move line links whose text moved, where it moved unambiguously; then check

The docs cite code by line so a reader can check each statement. Line numbers move whenever the code changes, and a
link that still resolves can silently point at other code. So every code link carries the text it is about as its
Markdown link title, and that text is checked against the code:

    [`plant/setups.py`](../test2-freestanding-mujoco/plant/setups.py#L16 "ROBOT_TIME_S = {")

- A link with a line range (#L16 or #L16-L20) needs a title, and the title must be on the first line of the range.
- A link to a file with a title but no range: the title must be somewhere in the file (a function name, a quote).
- A range must lie inside the file. Markdown files get no ranges (GitHub shows them rendered and ignores the anchor),
  so a prompt is cited by a quote in the title.
- If the link text ends in a range (`sim/server.py:62-69`), it must be the range the link goes to.

Statements about the code the published runs were made with link to a fixed commit, which never moves:

    https://github.com/turboeliasson/llm-humanoid-tests/blob/<full commit id>/<path>#L10-L12 "text"

Only the commits in PINNED may be used. They are read with `git show`, so they need the repository's history; in a
shallow clone they are reported as unchecked. A link to this repository's code on a branch (/blob/main/...#L10) is
refused, because it drifts like a relative link.

--fix only touches relative line links whose title is no longer on the first line of their range and occurs on
exactly one line of the file: it moves the range there, keeps its length and updates a range in the link text. Links
into a pinned commit never need it. Read the diff afterwards. The link then
points at the right code, but whether the sentence is still true is for a person to check.

Whitespace runs are compared as one space. Standard library only, no network. tests/test_doc_links.py runs the check.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Commits the docs may pin. Add one only when a statement is about code that exists nowhere else in the tree.
PINNED = {
    "7cc977fd9be76baee1b19f0509f65f00bf07067d": "release 0.1.0: the code of the published test 1 runs and of the "
                                                "November test 2 runs (Opus 5.5 and Fable 5.2)",
}
REPO_BLOB = "https://github.com/turboeliasson/llm-humanoid-tests/blob/"
# A link target, optionally followed by a "title" or 'title'. Images are links too.
LINK = re.compile(r"""\]\(\s*(?P<target>[^\s)]+)(?:\s+(?:"(?P<t1>[^"]*)"|'(?P<t2>[^']*)'))?\s*\)""")
RANGE = re.compile(r"L(\d+)(?:-L(\d+))?")
# The same link with its text, which may end in the range as ":10" or ":10-12" (in or after backticks).
TEXT_LINK = re.compile(r"\[(?P<text>[^\[\]]*)" + LINK.pattern)
TEXT_RANGE = re.compile(r":(\d+)(?:-(\d+))?(?=`?\s*$)")


def docs() -> list[str]:
    """The files whose code links are checked: CONTRIBUTING.md, SECURITY.md and docs/*.md."""
    return sorted(["CONTRIBUTING.md", "SECURITY.md", *(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").glob("*.md"))])


def norm(text: str) -> str:
    return " ".join(text.split())


def blank_code_blocks(text: str) -> str:
    """Fenced code blocks hold commands and output, not links. Blank them and keep the line count."""
    return re.sub(r"^```.*?^```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S | re.M)


@lru_cache(maxsize=None)
def has_commit(commit: str) -> bool:
    return subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{commit}^{{commit}}"],
                          capture_output=True).returncode == 0


@lru_cache(maxsize=None)
def history_missing() -> bool:
    """True in a shallow clone or outside git, where a pinned commit may legitimately be absent."""
    p = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"], capture_output=True, text=True)
    return p.returncode != 0 or p.stdout.strip() == "true"


@lru_cache(maxsize=None)
def file_text(commit: str | None, path: str) -> str | None:
    """PATH (relative to the repo root) in the working tree, or at COMMIT. None if it does not exist there."""
    if commit is None:
        f = ROOT / path
        return f.read_text(errors="replace") if f.is_file() else None
    p = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{path}"], capture_output=True)
    return p.stdout.decode(errors="replace") if p.returncode == 0 else None


def parse(doc: str, lineno: int, target: str, title: str | None, text: str = "") -> dict | None:
    """One link as a dict, or None if it is not a link to a file in this repository that this check looks at."""
    if target.startswith(REPO_BLOB):
        commit, _, rest = target[len(REPO_BLOB):].partition("/")
        file, _, frag = rest.partition("#")
        return {"doc": doc, "line": lineno, "target": target, "title": title, "commit": commit, "file": file, "frag": frag,
                "text": text}
    if re.match(r"[a-z]+:", target) or target.startswith("#"):
        return None
    file, _, frag = target.partition("#")
    resolved = ((ROOT / doc).parent / file).resolve()
    if not resolved.is_relative_to(ROOT) or resolved.is_dir() or (title is None and not frag.startswith("L")):
        return None     # plain links to files, folders and headings: tests/test_readme_claims.py checks they exist
    return {"doc": doc, "line": lineno, "target": target, "title": title, "commit": None,
            "file": resolved.relative_to(ROOT).as_posix(), "frag": frag, "text": text}


def links(doc: str) -> list[dict]:
    out = []
    for lineno, line in enumerate(blank_code_blocks((ROOT / doc).read_text()).splitlines(), 1):
        for m in TEXT_LINK.finditer(line):
            title = m.group("t1") if m.group("t1") is not None else m.group("t2")
            link = parse(doc, lineno, m.group("target"), title, m.group("text"))
            if link:
                out.append(link)
    return out


def found_on(needle: str, lines: list[str]) -> list[int]:
    return [i for i, x in enumerate(lines, 1) if needle in norm(x)]


def problems(link: dict) -> list[str]:
    """What is wrong with one code link: [] if nothing, ["unchecked: ..."] if its commit is not in this clone."""
    where = f'{link["doc"]}:{link["line"]} {link["target"]}'
    commit, frag, title = link["commit"], link["frag"], link["title"]
    rng = RANGE.fullmatch(frag) if frag else None
    if commit is not None and commit not in PINNED:
        return [f"{where}: links to this repository's code must use a commit from PINNED in tools/doc_links.py, "
                f"not {commit!r} (a branch drifts)"]
    if frag and not rng:
        return [f"{where}: a code link may have a line range (#L10 or #L10-L12) and nothing else after #"]
    if rng and link["file"].endswith(".md"):
        return [f"{where}: no line ranges into Markdown files (GitHub renders them and ignores the anchor); quote the "
                f"text in the link title instead"]
    if commit is not None and not has_commit(commit):
        if history_missing():
            return [f"unchecked: {where}: commit {commit[:7]} is not in this clone (shallow or no git history)"]
        return [f"{where}: commit {commit} is not in this repository"]
    text = file_text(commit, link["file"])
    if text is None:
        return [f'{where}: {link["file"]} does not exist' + (f" at {commit[:7]}" if commit else "")]
    if title is None and not rng:
        return []           # a plain link to a file at a pinned commit: it exists, nothing more to check
    if not title or not norm(title):
        return [f'{where}: no title. Add the text the link is about, for example (... "def strict_record(")']
    needle, lines = norm(title), text.splitlines()
    if not rng:
        return [] if needle in norm(text) else [f"{where}: {needle!r} is not in {link['file']}"]
    a, b = int(rng.group(1)), int(rng.group(2) or rng.group(1))
    if not 1 <= a <= b <= len(lines):
        return [f"{where}: lines {a}-{b} are outside {link['file']} ({len(lines)} lines); "
                f"{needle!r} is on line(s) {found_on(needle, lines) or 'none'}"]
    if needle not in norm(lines[a - 1]):
        return [f"{where}: line {a} does not contain {needle!r}; it is on line(s) {found_on(needle, lines) or 'none'} now"]
    shown = TEXT_RANGE.search(link.get("text", ""))
    if shown and (int(shown.group(1)), int(shown.group(2) or shown.group(1))) != (a, b):
        return [f"{where}: the link text says {shown.group(0)!r} but the link goes to lines {a}-{b}"]
    return []


def check(paths: list[str] | None = None) -> tuple[list[str], list[str], int]:
    """(problems, unchecked, number of links) over PATHS (default: every checked doc)."""
    bad, unchecked, n = [], [], 0
    for doc in paths or docs():
        for link in links(doc):
            n += 1
            for p in problems(link):
                (unchecked if p.startswith("unchecked: ") else bad).append(p)
    return bad, unchecked, n


def fix(doc: str) -> list[str]:
    """Move relative line links in DOC whose title moved to exactly one other line. Returns what was moved."""
    path = ROOT / doc
    lines = path.read_text().splitlines(keepends=True)
    code = blank_code_blocks("".join(lines)).splitlines(keepends=True)
    moved = []
    for i, line in enumerate(lines):
        def move(m: re.Match) -> str:
            title = m.group("t1") if m.group("t1") is not None else m.group("t2")
            link = parse(doc, i + 1, m.group("target"), title, m.group("text"))
            rng = RANGE.fullmatch(link["frag"]) if link and link["frag"] else None
            if not link or link["commit"] is not None or not rng or not title or not problems(link):
                return m.group(0)
            text = file_text(None, link["file"])
            if text is None:
                return m.group(0)
            a, b = int(rng.group(1)), int(rng.group(2) or rng.group(1))
            hits = [a] if found_on(norm(title), text.splitlines()[a - 1:a]) else found_on(norm(title), text.splitlines())
            if len(hits) != 1:      # [a]: only the link text is out of date; otherwise the text must be on one line
                return m.group(0)
            new_frag = f"L{hits[0]}" + (f"-L{hits[0] + b - a}" if b != a else "")
            new_target = m.group("target").rsplit("#", 1)[0] + "#" + new_frag
            new_text = TEXT_RANGE.sub(f":{hits[0]}" + (f"-{hits[0] + b - a}" if b != a else ""), m.group("text"), count=1)
            moved.append(f"{doc}:{i + 1} {link['file']}#{link['frag']} -> #{new_frag}")
            whole = m.group(0)
            return "[" + new_text + whole[len(m.group("text")) + 1:].replace(m.group("target"), new_target, 1)
        if code[i].strip():
            lines[i] = TEXT_LINK.sub(move, line)
    if moved:
        path.write_text("".join(lines))
    return moved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fix", action="store_true", help="move line links whose text moved unambiguously, then check")
    a = ap.parse_args()
    if a.fix:
        for doc in docs():
            for line in fix(doc):
                print("moved", line)
    bad, unchecked, n = check()
    for p in bad + unchecked:
        print(p)
    print(f"{n} code links, {len(bad)} problems" + (f", {len(unchecked)} unchecked" if unchecked else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
