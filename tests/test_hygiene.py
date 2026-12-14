"""Nothing private in the tracked files: no home-directory paths, private keys, API keys or bearer tokens, and no
email addresses other than GitHub noreply ones. vendor/ (third-party robot files) is not scanned.

Hits that are already published sit in tests/hygiene_known_hits.txt, one "<kind> <path>" per line. Most are in run
logs, which must stay byte-identical, so they cannot simply be edited away. Any hit not in that list fails, an entry
that no longer matches fails too, and the known ones show up as one expected failure so they stay visible.
"""
from __future__ import annotations

import re
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest
from _repo import ROOT

TLDS = ("com|org|net|io|ai|dev|app|co|no|se|dk|fi|is|de|uk|us|eu|nz|au|ca|fr|nl|ch|be|at|es|it|pl|jp|cn|in|br|ru|"
        "edu|gov|me|info|biz|xyz|tech|cloud|email|sh|gg|so|to|tv|cc|ly")
# Each pattern starts with a fixed character so the scan over ~40 MB of logs stays fast. Word boundaries in front
# are checked by hand (BEFORE): a hit must not continue a longer word.
PATTERNS = {
    # home directories on macOS, Linux and Windows (also JSON-escaped), and paths that start with a tilde
    "home_path": re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+|\\+Users\\+[A-Za-z0-9._-]+|~[A-Za-z0-9._-]*/[A-Za-z0-9._-]"),
    "private_key": re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    "api_key": re.compile(r"sk-(?:ant-)?[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36}"
                          r"|github_pat_[A-Za-z0-9_]{22,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}"
                          r"|ya29\.[0-9A-Za-z_-]{20,}|rpa_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}"
                          r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    # matched on the lower-cased text (faster than re.IGNORECASE)
    "secret_assignment": re.compile(r"(?:api[_-]?key|secret|token|passw(?:or)?d)[\"']?\s*[:=]\s*[\"'][^\"'\s{}]{12,}[\"']"),
    "bearer_token": re.compile(r"[Bb]earer\s+[A-Za-z0-9._~+/=-]{20,}"),
    # the domain part of an address with a real-looking top-level domain, not followed by "(": in model-written
    # code, matrix products such as R@np.array( look like addresses otherwise
    "email": re.compile(r"@(?:[A-Za-z0-9-]+\.)+(?:" + TLDS + r")(?![A-Za-z0-9(_-])"),
}
BEFORE = {"home_path": re.compile(r"[\w.~-]"), "api_key": re.compile(r"[\w-]"), "secret_assignment": re.compile(r"[A-Za-z0-9]"),
          "bearer_token": re.compile(r"\w")}
LOCAL_PART = re.compile(r"[A-Za-z0-9._%+-]+$")
ALLOWED_EMAIL = re.compile(r"@users\.noreply\.github\.com$")
KNOWN_FILE = Path(__file__).with_name("hygiene_known_hits.txt")


def find(text: str) -> list[tuple[str, int, str]]:
    """(kind, line number, matched text) for every hit in one file's text."""
    out = []
    lower = text.lower()
    for kind, pattern in PATTERNS.items():
        if kind == "secret_assignment":
            matches = (pattern.finditer(lower) if len(lower) == len(text)
                       else re.compile(pattern.pattern, re.IGNORECASE).finditer(text))
        else:
            matches = pattern.finditer(text)
        for m in matches:
            start, hit = m.start(), text[m.start():m.end()]
            if kind == "home_path" and hit.startswith("\\"):
                start -= 2                                    # the drive letter in front of a Windows home path
                if start < 0 or not re.fullmatch(r"[A-Za-z]:", text[start:start + 2]):
                    continue
                hit = text[start:m.end()]
            elif kind == "email":
                local = LOCAL_PART.search(text, max(0, start - 64), start)
                if not local or ALLOWED_EMAIL.search(hit):
                    continue
                start, hit = local.start(), text[local.start():m.end()]
            if kind in BEFORE and start > 0 and BEFORE[kind].match(text, start - 1):
                continue
            out.append((kind, text.count("\n", 0, start) + 1, hit))
    return out


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in out.decode().split("\0") if p and "vendor" not in Path(p).parts]


@lru_cache(maxsize=1)
def scan() -> dict[tuple[str, str], list[int]]:
    hits: dict[tuple[str, str], list[int]] = {}
    for rel in tracked_files():
        data = (ROOT / rel).read_bytes()
        if b"\0" in data[:8192]:
            continue                      # binary: meshes, arrays, images, the ONNX policy
        for kind, line, _ in find(data.decode("utf-8", errors="replace")):
            hits.setdefault((kind, rel), []).append(line)
    return hits


def known() -> set[tuple[str, str]]:
    out = set()
    for line in KNOWN_FILE.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            kind, path = line.split(None, 1)
            assert kind in PATTERNS, kind
            out.add((kind, path))
    return out


def describe(keys) -> str:
    return "\n".join(f"{path}:{','.join(map(str, sorted(set(scan()[(kind, path)]))[:8]))}  {kind}"
                     for kind, path in sorted(keys, key=lambda k: (k[1], k[0])))


def test_no_new_private_strings():
    new = set(scan()) - known()
    assert not new, "private-looking strings in tracked files:\n" + describe(new)


def test_known_hits_list_is_current():
    stale = known() - set(scan())
    assert not stale, f"no longer found, remove from {KNOWN_FILE.name}: {sorted(stale)}"


def test_known_hits_are_still_published():
    if known():
        pytest.xfail(f"{len(known())} files with known hits are still published, see {KNOWN_FILE.name}")


# ---- the patterns themselves (samples are assembled at run time so this file stays clean) --------------------------

AT = "@"
HOME = "/Us" + "ers/"


@pytest.mark.parametrize("kind,sample", [
    ("home_path", f"open('{HOME}alice/projects/x.py')"),
    ("home_path", "cd /ho" + "me/bob/work"),
    ("home_path", "C:" + "\\" + "Users" + "\\" + "carol" + "\\" + "x"),
    ("home_path", "python " + "~" + "/projects/sim/run.py"),
    ("private_key", "-----BEGIN " + "OPENSSH PRIVATE KEY-----"),
    ("private_key", "-----BEGIN " + "RSA PRIVATE KEY-----"),
    ("api_key", "key = 'sk-" + "ant-api03-" + "a" * 30 + "'"),
    ("api_key", "AK" + "IA" + "ABCDEFGHIJKLMNOP"),
    ("api_key", "gh" + "p_" + "x" * 36),
    ("api_key", "rp" + "a_" + "Z" * 24),
    ("secret_assignment", "TYPESAFE_API" + "_KEY = 'q8f7d6s5a4z3x2c1'"),
    ("bearer_token", "Authorization: Bear" + "er abcdefghijklmnopqrstuvwxyz123456"),
    ("email", "mail me at alice" + AT + "example.com today"),
])
def test_patterns_catch(kind, sample):
    assert kind in {k for k, _, _ in find(sample)}, sample


@pytest.mark.parametrize("sample", [
    "J = R" + AT + "np.array([1, 0, 0])",              # matrix product in model-written code
    "step = J.T" + AT + "np.linalg.solve(A, e)",
    "123+turboeliasson" + AT + "users.noreply.github.com",
    'headers={"Authorization": f"Bear' + 'er {token}"}',
    'key = os.environ.get("TYPESAFE_API' + '_KEY")',
    "tunnel to 127.0.0.1:18765, viewer http://localhost:8080",
    "x = ~mask / 2",
    "see https://example.com" + HOME + "list",
    "/root/.cache and /srv/work/llm-robot-bench",
])
def test_patterns_ignore(sample):
    assert find(sample) == [], sample
