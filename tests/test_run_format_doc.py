"""The scripts in docs/run-format.md still print the output that page shows.

Each fenced python block there that is followed by a fenced text block is run from the repository root, and its
output must equal the text block. They read only run.json files.
"""
from __future__ import annotations

import contextlib
import io
import os
import re

import pytest
from _repo import ROOT

DOC = ROOT / "docs" / "run-format.md"
BLOCKS = re.findall(r"```(python|text)\n(.*?)```", DOC.read_text(), flags=re.S)
PAIRS = [(BLOCKS[i][1], BLOCKS[i + 1][1]) for i in range(len(BLOCKS) - 1)
         if BLOCKS[i][0] == "python" and BLOCKS[i + 1][0] == "text"]


def test_there_are_scripts_with_output():
    assert len(PAIRS) >= 2


@pytest.mark.parametrize("code,expected", PAIRS, ids=[f"script-{i + 1}" for i in range(len(PAIRS))])
def test_script_prints_what_the_page_shows(code, expected, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, str(DOC), "exec"), {"__name__": "__run_format_doc__"})
    assert out.getvalue() == expected
    assert os.getcwd() == str(ROOT)
