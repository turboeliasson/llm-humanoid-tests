"""Every code link in the docs still points at the code its sentence is about (tools/doc_links.py).

A code link carries the text it is about as its Markdown link title, and the check finds that text on the first line
of the linked range, at the current code or at a pinned commit. tools/doc_links.py explains the scheme; run it with
--fix to move links whose code moved. Nothing here needs the network.
"""
from __future__ import annotations

import pytest
from _repo import ROOT, load_module

dl = load_module(ROOT / "tools" / "doc_links.py", "_bench_doc_links")


@pytest.mark.parametrize("doc", dl.docs())
def test_code_links_point_at_the_text_they_name(doc):
    bad, unchecked, _ = dl.check([doc])
    assert bad == []
    if unchecked:
        pytest.skip(f"{len(unchecked)} links into a pinned commit that this clone does not have (fetch the full history)")


def test_the_docs_cite_code_this_way():
    """There is something to check: line links into the current code, and links into the published runs' code."""
    every = [x for doc in dl.docs() for x in dl.links(doc)]
    assert len([x for x in every if x["commit"] is None and x["frag"]]) >= 100
    assert len([x for x in every if x["commit"] is not None]) >= 8
    assert {x["commit"] for x in every if x["commit"]} <= set(dl.PINNED)


# ---- the checker itself, on links that drift the way the docs' links did before it existed ----

def one(target: str, title: str | None, doc: str = "docs/methodology.md") -> list[str]:
    return dl.problems(dl.parse(doc, 1, target, title))


SETUPS = ROOT / "test2-freestanding-mujoco" / "plant" / "setups.py"


def test_the_checker_catches_moved_code_and_says_where_it_went():
    n = next(i for i, x in enumerate(SETUPS.read_text().splitlines(), 1) if x.startswith("ROBOT_TIME_S"))
    here = f"../test2-freestanding-mujoco/plant/setups.py#L{n}"
    assert one(here, "ROBOT_TIME_S = {") == []
    assert one(here.replace("/plant/", "/plant/../plant/"), "ROBOT_TIME_S = {") == []
    moved = one(f"../test2-freestanding-mujoco/plant/setups.py#L{n + 1}", "ROBOT_TIME_S = {")
    assert moved and f"line(s) [{n}] now" in moved[0]
    assert "no title" in one(here, None)[0]
    assert "outside" in one("../test2-freestanding-mujoco/plant/setups.py#L9000", "ROBOT_TIME_S")[0]
    assert "Markdown" in one("../test2-freestanding-mujoco/prompts/bare.md#L9", "180 seconds")[0]
    assert one("../test2-freestanding-mujoco/prompts/bare.md", "at most 180 seconds of robot time") == []
    assert "is not in" in one("../test2-freestanding-mujoco/prompts/bare.md", "at most 300 seconds of robot time")[0]
    assert "PINNED" in one(dl.REPO_BLOB + "main/test2-freestanding-mujoco/plant/server.py#L1", "x")[0]
    assert dl.parse("docs/methodology.md", 1, "run-format.md#test-2", None) is None      # a heading, not code


def test_fix_moves_a_link_to_the_one_line_its_text_is_on(tmp_path, monkeypatch):
    n = next(i for i, x in enumerate(SETUPS.read_text().splitlines(), 1) if x.startswith("ROBOT_TIME_S"))
    tmp_path = tmp_path.resolve()
    docs = tmp_path / "docs"
    docs.mkdir()
    (tmp_path / "test2-freestanding-mujoco" / "plant").mkdir(parents=True)
    (tmp_path / "test2-freestanding-mujoco" / "plant" / "setups.py").write_text(SETUPS.read_text())
    (docs / "x.md").write_text(f'See [`setups.py`](../test2-freestanding-mujoco/plant/setups.py#L{n + 3}-L{n + 5} '
                               f'"ROBOT_TIME_S = {{").\n\n```\n[not a link](../x.py#L1)\n```\n')
    monkeypatch.setattr(dl, "ROOT", tmp_path)
    dl.file_text.cache_clear()
    try:
        assert dl.fix("docs/x.md") == [f"docs/x.md:1 test2-freestanding-mujoco/plant/setups.py#L{n + 3}-L{n + 5} "
                                       f"-> #L{n}-L{n + 2}"]
        assert f"setups.py#L{n}-L{n + 2} " in (docs / "x.md").read_text()
        assert "[not a link](../x.py#L1)" in (docs / "x.md").read_text()
        assert dl.check(["docs/x.md"])[0] == []
    finally:
        dl.file_text.cache_clear()


def test_the_checker_reads_the_pinned_commit():
    commit = next(iter(dl.PINNED))
    if not dl.has_commit(commit):
        pytest.skip("the pinned commit is not in this clone")
    old = dl.file_text(commit, "test2-freestanding-mujoco/plant/server.py").splitlines()
    n = next(i for i, x in enumerate(old, 1) if "self.budget = float(" in x)
    blob = dl.REPO_BLOB + commit + "/test2-freestanding-mujoco/plant/"
    assert one(f"{blob}server.py#L{n}", "self.budget = float(") == []          # 0.1.0: one budget for every setup
    assert "does not exist" in one(f"{blob}setups.py", "ROBOT_TIME_S")[0]      # setups.py came later
