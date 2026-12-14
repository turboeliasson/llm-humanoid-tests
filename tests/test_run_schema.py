"""Every published run.json matches the JSON Schema for its test (schemas/run-test1.schema.json, run-test2)."""
from __future__ import annotations

import json

import pytest
from _repo import RUN_DIRS1, RUN_DIRS2, SCHEMAS, load_run
from jsonschema import Draft202012Validator


def validator(name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMAS / name).read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


V1 = validator("run-test1.schema.json")
V2 = validator("run-test2.schema.json")


def errors(v: Draft202012Validator, data: dict) -> list[str]:
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message[:300]}"
            for e in sorted(v.iter_errors(data), key=lambda e: list(map(str, e.absolute_path)))]


@pytest.mark.parametrize("run_dir", RUN_DIRS1, ids=lambda p: p.name)
def test_test1_run_matches_schema(run_dir):
    assert errors(V1, load_run(run_dir)) == []


@pytest.mark.parametrize("run_dir", RUN_DIRS2, ids=lambda p: p.name)
def test_test2_run_matches_schema(run_dir):
    assert errors(V2, load_run(run_dir)) == []


def test_there_are_runs():
    assert len(RUN_DIRS1) == 15 and len(RUN_DIRS2) == 18


def test_schemas_reject_obvious_damage():
    """The schemas are strict enough to notice a typo'd field, a missing verdict or a wrong type."""
    run = json.loads(json.dumps(load_run(RUN_DIRS2[0])))
    assert errors(V2, run) == []
    bad = dict(run, sucess=True)
    assert errors(V2, bad)
    bad = {k: v for k, v in run.items() if k != "referee"}
    assert errors(V2, bad)
    bad = dict(run, referee=dict(run["referee"], success="yes"))
    assert errors(V2, bad)
    run1 = json.loads(json.dumps(load_run(RUN_DIRS1[0])))
    assert errors(V1, run1) == []
    bad = dict(run1, steps=[dict(run1["steps"][0], status="finished")])
    assert errors(V1, bad)
    done = {k: v for k, v in run1["steps"][0].items() if k != "output"}
    assert errors(V1, dict(run1, steps=[done]))


def test_schema_keeps_finished_and_cancelled_runs_apart():
    """A finished run must have its verdict and end time; a cancelled run (interrupted Codex session, NOTE.md) has
    neither, and only its cut-off call may be cancelled."""
    finished = json.loads(json.dumps(next(load_run(d) for d in RUN_DIRS2 if load_run(d)["model"].startswith("gpt-"))))
    cancelled = json.loads(json.dumps(next(load_run(d) for d in RUN_DIRS2 if load_run(d)["status"] == "cancelled")))
    assert errors(V2, finished) == [] and errors(V2, cancelled) == []
    assert errors(V2, {k: v for k, v in finished.items() if k != "finished"})
    assert errors(V2, dict(finished, status="cancelled"))                           # cancelled with a referee
    assert errors(V2, dict(cancelled, status="complete"))                           # complete without a referee
    cut = cancelled["steps"][-1]
    done = cancelled["steps"][0]
    assert errors(V2, dict(cancelled, steps=[*cancelled["steps"][:-1], dict(cut, truth_after=done["truth_after"])]))
    assert errors(V2, dict(cancelled, steps=[*cancelled["steps"][:-1], dict(cut, status="done")]))
