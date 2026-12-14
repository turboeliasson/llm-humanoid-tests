"""The precomputed pinch tables of the two test 2 harnesses (harness/pinch_table.json, harness2/pinch_table.json).

Hand.pinch_shape() in harness*/h2.py interpolates these tables linearly between whole-millimetre widths. h2.py loads
MuJoCo when imported, so the function itself is not run here; these tests check the data it relies on.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from _repo import TEST2

TABLES = [TEST2 / "harness" / "pinch_table.json", TEST2 / "harness2" / "pinch_table.json"]
KINEMATICS = json.loads((TEST2 / "model" / "kinematics.json").read_text())
RANGE = {link["joint"]["name"]: link["joint"]["range_rad"] for link in KINEMATICS["links"] if "joint" in link}
PREFIX = {"right": "rh_right_", "left": "lh_left_"}
SHORT = ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP", "index_MCP_FE", "index_MCP_AA",
         "index_PIP", "index_DIP", "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP"]


def load(path):
    return json.loads(path.read_text())


def shapes(side_table):
    widths = sorted(int(k) for k in side_table["table"])
    return widths, np.array([side_table["table"][str(w)] for w in widths])


ids = {"ids": lambda p: p.parent.name}


@pytest.mark.parametrize("path", TABLES, **ids)
def test_layout(path):
    t = load(path)
    assert set(t) == {"left", "right"}
    for side, st in t.items():
        assert set(st) == {"u", "mid", "t", "joints", "table"}
        assert st["joints"] == [PREFIX[side] + j for j in SHORT], side      # thumb against index and middle
        widths, rows = shapes(st)
        assert widths == list(range(4, 92, 2)), side                         # 4..90 mm in 2 mm steps
        assert rows.shape == (len(widths), len(st["joints"]))
        assert all(k == str(int(k)) for k in st["table"])                     # whole millimetres, as pinch_shape assumes


@pytest.mark.parametrize("path", TABLES, **ids)
def test_every_angle_is_inside_the_joint_range(path):
    for side, st in load(path).items():
        _, rows = shapes(st)
        lo = np.array([RANGE[j][0] for j in st["joints"]])
        hi = np.array([RANGE[j][1] for j in st["joints"]])
        assert (rows >= lo - 1e-9).all() and (rows <= hi + 1e-9).all(), side


@pytest.mark.parametrize("path", TABLES, **ids)
def test_neighbouring_widths_have_close_shapes(path):
    """Linear interpolation between neighbours only makes sense if the table has no jumps."""
    for side, st in load(path).items():
        _, rows = shapes(st)
        assert np.abs(np.diff(rows, axis=0)).max() < 0.25, side


@pytest.mark.parametrize("path", TABLES, **ids)
def test_pinch_frame_and_handedness(path):
    """u and t are unit vectors at right angles. _pinch_table() turns them into a sign, +1 for the right hand and
    -1 for the left, which decides on which side of the pinch axis the index and middle pads go."""
    t = load(path)
    for side, sign in (("right", 1.0), ("left", -1.0)):
        u, tt = np.array(t[side]["u"]), np.array(t[side]["t"])
        assert np.linalg.norm(u) == pytest.approx(1.0) and np.linalg.norm(tt) == pytest.approx(1.0)
        assert u @ tt == pytest.approx(0.0, abs=1e-12)
        assert (1.0 if np.cross(tt, u)[0] > 0 else -1.0) == sign


@pytest.mark.parametrize("path", TABLES, **ids)
def test_left_hand_mirrors_the_right(path):
    t = load(path)
    mirror = np.array([1.0, -1.0, 1.0])
    for key in ("u", "t", "mid"):
        assert np.allclose(np.array(t["left"][key]), np.array(t["right"][key]) * mirror), key
    _, right = shapes(t["right"])
    _, left = shapes(t["left"])
    assert np.abs(left - right).max() < 0.025    # solved separately per hand, so equal only to about 1 degree
