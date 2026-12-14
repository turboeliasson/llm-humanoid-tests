"""test1-arms-isaaclab/sim/bed.py: the cloth geometry and the duvet-cover measure, which is plain numpy.

cover_on_duvet() is the number behind the duvet result ("the cover still covered 97% of the duvet") and the
duvet referee in run_harness.py (pass below 10%). It is tested here on synthetic cloth with known answers.
"""
from __future__ import annotations

import numpy as np
import pytest
from _repo import module

bed = module("bed")


def cover_mesh():
    w, length = bed.COVER["size"]
    verts, faces = bed.sack_mesh(w, length, bed.COVER["res"], bed.COVER["gap"], bed.COVER["open"])
    return np.array(verts), faces


def duvet_particles():
    dx, dy, dz = bed.DUVET["size"]
    xs, ys = np.meshgrid(np.linspace(-dx / 2, dx / 2, 28), np.linspace(-dy / 2, dy / 2, 40) + bed.DUVET["y_shift"])
    return np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.012 + dz / 2)], axis=1)


def scene(cover_shift_y=0.0):
    cover, _ = cover_mesh()
    cover = cover + [0.0, cover_shift_y, 0.0]
    duvet = duvet_particles()
    q = np.concatenate([cover, duvet])
    return q, {"duvet_cover": (0, len(cover)), "duvet": (len(cover), len(q))}


@pytest.mark.parametrize("shift,covered", [(0.0, 1.0), (0.5, 0.75), (1.0, 0.5), (1.5, 0.25), (3.0, 0.0)])
def test_cover_on_duvet_measures_the_covered_length(shift, covered):
    """Pull the cover along the duvet's length: the measure falls with the covered fraction."""
    q, ranges = scene(shift)
    assert bed.cover_on_duvet(q, ranges) == pytest.approx(covered, abs=0.01)


def test_cover_on_duvet_needs_cloth_above_and_below():
    q, ranges = scene()
    a, b = ranges["duvet_cover"]
    flat = q.copy()
    flat[a:b, 2] = 0.0                       # the cover lies flat under the duvet: nothing above it
    assert bed.cover_on_duvet(flat, ranges) == 0.0
    lifted = q.copy()
    lifted[a:b, 2] += 1.0                    # the cover floats above the duvet: nothing below it
    assert bed.cover_on_duvet(lifted, ranges) == 0.0


def test_the_duvet_fits_its_cover_at_the_start():
    c = bed.clearances()
    assert c["duvet_m"] > 0 and c["pillow_m"] > 0


def test_bump_is_one_inside_zero_at_seams_and_open_at_the_mouth():
    w, length = bed.COVER["size"]
    assert bed.bump(0.0, 0.0, w, length, "-y") == pytest.approx(1.0)
    assert bed.bump(w / 2, 0.0, w, length, "-y") == 0.0                 # long side sewn
    assert bed.bump(0.0, length / 2, w, length, "-y") == 0.0            # head end sewn
    assert bed.bump(0.0, -length / 2, w, length, "-y") == pytest.approx(1.0)   # foot end open
    assert bed.bump(-w / 2, 0.0, w, length, "-x") == pytest.approx(1.0)
    assert bed.bump(w / 2, 0.0, w, length, "-x") == 0.0


def test_sack_mesh_shares_seam_vertices_and_indexes_valid_vertices():
    verts, faces = cover_mesh()
    pts, tris, nx, ny = bed.grid(*bed.COVER["size"], bed.COVER["res"])
    assert len(pts) == nx * ny and len(tris) == 6 * (nx - 1) * (ny - 1)
    assert len(faces) == 2 * len(tris)                                 # a bottom and a top layer
    assert 0 <= min(faces) and max(faces) < len(verts)
    assert len(pts) < len(verts) < 2 * len(pts)                        # seam vertices are shared by both layers
    assert verts[:, 2].min() == 0.0 and verts[:, 2].max() == pytest.approx(bed.COVER["gap"])


def test_landmarks_have_the_logged_layout():
    """truth_after.extent in the duvet runs has this shape: centre and bounding box per cloth, rounded to 1 mm."""
    q, ranges = scene()
    lm = bed.landmarks(q, ranges)
    assert set(lm) == {"duvet_cover", "duvet"}
    for entry in lm.values():
        assert set(entry) == {"center", "bbox_min", "bbox_max"}
        for v in entry.values():
            assert len(v) == 3 and all(round(x, 3) == x for x in v)
        assert all(lo <= c <= hi for lo, c, hi in zip(entry["bbox_min"], entry["center"], entry["bbox_max"]))
