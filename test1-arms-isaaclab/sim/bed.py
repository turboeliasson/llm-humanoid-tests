"""Norwegian bed scene: continental bed 90x200, duvet 135x195 inside a 140x200 duvet cover (open at
the foot end), pillow inside a 50x70 pillowcase (open at the short end facing the robot).

Cloth is simulated with Newton VBD. The meshes are generated here and added to the Newton model
through Isaac Lab's builder hook. Sizes follow what Norwegian retailers sell: duvet covers mostly
140x200 (140x220 long), pillowcases 50x70, duvets up to about 5 cm smaller than the cover.
"""

from __future__ import annotations

import numpy as np

# World frame: +x away from the robot across the bed, +y toward the head end, +z up.
BED = {"size": (0.90, 2.00), "mattress_top_z": 0.60, "near_edge_x": -0.22, "mattress_thickness": 0.22}
BED_CX = BED["near_edge_x"] + BED["size"][0] / 2
# Covers carry the Norwegian flag (22:16, red field, white-bordered blue Nordic cross), coloured per triangle.
COVER = {"size": (1.40, 2.00), "open": "-y", "res": 0.05, "gap": 0.10, "density": 0.13}
# The duvet and the pillow are soft volumes with real thickness: about 4 cm / 1.2 kg and 12 cm.
DUVET = {"size": (1.35, 1.95, 0.04), "cells": (18, 26, 2), "density": 11.4, "k": 800.0, "y_shift": -0.015,
         "color": (0.96, 0.96, 0.94)}
CASE = {"size": (0.70, 0.50), "open": "-x", "res": 0.02, "gap": 0.20, "density": 0.13}
PILLOW = {"size": (0.58, 0.42, 0.12), "x_shift": -0.04, "cells": (12, 8, 3), "density": 45.0, "k": 1500.0,
          "color": (0.97, 0.97, 0.95)}
FLAG_RED, FLAG_WHITE, FLAG_BLUE = (0.729, 0.047, 0.184), (1.0, 1.0, 1.0), (0.0, 0.125, 0.357)
COVER_CENTER = (BED_CX, -0.10)
CASE_CENTER = (BED_CX, 0.72)
RADIUS = 0.006
WITH_PILLOW = True  # the server turns this off for the duvet-cover tasks (speed)
SEAM_EXP = 64


def grid(w: float, l: float, res: float):
    nx, ny = max(2, round(w / res) + 1), max(2, round(l / res) + 1)
    xs, ys = np.linspace(-w / 2, w / 2, nx), np.linspace(-l / 2, l / 2, ny)
    pts = [(float(x), float(y)) for y in ys for x in xs]
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i, (j + 1) * nx + i + 1
            tris += [a, b, d, a, d, c]
    return pts, tris, nx, ny


def bump(x: float, y: float, w: float, l: float, open_side: str) -> float:
    """1 inside a sack, falling to 0 at the sewn edges and staying open on ``open_side``."""
    u, v = 2 * x / w, 2 * y / l  # -1..1
    def seam(t):
        return max(0.0, 1.0 - abs(t) ** SEAM_EXP)
    def half(t, open_neg):  # sewn on one end only: open end stays 1
        s = (t + 1) / 2 if open_neg else (1 - t) / 2  # 0 at open end .. 1 at sewn end
        return max(0.0, 1.0 - s ** SEAM_EXP)
    if open_side in ("-y", "+y"):
        return seam(u) * half(v, open_side == "-y")
    return seam(v) * half(u, open_side == "-x")


def sack_mesh(w: float, l: float, res: float, gap: float, open_side: str):
    """Bottom layer flat at z=0, top layer lifted by ``gap * bump``; seams share vertices."""
    pts, tris, nx, ny = grid(w, l, res)
    verts = [(x, y, 0.0) for x, y in pts]
    top_index = {}
    for k, (x, y) in enumerate(pts):
        b = bump(x, y, w, l, open_side)
        if b < 1e-6:  # sewn seam: one vertex for both layers
            top_index[k] = k
        else:
            top_index[k] = len(verts)
            verts.append((x, y, gap * b))
    faces = []
    for t in range(0, len(tris), 3):
        a, b2, c = tris[t:t + 3]
        faces += [a, c, b2]  # bottom layer faces down
        faces += [top_index[a], top_index[b2], top_index[c]]
    return verts, faces


def flag_color(u: float, v: float):
    """Norwegian flag at (u along the length from the hoist, v across), both 0..1; proportions 22:16."""
    x, y = u * 22.0, v * 16.0
    def band(t, a):  # a = start of the white band for this axis
        if a + 1 <= t < a + 3:
            return 2  # blue
        return 1 if a <= t < a + 4 else 0  # white or red
    b = max(band(x, 6.0), band(y, 6.0))
    return (FLAG_RED, FLAG_WHITE, FLAG_BLUE)[b]


def flag_colors(verts, faces, w: float, l: float, length_axis: str, hoist_neg: bool = True):
    """Per-triangle flag colours for a sheet of w (x) by l (y) centred on the origin."""
    out = []
    for t in range(0, len(faces), 3):
        cx = sum(verts[i][0] for i in faces[t:t + 3]) / 3
        cy = sum(verts[i][1] for i in faces[t:t + 3]) / 3
        if length_axis == "y":
            u, v = (cy + l / 2) / l, (cx + w / 2) / w
        else:
            u, v = (cx + w / 2) / w, (cy + l / 2) / l
        out.append(flag_color(u if hoist_neg else 1 - u, v))
    return out


def add_bedding(builder, world_pos, ranges: dict) -> None:
    """Builder hook body: add duvet cover, duvet, pillowcase and pillow; record particle ranges."""
    import warp as wp  # noqa: PLC0415

    top = BED["mattress_top_z"] + RADIUS + 0.002
    wx, wy, wz = (float(v) for v in world_pos)

    def cloth(name, verts, faces, pos, density, color, edge_ke=1.0e-2):
        color = [wp.vec3(*c) for c in color] if isinstance(color, list) else color
        start = builder.particle_count
        builder.add_cloth_mesh(pos=wp.vec3(wx + pos[0], wy + pos[1], wz + pos[2]), rot=wp.quat_identity(), scale=1.0,
                               vel=wp.vec3(0.0, 0.0, 0.0), vertices=[wp.vec3(*v) for v in verts], indices=faces,
                               density=density, particle_radius=RADIUS, color=color, label=name,
                               tri_ke=1.0e4, tri_ka=1.0e4, tri_kd=1.0e-2, edge_ke=edge_ke, edge_kd=1.0e-2)
        ranges[name] = (start, builder.particle_count)

    w, l = COVER["size"]
    cv, cf = sack_mesh(w, l, COVER["res"], COVER["gap"], COVER["open"])
    cloth("duvet_cover", cv, cf, (COVER_CENTER[0], COVER_CENTER[1], top), COVER["density"],
          flag_colors(cv, cf, w, l, "y", hoist_neg=True))
    dx, dy, dz = DUVET["size"]
    nx, ny, nz = DUVET["cells"]
    start = builder.particle_count
    builder.add_soft_grid(pos=wp.vec3(wx + COVER_CENTER[0] - dx / 2, wy + COVER_CENTER[1] + DUVET["y_shift"] - dy / 2,
                                      wz + top + 0.012),
                          rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=nx, dim_y=ny, dim_z=nz,
                          cell_x=dx / nx, cell_y=dy / ny, cell_z=dz / nz, density=DUVET["density"],
                          k_mu=DUVET["k"], k_lambda=DUVET["k"], k_damp=1.0e-1, particle_radius=RADIUS,
                          color=DUVET["color"], label="duvet")
    ranges["duvet"] = (start, builder.particle_count)
    if not WITH_PILLOW:
        return
    cw, cl = CASE["size"]
    pv, pf = sack_mesh(cw, cl, CASE["res"], CASE["gap"], CASE["open"])
    cloth("pillowcase", pv, pf, (CASE_CENTER[0], CASE_CENTER[1], top), CASE["density"],
          flag_colors(pv, pf, cw, cl, "x", hoist_neg=True))
    sx, sy, sz = PILLOW["size"]
    nx, ny, nz = PILLOW["cells"]
    start = builder.particle_count
    builder.add_soft_grid(pos=wp.vec3(wx + CASE_CENTER[0] - sx / 2 + PILLOW["x_shift"], wy + CASE_CENTER[1] - sy / 2, wz + top + 0.015),
                          rot=wp.quat_identity(), vel=wp.vec3(0.0, 0.0, 0.0), dim_x=nx, dim_y=ny, dim_z=nz,
                          cell_x=sx / nx, cell_y=sy / ny, cell_z=sz / nz, density=PILLOW["density"],
                          k_mu=PILLOW["k"], k_lambda=PILLOW["k"], k_damp=1.0e-2, particle_radius=RADIUS,
                          color=PILLOW["color"], label="pillow")
    ranges["pillow"] = (start, builder.particle_count)


def landmarks(q: np.ndarray, ranges: dict) -> dict:
    """Cloth landmarks a vision system could report (centre and bounding box), in world metres."""
    out = {}
    for name, (a, b) in ranges.items():
        p = q[a:b]
        out[name] = {"center": [round(float(v), 3) for v in p.mean(axis=0)],
                     "bbox_min": [round(float(v), 3) for v in p.min(axis=0)],
                     "bbox_max": [round(float(v), 3) for v in p.max(axis=0)]}
    return out


def clearances() -> dict:
    """Smallest starting gap (m) between each filling's top corners/edges and its cover's top layer."""
    w, l = COVER["size"]
    dx, dy, dz = DUVET["size"]
    duvet = min(COVER["gap"] * bump(x, y, w, l, COVER["open"]) - (0.012 + dz)
                for x in np.linspace(-dx / 2, dx / 2, 28) for y in np.linspace(-dy / 2, dy / 2, 40) + DUVET["y_shift"])
    cw, cl = CASE["size"]
    sx, sy, sz = PILLOW["size"]
    pillow = min(CASE["gap"] * bump(x, y, cw, cl, CASE["open"]) - (0.015 + sz)
                 for x in np.linspace(-sx / 2, sx / 2, 13) + PILLOW["x_shift"] for y in np.linspace(-sy / 2, sy / 2, 9))
    return {"duvet_m": round(float(duvet), 4), "pillow_m": round(float(pillow), 4)}


if __name__ == "__main__":  # quick mesh sanity check, no simulator needed
    print("clearance above fillings:", clearances(), "particle radius", RADIUS)
    for name, (w, l, r, g, o) in {"cover": (*COVER["size"], COVER["res"], COVER["gap"], COVER["open"]),
                                  "case": (*CASE["size"], CASE["res"], CASE["gap"], CASE["open"])}.items():
        v, f = sack_mesh(w, l, r, g, o)
        v = np.array(v)
        print(name, "verts", len(v), "tris", len(f) // 3, "max gap", round(v[:, 2].max(), 3))


def pick_landmarks(q0: np.ndarray, ranges: dict) -> dict:
    """Choose tracked particles from the starting layout: cover corners and opening edges, duvet corners.

    Names use the world frame: the foot end is -y, the head end +y; "xneg"/"xpos" are the two long sides.
    """
    lm = {}
    a, b = ranges["duvet_cover"]
    p = q0[a:b]
    ymin, ymax, xmin, xmax = p[:, 1].min(), p[:, 1].max(), p[:, 0].min(), p[:, 0].max()
    def nearest(target, mask=None):
        d = np.linalg.norm(p[:, :2] - np.array(target), axis=1)
        if mask is not None:
            d = np.where(mask, d, np.inf)
        return int(a + np.argmin(d))
    lm["cover_corner_foot_xneg"] = nearest((xmin, ymin))
    lm["cover_corner_foot_xpos"] = nearest((xmax, ymin))
    lm["cover_corner_head_xneg"] = nearest((xmin, ymax))
    lm["cover_corner_head_xpos"] = nearest((xmax, ymax))
    edge = np.abs(p[:, 1] - ymin) < 0.01
    zmid = np.median(p[edge, 2])
    for k, fx in enumerate(np.linspace(0.15, 0.85, 5)):
        x = xmin + fx * (xmax - xmin)
        lm[f"cover_opening_top_{k}"] = nearest((x, ymin), edge & (p[:, 2] > zmid))
        lm[f"cover_opening_bottom_{k}"] = nearest((x, ymin), edge & (p[:, 2] <= zmid))
    a, b = ranges["duvet"]
    d = q0[a:b]
    top = d[:, 2] > d[:, 2].max() - 1e-3
    for name, (sx, sy) in {"foot_xneg": (0, 0), "foot_xpos": (1, 0), "head_xneg": (0, 1), "head_xpos": (1, 1)}.items():
        tx = d[:, 0].max() if sx else d[:, 0].min()
        ty = d[:, 1].max() if sy else d[:, 1].min()
        dist = np.where(top, np.hypot(d[:, 0] - tx, d[:, 1] - ty), np.inf)
        lm[f"duvet_corner_{name}"] = int(a + np.argmin(dist))
    return lm


def landmark_points(q: np.ndarray, lm: dict, rng=None, noise: float = 0.0) -> dict:
    out = {}
    for name, i in lm.items():
        v = q[i] + (rng.normal(0.0, noise, 3) if rng is not None and noise else 0.0)
        out[name] = [round(float(x), 3) for x in v]
    return out


def cover_on_duvet(q: np.ndarray, ranges: dict) -> float:
    """Fraction of the duvet's length still covered by the duvet cover (1 = fully on, 0 = fully off).

    Counts duvet particles that have cover cloth both above and below them within 4 cm sideways.
    """
    a, b = ranges["duvet"]
    d = q[a:b][::3]
    c0, c1 = ranges["duvet_cover"]
    c = q[c0:c1]
    inside = 0
    for x, y, z in d:
        near = c[(np.abs(c[:, 0] - x) < 0.04) & (np.abs(c[:, 1] - y) < 0.04)]
        if len(near) and (near[:, 2] > z).any() and (near[:, 2] < z).any():
            inside += 1
    return round(inside / max(1, len(d)), 3)
