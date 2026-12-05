"""Render a run's recorded motion to MP4 (two views side by side). Operator tool, runs on the pod.

    MUJOCO_GL=osmesa python plant/render_film.py /srv/out/RUN/traj.npz /srv/out/RUN/film.mp4 [cam_left cam_right]
Only robot time is recorded (physics is paused while the model thinks), so the film is the robot's motion end to end.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 640, 480, 25


def work(args):
    import mujoco
    path, idx, cams = args
    m = mujoco.MjModel.from_binary_path(str(ROOT / "model" / "scene.mjb"))
    d = mujoco.MjData(m)
    q = np.load(path)["qpos"]
    r = mujoco.Renderer(m, H, W)
    out = []
    for i in idx:
        d.qpos[:] = q[i]
        mujoco.mj_forward(m, d)
        row = []
        for c in cams:
            if c == "hand":                       # free camera following the right hand
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = d.site_xpos[m.site("right_hand_c").id]
                yaw = np.degrees(np.arctan2(d.xmat[m.body("pelvis").id].reshape(3, 3)[1, 0], d.xmat[m.body("pelvis").id].reshape(3, 3)[0, 0]))
                cam.distance, cam.azimuth, cam.elevation = 0.75, yaw + 120.0, -15.0
                r.update_scene(d, camera=cam)
            elif c == "close":                      # free camera on the table area in front of the robot
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [0.38, -0.10, 1.10]
                cam.distance, cam.azimuth, cam.elevation = 1.15, 150.0, -22.0
                r.update_scene(d, camera=cam)
            else:
                r.update_scene(d, camera=c)
            row.append(r.render().copy())
        out.append(np.hstack(row))
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--speed=")]
    speed = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--speed=")), 1))
    src, dst = args[0], args[1]
    cams = args[2:4] if len(args) >= 4 else ["overview", "close"]
    n = len(np.load(src)["t"])
    idx = list(range(0, n, 2 * speed))             # 50 Hz ticks -> 25 fps, times `speed`
    import imageio
    w = imageio.get_writer(dst, fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    with Pool(12) as p:
        for b in range(0, len(idx), 480):          # in batches, so a long run never sits in memory at once
            batch = idx[b:b + 480]
            step = max(1, (len(batch) + 11) // 12)
            parts = p.map(work, [(src, batch[k:k + step], cams) for k in range(0, len(batch), step)])
            for part in parts:
                for f in part:
                    w.append_data(f)
    w.close()
    print("film", dst, "frames", len(idx), "seconds", round(len(idx) / FPS, 1), "speed x", speed)
