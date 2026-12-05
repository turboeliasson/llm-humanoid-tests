src = r'''
import math, numpy as np
from h2 import body

def pose():
    o = body.obs["odometry"]; return np.array([o["x"], o["y"], o["yaw"]])

def wrap(a): return (a + math.pi) % (2*math.pi) - math.pi

def fine_to(x, y, yaw, tol=0.04, yaw_tol=0.08, timeout=40.0, x_max=None, verbose=True):
    """Holonomic closed-loop trim to a floor pose using measured walker model:
    v_f ~ cmd_f - 0.13, v_l ~ 0.65*cmd_l + 0.05, w ~ 0.53*cmd_w + 0.05 (while stepping)."""
    goal = np.array([x, y])
    body.stay_here(False)
    body.watch("walk", "small positioning steps on the floor; the robot stays upright and keeps any held object")
    try:
        for attempt in range(3):
            p = pose(); e = goal - p[:2]; ye = wrap(yaw - p[2])
            if np.linalg.norm(e) < tol + 0.015 and abs(ye) < yaw_tol + 0.03:
                break
            integ = np.zeros(3); good = 0
            t_end = body.obs["time"] + timeout
            while body.obs["time"] < t_end:
                p = pose(); e = goal - p[:2]; ye = wrap(yaw - p[2])
                c, s = math.cos(p[2]), math.sin(p[2])
                eb = np.array([c*e[0] + s*e[1], -s*e[0] + c*e[1]])
                if x_max is not None and p[0] > x_max:
                    eb[0] = min(eb[0], -0.05) if abs(p[2]) < 1.0 else eb[0]
                vf = float(np.clip(1.0*eb[0], -0.20, 0.20))
                vl = float(np.clip(1.0*eb[1], -0.12, 0.12))
                w = float(np.clip(1.2*ye, -0.30, 0.30))
                integ += 0.02 * np.array([0.25*eb[0], 0.25*eb[1], 0.3*ye])
                integ = np.clip(integ, -0.12, 0.12)
                cmd = np.array([vf + 0.13 + integ[0], (vl - 0.05)/0.65 + integ[1], (w - 0.05)/0.53 + integ[2]])
                cmd = np.clip(cmd, [-0.25, -0.35, -0.8], [0.40, 0.35, 0.8])
                cur = np.asarray(body.vel, float)
                body.vel = tuple(float(v) for v in cur + np.clip(cmd - cur, -0.03, 0.03))
                body.tick()
                if np.linalg.norm(e) < tol and abs(ye) < yaw_tol:
                    good += 1
                    if good >= 8: break
                else:
                    good = 0
            body.vel = (0.0, 0.0, 0.0)
            body.wait(0.8); body.settle()
            if verbose:
                p = pose(); print(f"fine_to attempt {attempt}: pose {np.round(p,3)} err {np.round(goal-p[:2],3)} yaw_err {wrap(yaw-p[2]):.3f}")
        body.unwatch()
    except Exception:
        body.vel = (0.0, 0.0, 0.0)
        raise
    p = pose(); e = goal - p[:2]
    return {"ok": bool(np.linalg.norm(e) < tol + 0.03 and abs(wrap(yaw - p[2])) < yaw_tol + 0.05), "pose": [round(float(v),3) for v in p], "error_m": round(float(np.linalg.norm(e)),3), "yaw_error": round(float(wrap(yaw-p[2])),3)}
'''
open("nav.py", "w").write(src)
import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import nav
body.start()
r = body.walk_to(-0.75, 0.0, yaw=0.0); print("coarse", r)
body.settle(); print(nav.pose())
r = nav.fine_to(-0.45, 0.0, 0.0, tol=0.06, yaw_tol=0.1); print("fine", r)
eyes.look(pitch=0.6); body.wait(0.3)
s = eyes.snap(); robot.show(s["rgb"], "approach")
print(eyes.find_cube(s))

