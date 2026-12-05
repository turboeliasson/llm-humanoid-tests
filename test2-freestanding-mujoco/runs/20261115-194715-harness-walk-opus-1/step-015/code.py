code = r'''
import numpy as np, math, pickle, json
import h2
from h2 import body, kin, robot
DT = h2.DT; SIDES = h2.SIDES
def _smooth(x):
    return x * x * (3 - 2 * x)
smooth = getattr(h2, "smooth", _smooth)
NOM = {"left": (0.104, 0.124), "right": (-0.104, -0.124)}   # lateral offset from walking line, natural toe-out yaw

def tune(hip_yaw_kd=40.0):
    robot.set_gains(kd={f"{s}_hip_yaw_joint": hip_yaw_kd for s in SIDES})

def soles():
    out = {}
    for sd in SIDES:
        p = kin.point(f"{sd}_sole"); R = kin.frame(f"{sd}_sole")
        out[sd] = (round(float(p[0]), 4), round(float(p[1]), 4), round(math.atan2(R[1, 0], R[0, 0]), 4))
    return out

LOG = []
def logger(b):
    o = b.obs
    yl = kin.frame("left_sole"); yr = kin.frame("right_sole"); c = kin.com()
    LOG.append(dict(t=o["time"], swing=b.swing, support=b.support, roll=o["imu"]["roll"], pitch=o["imu"]["pitch"],
                    fl=o["foot"]["left"]["force_N"], fr=o["foot"]["right"]["force_N"],
                    yawL=math.atan2(yl[1, 0], yl[0, 0]), yawR=math.atan2(yr[1, 0], yr[0, 0]),
                    pL=kin.point("left_sole")[:2].copy(), pR=kin.point("right_sole")[:2].copy(),
                    com=c[:2].copy(), comt=b.com_target.copy(), odo=dict(o["odometry"])))

def install_logger():
    if logger not in body.on_tick:
        body.on_tick.append(logger)

def save_log(fname):
    with open(fname, "wb") as f:
        pickle.dump(LOG, f)

def step(side, world, dyaw, lift=0.035, swing_s=2.4, hold=0.6, shift_s=3.0):
    b = body
    other = "right" if side == "left" else "left"
    b.shift(other, duration=shift_s)
    for _ in range(150):
        e = b.com_target - kin.com()[:2]
        if np.linalg.norm(e) < 0.004 and np.linalg.norm(b.com_v) < 0.01:
            break
        b.tick()
    load = b.obs["foot"][side]["force_N"]
    if load > 0.25 * kin.mass * 9.81:
        st = b.shift("both")
        return {"ok": False, "why": f"could not unload {side} ({load:.0f} N)", "status": st}
    kin.anchor, kin.anchor_pos = other, b.feet[other][0].copy()
    b.swing = side
    p0, y0 = b.feet[side]
    d = np.array([world[0], world[1], 0.0])
    n = int(swing_s / DT)
    touched = None
    for i in range(1, n + 1):
        s = i / n
        z = lift * math.sin(math.pi * min(1.0, s / 0.85)) if s < 0.85 else 0.0
        a = smooth(min(1.0, s / 0.8))
        b.feet[side] = (np.array([p0[0] + a * d[0], p0[1] + a * d[1], max(z, 0.0)]), y0 + a * dyaw)
        b.tick()
        if s > 0.5 and b.obs["foot"][side]["force_N"] > 40:
            touched = round(s, 3)
            break
    fp = kin.point(f"{side}_sole")
    b.swing = None
    for sd in SIDES:
        q, Rf = kin.point(f"{sd}_sole"), kin.frame(f"{sd}_sole")
        b.feet[sd] = (np.array([q[0], q[1], 0.0]), math.atan2(Rf[1, 0], Rf[0, 0]))
    kin.anchor_pos = b.feet[other][0].copy()
    b.ik.qpos[:] = kin.d.qpos
    p, _ = kin.pelvis_pose()
    b.pelvis_des[:2] = p[:2]
    b.wait(hold)
    b.pelvis_yaw = 0.5 * (b.feet["left"][1] + b.feet["right"][1])
    st = b.shift("both", duration=shift_s)
    return {"ok": st["upright"], "moved": [round(float(fp[0] - p0[0]), 3), round(float(fp[1] - p0[1]), 3)], "touched": touched, "status": st}

def plan(side, x_des, bias, heading=0.0, line_y=0.0):
    p0, y0 = body.feet[side]
    R = np.array([[math.cos(heading), -math.sin(heading)], [math.sin(heading), math.cos(heading)]])
    tgt = np.array([0.0, line_y]) + R @ np.array([0.0, NOM[side][0]])
    tgt[0] = x_des
    delta = tgt - p0[:2]
    cmd = delta - bias[side]
    cmd[0] = float(np.clip(cmd[0], -0.05, 0.12)); cmd[1] = float(np.clip(cmd[1], -0.04, 0.04))
    dyaw = float(np.clip(heading + NOM[side][1] - y0, -0.2, 0.2))
    return tgt, cmd, dyaw

def load_bias():
    try:
        return {k: np.array(v) for k, v in json.load(open("bias2.json")).items()}
    except Exception:
        return {"right": np.array([0.035, 0.010]), "left": np.array([0.013, -0.008])}

def save_bias(bias):
    json.dump({k: [float(x) for x in v] for k, v in bias.items()}, open("bias2.json", "w"))

def update_bias(bias, side, before, after, cmd):
    actual = np.array(after[side][:2]) - np.array(before[side][:2])
    bias[side] = np.clip(0.5 * bias[side] + 0.5 * (actual - cmd), [-0.01, -0.025], [0.07, 0.025])
    return actual

def seg_metrics(seg, side):
    other = "right" if side == "left" else "left"
    k = "fl" if side == "left" else "fr"
    roll = np.degrees([x["roll"] for x in seg]); pitch = np.degrees([x["pitch"] for x in seg])
    sw = [x for x in seg if x["swing"]]
    oy = [x["odo"]["yaw"] for x in sw] or [0]
    ys = "yaw" + other[0].upper()
    ends = [i for i in range(1, len(seg)) if not seg[i]["swing"] and seg[i - 1]["swing"]]
    post = seg[ends[0]:ends[0] + 75] if ends else []
    pk = "p" + side[0].upper()
    pp = np.array([x[pk] for x in post]) if post else np.zeros((1, 2))
    return dict(roll=[round(roll.min(), 1), round(roll.max(), 1)], pitch=[round(pitch.min(), 1), round(pitch.max(), 1)],
                swing_yaw_pp=round(max(oy) - min(oy), 3),
                stance_yaw_change=round(seg[-1][ys] - seg[0][ys], 3),
                post_load=[round(x[k]) for x in post[::8]],
                post_jitter_mm=np.round((pp.max(0) - pp.min(0)) * 1000, 1).tolist())
'''
open("mystep.py", "w").write(code)

from h2 import body, kin, robot
import numpy as np, math, json, importlib, sys
sys.path.insert(0, ".")
import mystep as ms
body.start()
ms.tune(40.0)
ms.install_logger()
body.settle()
bias = ms.load_bias()
print("start", ms.soles(), body.obs["odometry"], body.status()["upright"])
seq = [("right", 0.08), ("left", 0.0), ("right", 0.08), ("left", 0.0)]
try:
    for n, (side, ahead) in enumerate(seq):
        other = "right" if side == "left" else "left"
        x_des = body.feet[other][0][0] + ahead
        tgt, cmd, dyaw = ms.plan(side, x_des, bias)
        before = ms.soles(); i0 = len(ms.LOG)
        r = ms.step(side, cmd, dyaw)
        after = ms.soles()
        actual = ms.update_bias(bias, side, before, after, cmd)
        m = ms.seg_metrics(ms.LOG[i0:], side)
        width = after["left"][1] - after["right"][1]
        print(f"step {n} {side}: tgt={np.round(tgt,3).tolist()} cmd={np.round(cmd,3).tolist()} dyaw={dyaw:.3f} ok={r['ok']} touched={r.get('touched')} "
              f"actual={np.round(actual,3).tolist()} after={after} width={width:.3f} odo={body.obs['odometry']}")
        print("    metrics:", m, "comerr", r["status"]["com_error_mm"])
        ms.save_log("steplog3.pkl"); ms.save_bias(bias)
        yaw_err = max(abs(after["left"][2] - 0.124), abs(after["right"][2] + 0.124))
        if (not r["ok"]) or max(abs(np.array(m["roll"]))) > 4 or max(abs(np.array(m["pitch"]))) > 5 or yaw_err > 0.12 or not (0.17 < width < 0.25):
            print("STOP: criteria", r["status"]); break
finally:
    ms.save_log("steplog3.pkl"); ms.save_bias(bias)
body.settle()
print("final:", body.status(), body.obs["odometry"], ms.soles())

