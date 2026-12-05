from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2, math, h2
body.start()
def wrap(a): return (a + math.pi) % (2*math.pi) - math.pi
def pose():
    o = body.obs["odometry"]; return np.array([o["x"], o["y"]], float), o["yaw"]
def cmd_to(cmd):
    cur = np.asarray(body.vel, float)
    body.vel = tuple(float(x) for x in cur + np.clip(np.asarray(cmd, float) - cur, -0.03, 0.03))
    body.tick()
def halt():
    body.vel = (0.0, 0.0, 0.0); body.wait(0.8); body.settle()
CUBE = np.array([0.4395, -0.0936, 1.0503]); CYAW = -0.520
T = np.array([-0.06, 0.03])

def back_up(x_to=-0.80, max_s=9.0):
    body.watch("walk", "walking slowly straight backward away from the table; the robot stays upright and touches nothing")
    try:
        for k in range(int(max_s*50)):
            p, yaw = pose()
            if p[0] < x_to: break
            cmd_to([-0.25, 0.0, 0.0])
    except h2.Stopped as s_: print("Jev stopped:", s_.p, s_.facts)
    body.unwatch(); halt()

def pursue(T, x_stop):
    p0, _ = pose(); u0 = (T - p0)/np.linalg.norm(T - p0); hist = []; k = 0
    body.watch("walk", "walking slowly toward the table and stopping about 0.36 m short of its edge; the robot stays upright and touches nothing")
    try:
        for k in range(int(20*50)):
            p, yaw = pose(); e = T - p; dist = float(np.linalg.norm(e)); a = float(e @ u0)
            if dist < 0.04 or a < 0.05 or p[0] > x_stop: break
            hist.append(p.copy())
            if len(hist) > 50: hist.pop(0)
            d = hist[-1] - hist[0]
            course = math.atan2(d[1], d[0]) if (len(hist) >= 25 and np.linalg.norm(d) > 0.06) else yaw
            ce = wrap(math.atan2(e[1], e[0]) - course)
            wz = float(np.clip(1.6*ce, -0.8, 0.6)) if dist > 0.20 else 0.0
            cmd_to([0.25, 0.0, wz])
            if k % 50 == 49: print("   %.0fs p (%.3f, %.3f) yaw %.3f course %.3f dist %.3f wz %.2f" % ((k+1)/50, p[0], p[1], yaw, course, dist, wz))
    except h2.Stopped as s_: print("Jev stopped:", s_.p, s_.facts)
    body.unwatch(); halt()

def measure(sn):
    cc = eyes.find_cube(sn)
    if cc is None: return None
    rgb = np.asarray(sn["rgb"]).astype(int); P = np.asarray(sn["points"])
    m = (rgb[...,0]>150)&(rgb[...,1]>60)&(rgb[...,1]<190)&(rgb[...,2]<90)
    pts = P[m]; top = pts[np.abs(pts[:,2]-cc["top_z"])<0.006]
    if len(top) < 100: return None
    rect = cv2.minAreaRect(top[:,:2].astype(np.float32))
    box = cv2.boxPoints(rect); e = box[1]-box[0]; ang = np.arctan2(e[1],e[0])
    return {"xy": [float(rect[0][0]), float(rect[0][1])], "yaw": float((ang + np.pi/4) % (np.pi/2) - np.pi/4), "top_z": float(cc["top_z"]), "n": len(top)}

def ik_options(ctr, cyaw):
    p, yaw = pose(); fw = np.array([math.cos(yaw), math.sin(yaw), 0.0]); out = []
    for side in ("right", "left"):
        hh = hand[side]
        for gy in (cyaw, cyaw + math.pi/2, cyaw - math.pi/2):
            if abs(wrap(gy - yaw)) > 0.75: continue
            worst = 0.0
            for extra in (0.0, 0.03):
                for dz, w in ((0.10, 0.09), (0.0, 0.05), (0.12, 0.05)):
                    worst = max(worst, hh.grasp_ik(ctr + extra*fw + [0, 0, dz], gy, w, hh.LAT)[1])
            out.append((round(worst*1000, 1), side, round(gy, 3), round(wrap(gy - yaw), 2)))
    return sorted(out)

body.move({"waist_pitch_joint": 0.0}, 1.5); body.settle()
print("turn to 0:", body.turn_to(0.0, tol=0.12)); body.settle()
print("pose", pose())
good = None
for attempt in range(3):
    back_up(); print("backed up: pose", pose())
    pursue(T, x_stop=-0.11); p, yaw = pose(); print("approach %d: pose" % attempt, p, yaw, "touch", body.status()["touch"])
    if p[0] > -0.03:
        print("too close to the table; backing off"); continue
    if p[0] < -0.20 or abs(p[1] - T[1]) > 0.25:
        print("too far off; retry"); continue
    body.move({"waist_pitch_joint": 0.20}, 2.0); body.settle()
    eyes.look(yaw=0.0, pitch=0.75); body.wait(0.4)
    sn = eyes.snap(); m = measure(sn)
    if m is None:
        eyes.look_at([float(CUBE[0]), float(CUBE[1]), 1.03]); body.wait(0.4); sn = eyes.snap(); m = measure(sn)
    print("cube:", m)
    ctr = np.array([m["xy"][0], m["xy"][1], m["top_z"] - 0.024]) if m else np.array([CUBE[0], CUBE[1], CUBE[2] - 0.024])
    opts = ik_options(ctr, m["yaw"] if m else CYAW); print("IK options (worst err mm, hand, grasp yaw, rel yaw):", opts)
    if opts and opts[0][0] < 3.0:
        good = opts[0]; robot.show(sn["rgb"], "stance_ok"); break
    robot.show(sn["rgb"], "stance_try%d" % attempt)
    body.move({"waist_pitch_joint": 0.0}, 1.5); body.settle()
print("RESULT good:", good, "pose", pose())
print(body.status())
print("tips right", kin.point("right_middle_tip"), "left", kin.point("left_middle_tip"))
