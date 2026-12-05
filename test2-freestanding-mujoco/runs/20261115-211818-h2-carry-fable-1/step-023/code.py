from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2, math, h2
body.start()
h = hand["right"]
def wrap(a): return (a + math.pi) % (2*math.pi) - math.pi
def pose():
    o = body.obs["odometry"]; return np.array([o["x"], o["y"]], float), o["yaw"]
CUBE = np.array([0.4395, -0.0936]); CYAW = -0.520
PSI = -0.08
f = np.array([math.cos(PSI), math.sin(PSI)]); l = np.array([-math.sin(PSI), math.cos(PSI)])
S = CUBE - 0.515*f + 0.20*l
p, yaw = pose(); print("start", p, yaw, "along %.3f ct %.3f" % (float((S-p)@f), float((p-S)@l)))

def final_leg(lead=0.035, timeout=25.0, x_max=-0.045):
    body.watch("walk", "walking slowly straight toward the table and stopping about 0.36 m short of its edge; the robot stays upright and touches nothing")
    k = 0; t_end = body.obs["time"] + timeout
    try:
        while body.obs["time"] < t_end:
            p, yaw = pose(); a = float((S-p)@f); ct = float((p-S)@l)
            if a < lead or p[0] > x_max: break
            th = PSI + (float(np.clip(-2.5*ct, -0.45, 0.45)) if a > 0.15 else 0.0)
            he = wrap(th - yaw)
            cmd = [0.25 if abs(he) < 0.5 else 0.12, 0.0, float(np.clip(2.0*he, -0.6, 0.6))]
            cur = np.asarray(body.vel, float)
            body.vel = tuple(float(x) for x in cur + np.clip(np.asarray(cmd) - cur, -0.03, 0.03))
            body.tick(); k += 1
            if k % 25 == 0: print("   %.1fs p (%.3f, %.3f) yaw %.3f along %.3f ct %.3f wz %.2f" % (k/50, p[0], p[1], yaw, a, ct, cmd[2]))
    except h2.Stopped as s_:
        print("Jev stopped:", s_.p, s_.facts)
    body.vel = (0.0, 0.0, 0.0); body.wait(0.8); body.unwatch(); body.settle()

final_leg()
p, yaw = pose(); c, s = math.cos(yaw), math.sin(yaw); d = CUBE - p
print("after final leg: pose", p, yaw, "cube(old) body-frame x_b %.3f y_b %.3f rel yaw %.3f" % (c*d[0]+s*d[1], -s*d[0]+c*d[1], CYAW-yaw))
st = body.status(); print(st)
print("tips right", kin.point("right_middle_tip"), "left", kin.point("left_middle_tip"))

def measure(sn):
    cc = eyes.find_cube(sn)
    if cc is None: return None
    rgb = np.asarray(sn["rgb"]).astype(int); P = np.asarray(sn["points"])
    m = (rgb[...,0]>150)&(rgb[...,1]>60)&(rgb[...,1]<190)&(rgb[...,2]<90)
    pts = P[m]; top = pts[np.abs(pts[:,2]-cc["top_z"])<0.006]
    rect = cv2.minAreaRect(top[:,:2].astype(np.float32))
    box = cv2.boxPoints(rect); e = box[1]-box[0]
    ang = np.arctan2(e[1],e[0])
    return {"xy": [float(rect[0][0]), float(rect[0][1])], "size": rect[1], "yaw": float((ang + np.pi/4) % (np.pi/2) - np.pi/4), "top_z": float(cc["top_z"]), "n": len(top)}

if p[0] > -0.30:
    # lean slightly toward the table, as a person does to reach across it
    body.move({"waist_pitch_joint": 0.20}, 2.0); body.settle()
    p, yaw = pose(); st = body.status(); print("leaned: pose", p, yaw, "tilt", st["tilt_deg"], "touch", st["touch"])
    eyes.look(yaw=0.0, pitch=0.75); body.wait(0.5)
    sn = eyes.snap(); robot.show(sn["rgb"], "at_stance_leaning")
    m = measure(sn); print("cube:", m)
    if m:
        c, s = math.cos(yaw), math.sin(yaw); d = np.array(m["xy"]) - p
        xb, yb = c*d[0]+s*d[1], -s*d[0]+c*d[1]
        print("cube body-frame x_b %.3f y_b %.3f rel yaw %.3f" % (xb, yb, m["yaw"]-yaw))
        ctr = np.array([m["xy"][0], m["xy"][1], m["top_z"]-0.024])
        fw = np.array([c, s, 0.0])
        for extra in (0.0, 0.03, 0.06):
            e1 = h.grasp_ik(ctr + extra*fw + [0,0,0.10], m["yaw"], 0.09, h.LAT)[1]
            e2 = h.grasp_ik(ctr + extra*fw + [0,0,0.12], m["yaw"], 0.05, h.LAT)[1]
            e3 = h.grasp_ik(ctr + extra*fw, m["yaw"], 0.05, h.LAT)[1]
            print("IK err mm with +%.2f m margin: hover %.1f lift %.1f grasp %.1f" % (extra, e1*1000, e2*1000, e3*1000))
        rp = np.array([p[0] + c*0.30 - s*(-0.22), p[1] + s*0.30 + c*(-0.22), 1.24])
        print("ready point", rp, "IK err mm", round(h.grasp_ik(rp, m["yaw"], 0.09, h.LAT)[1]*1000, 1))
    print("tips right", kin.point("right_middle_tip"), "left", kin.point("left_middle_tip"))
