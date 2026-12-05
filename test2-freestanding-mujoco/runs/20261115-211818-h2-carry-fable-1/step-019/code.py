from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2, math, h2
body.start()
print("odo", body.status()["odometry"], "pelvis", kin.xy)
body.rest_arms()
body.settle()

def wrap(a): return (a + math.pi) % (2*math.pi) - math.pi

def goto(gx, gy, gyaw, pos_tol=0.025, yaw_tol=0.06, timeout=30.0, x_max=-0.03):
    goal = np.array([gx, gy]); okc = 0; k = 0
    body.watch("walk", "small careful steps to a stance in front of the table; the robot stays upright and touches nothing")
    t_end = body.obs["time"] + timeout
    try:
        while body.obs["time"] < t_end:
            yaw = body.obs["odometry"]["yaw"]
            e = goal - kin.xy
            c, s = math.cos(yaw), math.sin(yaw)
            eb = np.array([c*e[0] + s*e[1], -s*e[0] + c*e[1]])
            ye = wrap(gyaw - yaw)
            d = float(np.linalg.norm(e))
            if d < pos_tol and abs(ye) < yaw_tol:
                okc += 1
                if okc > 8: break
                cmd = np.zeros(3)
            else:
                okc = 0
                v = 1.5*eb
                n = float(np.linalg.norm(v))
                if d >= pos_tol and n < 0.10: v = v/n*0.10
                v[0] = float(np.clip(v[0], -0.25, 0.25)); v[1] = float(np.clip(v[1], -0.2, 0.2))
                wz = float(np.clip(2.0*ye, -0.7, 0.6))
                if abs(ye) >= yaw_tol and abs(wz) < 0.35: wz = math.copysign(0.35, ye)
                if abs(ye) < yaw_tol*0.5: wz = 0.0
                if d < pos_tol: v[:] = 0.0
                cmd = np.array([v[0], v[1], wz])
            if kin.xy[0] > x_max:      # never get closer to the table than this
                cmd[0] = min(cmd[0], -0.15)
            cur = np.asarray(body.vel, float)
            body.vel = tuple(float(x) for x in cur + np.clip(cmd - cur, -0.03, 0.03))
            body.tick()
            k += 1
            if k % 50 == 0:
                print("  t+%.0fs pelvis (%.3f, %.3f) yaw %.3f  eb (%.3f, %.3f) ye %.3f cmd %s" % (k/50, kin.xy[0], kin.xy[1], yaw, eb[0], eb[1], ye, np.round(cmd,2)))
    except h2.Stopped as s_:
        print("Jev stopped:", s_.p, s_.facts)
    body.vel = (0.0, 0.0, 0.0)
    body.wait(0.8)
    body.unwatch()
    body.settle()
    o = body.obs["odometry"]
    return {"pelvis": [round(float(v),3) for v in kin.xy], "yaw": round(o["yaw"],3), "err_m": round(float(np.linalg.norm(goal-kin.xy)),3), "yaw_err": round(wrap(gyaw-o["yaw"]),3)}

r = goto(-0.06, 0.095, 0.0)
print("goto:", r)
print(body.status())

def measure(s):
    c = eyes.find_cube(s)
    if c is None: return None
    rgb = np.asarray(s["rgb"]).astype(int); P = np.asarray(s["points"])
    m = (rgb[...,0]>150)&(rgb[...,1]>60)&(rgb[...,1]<190)&(rgb[...,2]<90)
    pts = P[m]; top = pts[np.abs(pts[:,2]-c["top_z"])<0.006]
    rect = cv2.minAreaRect(top[:,:2].astype(np.float32))
    box = cv2.boxPoints(rect); e = box[1]-box[0]
    ang = np.arctan2(e[1],e[0])
    yaw = float((ang + np.pi/4) % (np.pi/2) - np.pi/4)
    return {"xy": [float(rect[0][0]), float(rect[0][1])], "size": rect[1], "yaw": yaw, "top_z": float(c["top_z"]), "n": len(top)}

eyes.look(yaw=0.0, pitch=0.75); body.wait(0.5)
s = eyes.snap(); robot.show(s["rgb"], "at_stance")
m = measure(s); print("cube:", m)
o = body.status()["odometry"]
if m:
    dx, dy = m["xy"][0]-o["x"], m["xy"][1]-o["y"]
    print("body-frame cube (odo): x_b %.3f y_b %.3f rel yaw %.3f" % (dx*np.cos(o["yaw"])+dy*np.sin(o["yaw"]), -dx*np.sin(o["yaw"])+dy*np.cos(o["yaw"]), m["yaw"]-o["yaw"]))
print("tips: right", kin.point("right_middle_tip"), "left", kin.point("left_middle_tip"), "touch", body.status()["touch"])
