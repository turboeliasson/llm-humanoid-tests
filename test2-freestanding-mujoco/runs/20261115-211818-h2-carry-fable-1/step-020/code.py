from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2, math, h2
body.start()
h = hand["right"]
def wrap(a): return (a + math.pi) % (2*math.pi) - math.pi
def pose():
    o = body.obs["odometry"]; return np.array(kin.xy, float), o["yaw"]
def ramp_to(cmd):
    cur = np.asarray(body.vel, float)
    body.vel = tuple(float(x) for x in cur + np.clip(np.asarray(cmd) - cur, -0.03, 0.03))
    body.tick()
def stop():
    body.vel = (0.0, 0.0, 0.0); body.wait(0.7)

def position(gx, gy, gyaw, iters=8, x_max=-0.035):
    goal = np.array([gx, gy])
    body.watch("walk", "small careful steps to a stance in front of the table; the robot stays upright and touches nothing")
    try:
        for it in range(iters):
            p, yaw = pose(); e = goal - p; d = float(np.linalg.norm(e)); ye = wrap(gyaw - yaw)
            print("  it%d pelvis (%.3f, %.3f) yaw %.3f  d %.3f ye %.3f" % (it, p[0], p[1], yaw, d, ye))
            if abs(ye) > 0.09:
                sgn = 1.0 if ye > 0 else -1.0
                for _ in range(150):
                    if sgn*wrap(gyaw - body.obs["odometry"]["yaw"]) < 0.06 or kin.xy[0] > x_max: break
                    ramp_to([0.0, 0.0, sgn*0.6])
                stop()
            elif d > 0.035:
                u = e/d
                for _ in range(125):
                    p, yaw = pose()
                    if float((goal - p) @ u) < 0.035 or p[0] > x_max: break
                    c, s = math.cos(yaw), math.sin(yaw)
                    ub = np.array([c*u[0] + s*u[1], -s*u[0] + c*u[1]])
                    ramp_to([0.25*ub[0], 0.25*ub[1], 0.0])
                stop()
            else:
                break
    except h2.Stopped as s_:
        print("Jev stopped:", s_.p, s_.facts); body.vel = (0.0, 0.0, 0.0)
    body.unwatch(); body.settle()
    p, yaw = pose()
    return {"pelvis": [round(float(v),3) for v in p], "yaw": round(yaw,3), "err_m": round(float(np.linalg.norm(goal-p)),3), "yaw_err": round(wrap(gyaw-yaw),3)}

# 1. raise the right hand to a ready pose (above table height, off to the right so the camera still sees the cube)
p, yaw = pose(); print("start pelvis", p, "yaw", yaw)
R = np.array([[math.cos(yaw), -math.sin(yaw)],[math.sin(yaw), math.cos(yaw)]])
rp = p + R @ np.array([0.28, -0.30])
ready = [float(rp[0]), float(rp[1]), 1.25]
r = h.reach(ready, yaw, 0.09, 2.2); print("ready reach:", r)
h.free()
print("right tips", kin.point("right_middle_tip"), "palm", kin.point("right_palm"))
# left arm hangs a little further back so it stays clear of the table edge
body.move({"left_shoulder_pitch_joint": 0.45}, 1.0)
print("left tips", kin.point("left_middle_tip"))

# 2. step to the stance
r = position(-0.05, 0.097, 0.0); print("position:", r)
print(body.status())
print("left tips", kin.point("left_middle_tip"), "right tips", kin.point("right_middle_tip"))
eyes.look(yaw=0.0, pitch=0.75); body.wait(0.5)
s = eyes.snap(); robot.show(s["rgb"], "at_stance")
print("cube:", eyes.find_cube(s))
