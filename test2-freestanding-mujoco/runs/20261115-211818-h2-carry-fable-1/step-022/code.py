from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, cv2, math, h2
body.start()
def wrap(a): return (a + math.pi) % (2*math.pi) - math.pi
def pose():
    o = body.obs["odometry"]; return np.array([o["x"], o["y"]], float), o["yaw"]
CUBE = np.array([0.4395, -0.0936]); CYAW = -0.520
PSI = -0.08
f = np.array([math.cos(PSI), math.sin(PSI)]); l = np.array([-math.sin(PSI), math.cos(PSI)])
S = CUBE - 0.515*f + 0.20*l
B = S - 0.80*f - 0.05*l
print("stance S", S, "staging B", B)
body.rest_arms(); body.settle()
w = body.walk_to(float(B[0]), float(B[1]), yaw=-0.2)
print("walk to B:", w)
p, yaw = pose(); a = float((S-p)@f); ct = float((p-S)@l)
print("at B: pose", p, yaw, "along-remaining %.3f cross-track %.3f heading err %.3f" % (a, ct, wrap(PSI-yaw)))

def final_leg(lead=0.035, timeout=16.0, x_max=-0.045):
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

if a >= 0.40 and abs(ct) <= 0.25 and abs(wrap(PSI-yaw)) <= 0.6:
    final_leg()
    p, yaw = pose(); c, s = math.cos(yaw), math.sin(yaw); d = CUBE - p
    print("after final leg: pose", p, yaw, "cube body-frame x_b %.3f y_b %.3f rel yaw %.3f" % (c*d[0]+s*d[1], -s*d[0]+c*d[1], CYAW-yaw))
else:
    print("not in capture region for the final leg; stopping to re-plan")
print(body.status())
eyes.look(yaw=0.0, pitch=0.75 if pose()[0][0] > -0.3 else 0.45); body.wait(0.5)
sn = eyes.snap(); robot.show(sn["rgb"], "view")
print("cube:", eyes.find_cube(sn))
print("tips right", kin.point("right_middle_tip"), "left", kin.point("left_middle_tip"))
