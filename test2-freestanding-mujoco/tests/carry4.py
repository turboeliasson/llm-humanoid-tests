import numpy as np, math
from h2 import body, hand, eyes, kin, robot, arm_joints
body.jev_on = False
body.start(fresh=True)
eyes.look(pitch=0.75)
c = eyes.find_cube()
h = hand["right"]
ctr = np.array([c["center"][0], c["center"][1], c["top_z"] - 0.024])
r = h.pick(ctr, yaw=0.0, width=0.05)
print("pick:", r["ok"], r["fingers_touching"])
cr = h.carry(); print("carry:", cr["still_held"], cr["reach"], "hand rel pelvis", (kin.point("right_hand_c") - kin.pelvis_pose()[0]).round(3), {n.replace("right_", "").replace("_joint", ""): round(body.target[n], 2) for n in arm_joints("right")})
def trial(tag, v, secs=3.0):
    body.vel = (0, 0, 0); body.wait(1.5)
    a = np.array([*kin.xy, body.obs["odometry"]["yaw"]])
    body.vel = v; body.wait(secs); body.vel = (0, 0, 0); body.wait(1.0)
    b = np.array([*kin.xy, body.obs["odometry"]["yaw"]]); d = b - a; cs, sn = math.cos(a[2]), math.sin(a[2])
    print(f"{tag:16s} {v} -> forward {cs*d[0]+sn*d[1]:+.2f}, left {-sn*d[0]+cs*d[1]:+.2f}, yaw {((d[2]+math.pi)%(2*math.pi)-math.pi):+.2f}  grip {sum(body.obs['touch']['right'].values()):.1f}")
for tag, v in (("back 0.25", (-0.25, 0, 0)), ("turn left 0.6", (0, 0, 0.6)), ("forward 0.3", (0.3, 0, 0)), ("turn right 0.6", (0, 0, -0.6)), ("forward 0.3", (0.3, 0, 0)), ("turn left 0.6", (0, 0, 0.6)), ("left 0.2", (0, 0.2, 0)), ("right 0.2", (0, -0.2, 0)), ("forward 0.3", (0.3, 0, 0))):
    trial(tag, v)
