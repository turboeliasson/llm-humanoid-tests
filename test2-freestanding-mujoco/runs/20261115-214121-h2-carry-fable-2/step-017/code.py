import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import numpy as np
body.start()
h = hand["right"]
eyes.look(pitch=0.75); body.wait(0.3)
c = eyes.find_cube(); print(c)
o = body.status()["odometry"]; print("stance", o)
ctr = np.array([float(c["center"][0]), float(c["center"][1]), float(c["top_z"]) - 0.024])
body.stay_here(True)
eyes.look_at(ctr)
body.watch("reach", "the open hand moves to a place above the object; no fingertip touches anything")
r = h.reach(ctr + [0, 0, 0.10], 0.0, 0.09, 2.2, spread=1.0)
body.unwatch()
print("hover", r, body.status()["odometry"])
ok = False
if r["ok"]:
    quiet = 0
    for i in range(400):
        body.tick()
        g = body.obs["imu"]["gyro"]
        if body.hold["right"].get("err", 1.0) < 0.005 and body.speed < 0.02 and abs(g[0])+abs(g[1])+abs(g[2]) < 0.12:
            quiet += 1
        else:
            quiet = 0
        if quiet >= 60:
            ok = True; break
    print("quiet", ok, "ticks", i, "err", body.hold["right"].get("err"), "speed", body.speed, body.status()["odometry"])
if ok:
    log = []
    cb = lambda b: log.append((b.obs["time"], b.hold.get("right", {}).get("err", -1), b.speed, b.obs["odometry"]["x"], b.obs["odometry"]["y"], b.obs["odometry"]["yaw"]))
    body.on_tick.append(cb)
    r = h.pick(ctr, yaw=0.0, width=0.05, lift=0.12, clearance=0.018, surface_z=float(c["surface_z"]))
    body.on_tick.remove(cb)
    print("pick", r)
    L = np.array(log)
    if "times" in r:
        t = r["times"]
        d = L[(L[:,0] >= t["hover"]) & (L[:,0] <= t["wrapped"])]
        print("during descent/close: max err mm", 1000*d[:,1].max(), "max speed", d[:,2].max(), "dx,dy,dyaw", d[-1,3:]-d[0,3:])
    print("pelvis moved over pick", L[-1,3:]-L[0,3:])
print(body.status())
s = eyes.snap(); robot.show(s["rgb"], "after_pick")

