from h2 import body, hand, eyes, kin, robot, jev
body.start()
body.wait(3.0)
s = body.status()
print("final:", s["upright"], s["tilt_deg"], s["odometry"], s["speed_m_per_s"])
o = s["odometry"]
ok = s["upright"] and -0.30 < o["x"] < -0.02 and abs(o["y"]) < 0.12 and abs(o["yaw"]) < 0.3
if ok:
    print("TASK_COMPLETE")
else:
    print("pose changed; needs another look")

