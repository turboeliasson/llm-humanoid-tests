from h2 import body, hand, eyes, kin, robot
import numpy as np
body.start()
o = robot.observe()
print("raw observe keys:", list(o.keys()) if isinstance(o, dict) else type(o))
print("foot raw:", body.obs["foot"])
body.wait(1.0)
st = body.status()
print("status after 1s:", st)
print("foot raw:", body.obs["foot"])
print("imu:", body.obs["imu"])
for k in o:
    if k not in ("joint_pos","joint_vel","joint_torque"):
        v = o[k]
        print(k, ":", v if not hasattr(v, "shape") or v.size < 20 else v.shape)
print([a for a in dir(body) if not a.startswith("_")])
print([a for a in dir(robot) if not a.startswith("_")])

