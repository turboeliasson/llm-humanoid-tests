from h2 import body, hand, eyes, kin, robot
from jev import jev
body.start()
import json
for i in range(6):
    body.wait(0.5)
    st = body.status()
    print(round(body.obs["time"],2), st["foot"]["left"]["force_N"], st["foot"]["right"]["force_N"], st["upright"], st["pelvis"], st["com_error_mm"], st["tilt_deg"])
o = robot.observe()
print("observe keys:", list(o.keys()) if isinstance(o, dict) else type(o))
for k,v in (o.items() if isinstance(o, dict) else []):
    if k not in ("joint_pos","joint_vel","joint_torque"):
        print(k, v)
print([n for n in dir(body) if not n.startswith("_")])
print(body.start.__doc__)
print(body.status.__doc__)

