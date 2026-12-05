from h2 import body, hand, eyes, kin, robot
import numpy as np, inspect
body.start()
print(robot.JOINTS)
h = hand["right"]
for fn in ["pick", "pinch_at", "release"]:
    try:
        src = inspect.getsource(getattr(type(h), fn))
        print("=====", fn, "=====")
        print(src[:3500])
    except Exception as e:
        print(fn, "no source:", e)

