from h2 import body, hand, eyes, kin, robot, jev
import math, inspect
body.start()
for f in (body.walk, body.walk_to, body.turn_to):
    try:
        print(inspect.getsource(f)); print('---')
    except Exception as e: print("ERR", e)
o = body.obs
jp = o["joint_pos"]
print(type(jp))
try:
    for k,v in jp.items():
        if not any(t in k for t in ("thumb","index","middle","ring","pinky")):
            print(k, round(float(v),3))
except Exception as e:
    print(jp)
print(o["imu"], o["foot"], o["odometry"])
print([n for n in dir(body) if not n.startswith("__")])

