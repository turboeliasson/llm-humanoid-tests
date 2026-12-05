from h2 import body, hand, eyes, kin, robot, jev
import math, inspect
body.start()
for n in ("_go", "_run", "stay_here", "settle", "tick", "_servo", "_stepping", "start"):
    try:
        print(inspect.getsource(getattr(type(body), n))); print('---')
    except Exception as e: print("ERR", n, e)
print("speed", body.speed, "station", body.station, "vel", body.vel)

