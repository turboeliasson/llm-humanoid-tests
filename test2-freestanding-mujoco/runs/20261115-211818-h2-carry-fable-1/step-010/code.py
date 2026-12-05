from h2 import body, hand, eyes, kin, robot, jev
import numpy as np, inspect, h2
body.start()
eyes.look(yaw=-0.4, pitch=1.1); body.wait(0.5)
s = eyes.snap()
rgb = np.asarray(s["rgb"]).astype(int); P = np.asarray(s["points"])
m = (rgb[...,0]>170)&(rgb[...,1]>90)&(rgb[...,1]<190)&(rgb[...,2]<80)
print("orange px:", m.sum())
if m.sum():
    pts = P[m]; print("orange world median:", np.median(pts,axis=0), "min", pts.min(0), "max", pts.max(0))
print("right fingertip (arm hanging):", kin.point("right_middle_tip"))
eyes.look(yaw=0.0, pitch=0.75)
h = hand["right"]
print(h2.__file__)
for name in ["pick", "reach", "carry", "close_until_touch", "release", "free", "place_in_box"]:
    try:
        src = inspect.getsource(getattr(type(h), name))
        print("=====", name); print(src[:3500])
    except Exception as e:
        print("no source for", name, e)
try:
    print("===== rest_arms"); print(inspect.getsource(type(body).rest_arms)[:1500])
except Exception as e:
    print("no source rest_arms", e)
