from h2 import body, hand, eyes, kin, robot, jev
import math, inspect
body.start()
for f in (body.walk, body.walk_to, body.turn_to, body.settle):
    try:
        print(inspect.signature(f)); print(inspect.getdoc(f)); print('---')
    except Exception as e: print(e)
print(body.facts())
print(body.status())
def odo():
    o = body.status()["odometry"]; return o["x"], o["y"], o["yaw"]
def test(f,l,t):
    x,y,yaw = odo(); c,s = math.cos(yaw), math.sin(yaw)
    r = body.walk(f,l,t); body.settle()
    x2,y2,yaw2 = odo(); ddx,ddy = x2-x,y2-y
    print(f"cmd f={f} l={l} t={t} -> f={c*ddx+s*ddy:.3f} l={-s*ddx+c*ddy:.3f} t={yaw2-yaw:.3f} r={ {k:v for k,v in r.items() if k!='odometry'} }")
test(0.3,0,0)
test(0,0,-0.4)
test(0.3,0,0)
test(0,-0.2,0)
test(0,0.2,0)
print(odo())

