g = open('gait.py').read()
g = g.replace("def qs_step(W, Pz, side, target, T_shift=2.0, T_swing=1.6, T_land=0.4, h=0.035, cx=0.005, cin=0.004, verbose=10):",
              "def qs_step(W, Pz, side, target, T_shift=2.0, T_swing=1.6, T_land=0.4, h=0.035, cx=0.005, cin=0.011, verbose=10, fth=25.0, zrate=0.0004):")
old = """        if kc is None:
            if fsw > 60: kc = k
            else: zc = max(zc - 0.0006, -0.025)"""
new = """        if kc is None:
            if fsw > fth: kc = k
            else: zc = max(zc - zrate, -0.025)"""
assert old in g; g = g.replace(old, new)
g = g.replace("        if kc is not None and k - kc >= 10: break", "        if kc is not None and k - kc >= 3: break")
open('gait.py','w').write(g)

import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
import gait, walk, fk
from robot_sdk import robot
Pz = 0.97
robot.reset()
o = robot.observe()
print("after reset t=", o['time'], "odo", o['odometry'])
q = o['joint_pos']
walk.set_gains()
S = walk.init_state(o)
W = walk.Walker(S, verbose=100, ki=0.5)
W.tc = walk.TiltComp(gain=0.0)
W.blend = ({j: q[j] for j in walk.BODY}, 1.5)
FL0 = np.array(S['FL']); FR0 = np.array(S['FR'])
mid = [(FL0[0]+FR0[0])/2 + 0.005, (FL0[1]+FR0[1])/2]
S['c'] = mid
h0 = S['Pz']
ok = walk.run(W, 2.0, lambda s: (mid, h0 + (Pz-h0)*walk.smooth(s), list(FL0), list(FR0), 0.0, 0.0, 'D'))
ok = ok and walk.run(W, 1.5, lambda s: (mid, Pz, list(FL0), list(FR0), 0.0, 0.0, 'D'))
S['c'] = mid
print("stand ok", ok)
json.dump({'FL0': FL0.tolist(), 'FR0': FR0.tolist()}, open('feet0.json','w'))
if ok:
    ok = gait.qs_step(W, Pz, 'right', FR0, verbose=20)
    print("step1 ok", ok)
if ok:
    ok = gait.qs_step(W, Pz, 'left', np.array(W.S['FR']) + (FL0 - FR0), verbose=20)
    print("step2 ok", ok)
if ok:
    ok = gait.qs_center(W, Pz, verbose=25)
print("final ok", ok, "odo", W.o['odometry'])
W.save()
if ok: json.dump(W.S, open('state_ok.json','w'))

