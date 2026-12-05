src = open('walk.py').read()
if 'def mj(' not in src:
    src += "\n\ndef mj(s):\n    s = min(max(s, 0.0), 1.0)\n    return s**3*(10 - 15*s + 6*s*s)\n"
    open('walk.py','w').write(src)
g = open('gait.py').read()
g = g.replace("def qs_step(W, Pz, side, target, T_shift=2.0,", "def qs_step(W, Pz, side, target, T_shift=3.0,")
old = """    cl = [c0 + (c1-c0)*walk.smooth((i+1)/n) for i in range(n)]
    zcL = S.get('zcL', 0.0); zcR = S.get('zcR', 0.0)
    zl = [zcL*(1-walk.smooth((i+1)/n)) for i in range(n)]; zr = [zcR*(1-walk.smooth((i+1)/n)) for i in range(n)]"""
new = """    cl = [c0 + (c1-c0)*walk.mj((i+1)/n) for i in range(n)]
    zcL = S.get('zcL', 0.0); zcR = S.get('zcR', 0.0)
    zl = [zcL*(1-walk.mj((i+1)/n)) for i in range(n)]; zr = [zcR*(1-walk.mj((i+1)/n)) for i in range(n)]"""
assert old in g; g = g.replace(old, new)
old = """        if kc is None:
            if fsw > fth: kc = k
            else: zc = max(zc - zrate, -0.025)"""
new = """        if kc is None:
            if fsw > fth:
                kc = k; walk.set_gains(None)
            else: zc = max(zc - zrate, -0.025)"""
assert old in g; g = g.replace(old, new)
g = g.replace("def qs_center(W, Pz, T=2.0, hold=1.0, cx=0.005, verbose=10):", "def qs_center(W, Pz, T=3.0, hold=1.0, cx=0.005, verbose=10):")
old = """    cl = [c0 + (c1-c0)*walk.smooth((i+1)/n) for i in range(n)] + [c1]*m
    zcL = S.get('zcL', 0.0); zcR = S.get('zcR', 0.0)
    zl = [zcL*(1-walk.smooth((i+1)/n)) for i in range(n)] + [0.0]*m; zr = [zcR*(1-walk.smooth((i+1)/n)) for i in range(n)] + [0.0]*m"""
new = """    cl = [c0 + (c1-c0)*walk.mj((i+1)/n) for i in range(n)] + [c1]*m
    zcL = S.get('zcL', 0.0); zcR = S.get('zcR', 0.0)
    zl = [zcL*(1-walk.mj((i+1)/n)) for i in range(n)] + [0.0]*m; zr = [zcR*(1-walk.mj((i+1)/n)) for i in range(n)] + [0.0]*m"""
assert old in g; g = g.replace(old, new)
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
if ok:
    ok = gait.qs_step(W, Pz, 'right', FR0, verbose=25)
    print("step1 ok", ok, "gate", W.gate)
if ok:
    ok = gait.qs_step(W, Pz, 'left', np.array(W.S['FR']) + (FL0 - FR0), verbose=25)
    print("step2 ok", ok, "gate", W.gate)
if ok:
    ok = gait.qs_center(W, Pz, verbose=25)
print("final ok", ok, "odo", W.o['odometry'], "gate", W.gate)
W.save()
if ok:
    S2 = dict(W.S); S2['gate'] = W.gate; json.dump(S2, open('state_ok.json','w'))

