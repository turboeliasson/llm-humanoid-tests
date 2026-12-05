g = open('gait.py').read()
old = """    F = {'L': np.array(S['FL']), 'R': np.array(S['FR'])}
    c0 = np.array(S['c']); c1 = F[st] + np.array([cx, sgn*cin])
    n = int(round(T_shift/DT))
    cl = [c0 + (c1-c0)*walk.mj((i+1)/n) for i in range(n)]"""
new = """    F = {'L': np.array(S['FL']), 'R': np.array(S['FR'])}
    c0 = np.array(S['c']); c1 = F[st] + np.array([cx, sgn*cin]); c1p = F[st] + np.array([cx, sgn*0.02])
    n = int(round(T_shift/DT)); na = 60
    cl = [c0 + (c1p-c0)*walk.mj((i+1)/n) for i in range(n)] + [c1p + (c1-c1p)*walk.mj((i+1)/na) for i in range(na)]
    n = n + na"""
assert old in g; g = g.replace(old, new)
g = g.replace("def __init__(self, W, plan, Pz, K=2.0, ki=0.3, omega=3.19, Gr=2.0, Gp=0.5, Dr=0.1):",
              "def __init__(self, W, plan, Pz, K=2.0, ki=0.3, omega=3.19, Gr=2.0, Gp=0.5, Dr=0.2):")
open('gait.py','w').write(g)
assert "c1p" in g and "Dr=0.2" in g

import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
import gait, walk, fk
from robot_sdk import robot
o = robot.observe()
print("t", o['time'], "odo", o['odometry'], "F", o['foot']['left']['force_N'], o['foot']['right']['force_N'], "roll", o['imu']['roll'])
S = json.load(open('state_walk.json'))
print("done", S['done'], "FL", np.round(S['FL'],4), "FR", np.round(S['FR'],4), "c", np.round(S['c'],4))
W = walk.Walker(S, verbose=200, ki=0.5)
W.tc = walk.TiltComp(gain=0.0); W.gate = S['gate']; W.sfull = S.get('sfull', 0.0); W.att = np.zeros(2)
Pz = 0.97
f0 = json.load(open('feet0.json')); FL0 = np.array(f0['FL0']); FR0 = np.array(f0['FR0'])
width = FL0[1] - FR0[1]
ok = True; done = S['done']
for side, x in [('left', 0.30), ('right', 0.45), ('left', 0.60)]:
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, verbose=50)
    print("step ok", ok, "odo", W.o['odometry'])
    if not ok: break
    done += 1
    S2 = dict(W.S); S2['gate'] = W.gate; S2['sfull'] = W.sfull; S2['done'] = done
    json.dump(S2, open('state_walk.json','w'))
if not ok and not W.aborted:
    print("recovering to center"); ok2 = gait.qs_center(W, Pz, verbose=50); print("recovered", ok2)
    S2 = dict(W.S); S2['gate'] = W.gate; S2['sfull'] = W.sfull; S2['done'] = done; S2['centered'] = True
    json.dump(S2, open('state_walk.json','w'))
W.save()
print("steps done", done, "aborted", W.aborted, "odo", W.o['odometry'])

