g = open('gait.py').read()
old = "            gt = float(np.clip((w - 0.75)/0.2, 0, 1))"
assert old in g
g = g.replace(old, "            gt = float(np.clip((w - 0.15)/0.2, 0, 1))")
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
S['c'] = mid; S['zcL'] = 0.0; S['zcR'] = 0.0
h0 = S['Pz']
ok = walk.run(W, 2.0, lambda s: (mid, h0 + (Pz-h0)*walk.smooth(s), list(FL0), list(FR0), 0.0, 0.0, 'D'))
ok = ok and walk.run(W, 1.5, lambda s: (mid, Pz, list(FL0), list(FR0), 0.0, 0.0, 'D'))
S['c'] = mid
print("stand ok", ok)
width = FL0[1] - FR0[1]
done = 0
for side, x in [('right', 0.15), ('left', 0.30), ('right', 0.45)]:
    if not ok: break
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, verbose=25)
    print("step ok", ok, "odo", W.o['odometry'], "zc", round(W.S['zcL'],4), round(W.S['zcR'],4), "gate", W.gate)
    if ok:
        done += 1
        S2 = dict(W.S); S2['gate'] = W.gate; S2['att'] = W.att.tolist(); S2['done'] = done
        json.dump(S2, open('state_walk.json','w'))
if not ok and not W.aborted:
    print("recovering to center"); ok2 = gait.qs_center(W, Pz, verbose=25); print("recovered", ok2)
W.save()
print("steps done", done, "aborted", W.aborted)

