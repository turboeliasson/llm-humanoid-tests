g = open('gait.py').read()
g = g.replace("def qs_step(W, Pz, side, target, T_shift=3.0, T_swing=1.6, T_land=0.4, h=0.035, cx=0.005, cin=0.006,",
              "def qs_step(W, Pz, side, target, T_shift=3.5, T_swing=2.0, T_land=0.4, h=0.035, cx=-0.025, cin=0.006,")
g = g.replace("def run_seg(W, Pz, pl, verbose=10, Gr=2.0, Gp=0.5, stop=None):", "def run_seg(W, Pz, pl, verbose=10, Gr=2.0, Gp=1.5, stop=None):")
g = g.replace("G = Gait(W, pl, Pz, K=0.0, ki=0.5)\n    swname", "G = Gait(W, pl, Pz, K=0.0, ki=0.5, Gr=2.0, Gp=1.5)\n    swname")
old = "        return k >= 25 and abs(e[1]) < 0.006 and abs(e[0]) < 0.012 and abs(r['v'][1]) < 0.02 and abs(r['roll']) < 0.01"
new = "        return k >= 25 and abs(e[1]) < 0.006 and abs(e[0]) < 0.012 and abs(r['v'][1]) < 0.02 and abs(r['v'][0]) < 0.03 and abs(r['roll']) < 0.01 and abs(r['pitch']) < 0.015"
assert old in g; g = g.replace(old, new)
g = g.replace("def qs_center(W, Pz, T=3.0, hold=1.0, cx=0.005, verbose=10):", "def qs_center(W, Pz, T=3.0, hold=1.0, cx=-0.02, verbose=10):")
open('gait.py','w').write(g)
assert "cx=-0.025, cin=0.006" in g and "Gp=1.5, stop" in g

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
width = FL0[1] - FR0[1]
done = 0
for side, x in [('right', 0.2), ('left', 0.4), ('right', 0.6)]:
    if not ok: break
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, verbose=25)
    print("step ok", ok, "odo", W.o['odometry'])
    if ok:
        done += 1
        S2 = dict(W.S); S2['gate'] = W.gate; S2['att'] = W.att.tolist(); S2['done'] = done
        json.dump(S2, open('state_walk.json','w'))
if not ok and not W.aborted:
    print("recovering to center"); ok2 = gait.qs_center(W, Pz, verbose=25); print("recovered", ok2)
    S2 = dict(W.S); S2['gate'] = W.gate; S2['att'] = W.att.tolist(); S2['done'] = done; S2['centered'] = True
    json.dump(S2, open('state_walk.json','w'))
W.save()
print("steps done", done, "aborted", W.aborted)

