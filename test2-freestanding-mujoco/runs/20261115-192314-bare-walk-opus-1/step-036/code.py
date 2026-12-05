g = open('gait.py').read()
old = "        W.sfull += float(np.clip(float(np.clip((fmax - 0.75)/0.2, 0, 1)) - W.sfull, -0.04, 0.04))"
new = "        _st = float(np.clip((fmax - 0.75)/0.2, 0, 1))\n        W.sfull = _st if _st > W.sfull else W.sfull + max(_st - W.sfull, -0.04)"
assert old in g; g = g.replace(old, new)
g = g.replace("h=0.035, cx=-0.025, cin=0.006,", "h=0.035, cx=-0.025, cin=0.008,")
g = g.replace("""            print(f"  shift k={k} t={r['t']:.2f} Ft={Ft:.0f} Fm={Fm:.0f} z{st}={zo[st]:+.4f} c=""", """            print(f"  shift k={k} t={r['t']:.2f} sf={W.sfull:.2f} Ft={Ft:.0f} Fm={Fm:.0f} z{st}={zo[st]:+.4f} c=""")
open('gait.py','w').write(g)
assert "cin=0.008" in g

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
W = walk.Walker(S, verbose=200, ki=0.5)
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
for side, x in [('right', 0.15), ('left', 0.30), ('right', 0.45), ('left', 0.60)]:
    if not ok: break
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, verbose=50)
    print("step ok", ok, "odo", W.o['odometry'], "zc", round(W.S['zcL'],4), round(W.S['zcR'],4))
    if ok:
        done += 1
        S2 = dict(W.S); S2['gate'] = W.gate; S2['sfull'] = W.sfull; S2['done'] = done
        json.dump(S2, open('state_walk.json','w'))
if not ok and not W.aborted:
    print("recovering to center"); ok2 = gait.qs_center(W, Pz, verbose=50); print("recovered", ok2)
    S2 = dict(W.S); S2['gate'] = W.gate; S2['sfull'] = W.sfull; S2['done'] = done; S2['centered'] = True
    json.dump(S2, open('state_walk.json','w'))
W.save()
print("steps done", done, "aborted", W.aborted, "odo", W.o['odometry'])

