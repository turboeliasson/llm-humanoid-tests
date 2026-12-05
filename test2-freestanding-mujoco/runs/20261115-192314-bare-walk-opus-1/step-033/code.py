g = open('gait.py').read()
old = "        return k >= 25 and abs(e[1]) < 0.006 and abs(e[0]) < 0.012 and abs(r['v'][1]) < 0.02 and abs(r['v'][0]) < 0.03 and abs(r['roll']) < 0.01 and abs(r['pitch']) < 0.015"
new = "        return k >= 25 and abs(e[1]) < (0.006 if k < 60 else 0.010) and abs(e[0]) < 0.012 and abs(r['v'][1]) < 0.02 and abs(r['v'][0]) < 0.03 and abs(r['roll']) < (0.01 if k < 60 else 0.015) and abs(r['pitch']) < 0.015"
assert old in g; g = g.replace(old, new); open('gait.py','w').write(g)

import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
import gait, walk, fk
from robot_sdk import robot
o = robot.observe()
print("t", o['time'], "odo", o['odometry'], "F", o['foot']['left']['force_N'], o['foot']['right']['force_N'], "roll", o['imu']['roll'], "pitch", o['imu']['pitch'])
S = json.load(open('state_final.json'))
print("done", S['done'], "FL", np.round(S['FL'],4), "FR", np.round(S['FR'],4), "c", np.round(S['c'],4))
W = walk.Walker(S, verbose=100, ki=0.5)
W.tc = walk.TiltComp(gain=0.0); W.gate = S['gate']; W.att = np.zeros(2)
Pz = 0.97
f0 = json.load(open('feet0.json')); FL0 = np.array(f0['FL0']); FR0 = np.array(f0['FR0'])
width = FL0[1] - FR0[1]
ok = True; done = S['done']
for side, x in [('left', 0.90), ('right', 1.01), ('left', 1.01)]:
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, verbose=50)
    print("step ok", ok, "odo", W.o['odometry'])
    if not ok: break
    done += 1
    S2 = dict(W.S); S2['gate'] = W.gate; S2['att'] = W.att.tolist(); S2['done'] = done
    json.dump(S2, open('state_walk.json','w'))
if ok or not W.aborted:
    print("=== centering")
    okc = gait.qs_center(W, Pz, T=3.0, hold=1.0, verbose=50)
    print("center ok", okc)
    if okc:
        F = {'L': np.array(W.S['FL']), 'R': np.array(W.S['FR'])}
        c1 = np.array(W.S['c']); n = 250
        pl = gait.seg_plan(W, [c1]*n, ['D']*n, [F['L']]*n, [F['R']]*n, [0.0]*n, [0.0]*n)
        t0 = W.o['time']
        okh, _ = gait.run_seg(W, Pz, pl, verbose=50)
        recs = W.log[-n:]
        odx = [r['odo'][0] for r in recs]; ody = [r['odo'][1] for r in recs]
        print("hold ok", okh, "held for", round(W.o['time'] - t0, 2), "s; odo x range", round(min(odx),3), round(max(odx),3), "y range", round(min(ody),3), round(max(ody),3))
        print("min foot forces during hold L", min(r['FLf'] for r in recs), "R", min(r['FRf'] for r in recs), "max |roll|", max(abs(r['roll']) for r in recs), "max |pitch|", max(abs(r['pitch']) for r in recs))
        S2 = dict(W.S); S2['gate'] = W.gate; S2['att'] = W.att.tolist(); S2['done'] = done; S2['final'] = True
        json.dump(S2, open('state_final.json','w'))
o = W.o
print("FINAL t", o['time'], "odo", o['odometry'], "F", o['foot']['left']['force_N'], o['foot']['right']['force_N'], "roll", o['imu']['roll'], "pitch", o['imu']['pitch'], "steps done", done)
W.save()

