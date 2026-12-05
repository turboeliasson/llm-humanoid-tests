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
for side, x in [('right', 0.75), ('left', 0.90), ('right', 1.03), ('left', 1.03)]:
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, verbose=50)
    print("step ok", ok, "odo", W.o['odometry'])
    if not ok: break
    done += 1
    S2 = dict(W.S); S2['gate'] = W.gate; S2['sfull'] = W.sfull; S2['done'] = done
    json.dump(S2, open('state_walk.json','w'))
result = None
if not W.aborted:
    print("=== centering")
    okc = gait.qs_center(W, Pz, T=3.0, hold=1.0, verbose=50)
    print("center ok", okc)
    if okc:
        F = {'L': np.array(W.S['FL']), 'R': np.array(W.S['FR'])}
        c1 = np.array(W.S['c']); n = 250
        zl = W.S.get('zcL', 0.0); zr = W.S.get('zcR', 0.0)
        pl = gait.seg_plan(W, [c1]*n, ['D']*n, [F['L']]*n, [F['R']]*n, [zl]*n, [zr]*n)
        t0 = W.o['time']
        okh, _ = gait.run_seg(W, Pz, pl, verbose=50)
        recs = W.log[-n:]
        odx = [r['odo'][0] for r in recs]; ody = [r['odo'][1] for r in recs]
        minL = min(r['FLf'] for r in recs); minR = min(r['FRf'] for r in recs)
        mr = max(abs(r['roll']) for r in recs); mp = max(abs(r['pitch']) for r in recs)
        print("hold ok", okh, "held for", round(W.o['time'] - t0, 2), "s; odo x range", round(min(odx),3), round(max(odx),3), "y range", round(min(ody),3), round(max(ody),3))
        print("min foot forces during hold L", minL, "R", minR, "max |roll|", mr, "max |pitch|", mp)
        result = dict(okh=okh, dur=W.o['time'] - t0, x=float(np.mean(odx)), minL=minL, minR=minR, mr=mr, mp=mp, done=done)
        S2 = dict(W.S); S2['gate'] = W.gate; S2['sfull'] = W.sfull; S2['done'] = done; S2['final'] = True
        json.dump(S2, open('state_final.json','w'))
o = W.o
print("FINAL t", o['time'], "odo", o['odometry'], "F", o['foot']['left']['force_N'], o['foot']['right']['force_N'], "roll", o['imu']['roll'], "pitch", o['imu']['pitch'], "steps done", done)
W.save()
json.dump(result, open('final_result.json','w'))
if result and result['okh'] and done == 8 and result['dur'] >= 3.0 and result['minL'] > 100 and result['minR'] > 100 and result['mr'] < 0.05 and result['mp'] < 0.05 and abs(result['x'] - 0.0) < 0.1:
    print("Walked from x=-1.0 to x=%.3f and stood still for %.1f s" % (result['x'], result['dur']))
    print("TASK_COMPLETE")

