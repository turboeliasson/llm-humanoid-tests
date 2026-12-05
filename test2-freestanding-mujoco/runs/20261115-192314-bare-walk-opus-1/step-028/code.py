import os, sys, json, numpy as np
sys.path.insert(0, os.getcwd())
import gait, walk, fk
from robot_sdk import robot
o = robot.observe()
T = fk.fk_all(o['joint_pos'])
for p in ['left_palm','right_palm','left_middle_tip','right_middle_tip']:
    print(p, np.round(fk.point(p, T)[0], 3))
print("t", o['time'], "odo", o['odometry'], "F", o['foot']['left']['force_N'], o['foot']['right']['force_N'], "roll", o['imu']['roll'], "pitch", o['imu']['pitch'])
S = json.load(open('state_ok.json'))
W = walk.Walker(S, verbose=100, ki=0.5)
W.tc = walk.TiltComp(gain=0.0); W.gate = S.get('gate', {'left':0.0,'right':0.0}); W.att = np.zeros(2)
Pz = 0.97
f0 = json.load(open('feet0.json')); FL0 = np.array(f0['FL0']); FR0 = np.array(f0['FR0'])
width = FL0[1] - FR0[1]
print("S feet", S['FL'], S['FR'], "c", S['c'], "off", S['off'])
ok = True
for side, x in [('right', 0.2), ('left', 0.4)]:
    if side == 'right': tgt = [FR0[0] + x, W.S['FL'][1] - width]
    else: tgt = [FL0[0] + x, W.S['FR'][1] + width]
    print("=== step", side, "to", np.round(tgt, 4))
    ok = gait.qs_step(W, Pz, side, tgt, T_swing=2.0, verbose=25)
    print("step ok", ok, "odo", W.o['odometry'])
    if not ok: break
if not ok and not W.aborted:
    print("recovering to center"); ok2 = gait.qs_center(W, Pz, verbose=25); print("recovered", ok2)
W.save()
S2 = dict(W.S); S2['gate'] = W.gate; S2['att'] = W.att.tolist()
json.dump(S2, open('state_walk.json','w'))
print("saved; ok", ok, "aborted", W.aborted)

