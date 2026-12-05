g = open('gait.py').read()
# disable IK attitude
g = g.replace("self.Ga = (Gr, Gp); self.alpha_att = 0.25", "self.Ga = (0.0, 0.0); self.alpha_att = 0.25")
old = """        cmd = {j: qt[j] for j in walk.BODY}
        rl = o['imu']['roll']; pt = o['imu']['pitch']; gy = o['imu']['gyro']
        robot.command(q=cmd, tau=tau)"""
new = """        cmd = {j: qt[j] for j in walk.BODY}
        rl = o['imu']['roll']; pt = o['imu']['pitch']; gy = o['imu']['gyro']
        if not hasattr(W, 'gate'): W.gate = {'left': 0.0, 'right': 0.0}
        Fl_ = o['foot']['left']['force_N']; Fr_ = o['foot']['right']['force_N']; ft_ = max(Fl_ + Fr_, 1.0)
        for s, w in (('left', Fl_/ft_), ('right', Fr_/ft_)):
            gt = float(np.clip((w - 0.75)/0.2, 0, 1))
            W.gate[s] += float(np.clip(gt - W.gate[s], -0.04, 0.04))
            gs = W.gate[s]
            cmd[f'{s}_ankle_roll_joint'] += gs*self.Gr*(rl + self.Dr*gy[0])
            cmd[f'{s}_ankle_pitch_joint'] += gs*self.Gp*(pt + self.Dr*gy[1])
        robot.command(q=cmd, tau=tau)"""
assert old in g, "pattern"
g = g.replace(old, new)
g = g.replace("""off=S['off'], att=W.att.tolist(), tilt=""", """off=S['off'], att=W.att.tolist(), gate=[W.gate['left'], W.gate['right']], tilt=""")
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
    ok = gait.qs_step(W, Pz, 'right', FR0, verbose=20)
    print("step1 ok", ok, "gate", W.gate)
if ok:
    ok = gait.qs_step(W, Pz, 'left', np.array(W.S['FR']) + (FL0 - FR0), verbose=20)
    print("step2 ok", ok, "gate", W.gate)
if ok:
    ok = gait.qs_center(W, Pz, verbose=25)
print("final ok", ok, "odo", W.o['odometry'], "gate", W.gate)
W.save()
if ok:
    S2 = dict(W.S); S2['gate'] = W.gate; json.dump(S2, open('state_ok.json','w'))

