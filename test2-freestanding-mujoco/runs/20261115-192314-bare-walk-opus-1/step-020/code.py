src = open('walk.py').read()
src = src.replace("ap_kp=1000., ap_kd=80., ar_kp=500., ar_kd=30.,", "ap_kp=1000., ap_kd=80., ar_kp=1500., ar_kd=40.,")
open('walk.py','w').write(src)
g = open('gait.py').read()
if 'Gr' not in g:
    g = g.replace("def __init__(self, W, plan, Pz, K=2.0, ki=0.3, omega=3.19):",
                  "def __init__(self, W, plan, Pz, K=2.0, ki=0.3, omega=3.19, Gr=2.0, Gp=0.5, Dr=0.1):")
    g = g.replace("self.prev_c = None; self.v = np.zeros(2); self.cur_gain = None",
                  "self.prev_c = None; self.v = np.zeros(2); self.cur_gain = None; self.Gr = Gr; self.Gp = Gp; self.Dr = Dr")
    old = """        cmd = {j: qt[j] for j in walk.BODY}
        robot.command(q=cmd, tau=tau)"""
    new = """        cmd = {j: qt[j] for j in walk.BODY}
        rl = o['imu']['roll']; pt = o['imu']['pitch']; gy = o['imu']['gyro']
        for s, w in (('left', wL), ('right', 1-wL)):
            gs = float(np.clip((w - 0.7)/0.3, 0, 1))
            cmd[f'{s}_ankle_roll_joint'] += gs*self.Gr*(rl + self.Dr*gy[0])
            cmd[f'{s}_ankle_pitch_joint'] += gs*self.Gp*(pt + self.Dr*gy[1])
        robot.command(q=cmd, tau=tau)"""
    assert old in g
    g = g.replace(old, new)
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
W = walk.Walker(S, verbose=50, ki=0.5)
W.tc = walk.TiltComp(gain=0.0)
W.blend = ({j: q[j] for j in walk.BODY}, 1.5)
FL = np.array(S['FL']); FR = np.array(S['FR'])
mid = [(FL[0]+FR[0])/2 + 0.005, (FL[1]+FR[1])/2]
S['c'] = mid
h0 = S['Pz']
ok = walk.run(W, 2.0, lambda s: (mid, h0 + (Pz-h0)*walk.smooth(s), list(FL), list(FR), 0.0, 0.0, 'D'))
ok = ok and walk.run(W, 1.5, lambda s: (mid, Pz, list(FL), list(FR), 0.0, 0.0, 'D'))
print("stand ok", ok)
if ok:
    r = W.log[-1]
    c0 = np.array(r['cm']) + (FL+FR)/2
    steps = [('right', FR), ('left', FL), ('right', FR), ('left', FL)]
    plan = gait.build_plan(FL, FR, steps, T_ss=0.8, T_ds=0.5, Tfirst=0.8, T_init=0.5, c0=c0)
    G = gait.Gait(W, plan, Pz, K=0.0, ki=0.3, Gr=2.0, Gp=0.5)
    ok = G.run(verbose=6)
    print("gait ok", ok)
if ok:
    W.verbose = 25
    S['c'] = mid
    ok = walk.run(W, 2.0, lambda s: (mid, Pz, list(FL), list(FR), 0.0, 0.0, 'D'))
print("final ok", ok, "odo", W.o['odometry'])
W.save()
if ok: json.dump(S, open('state_ok.json','w'))

