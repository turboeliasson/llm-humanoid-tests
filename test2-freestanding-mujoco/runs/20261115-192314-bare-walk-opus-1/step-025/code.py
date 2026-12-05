src = open('walk.py').read()
if 'Rp=None' not in src:
    src = src.replace("def solve_pose(S, c_cmd, Pz, FL, FR, zL, zR, psiL, psiR, qfull, RLt=None, RRt=None):",
                      "def solve_pose(S, c_cmd, Pz, FL, FR, zL, zR, psiL, psiR, qfull, RLt=None, RRt=None, Rp=None):\n    Rp = np.eye(3) if Rp is None else Rp")
    old = """        tL = np.array([FL[0]-P[0], FL[1]-P[1], zL-P[2]])
        tR = np.array([FR[0]-P[0], FR[1]-P[1], zR-P[2]])
        qL, eL = fk.leg_ik('left', Rz(psiL) if RLt is None else RLt, tL, qL)
        qR, eR = fk.leg_ik('right', Rz(psiR) if RRt is None else RRt, tR, qR)"""
    new = """        tL = Rp.T @ np.array([FL[0]-P[0], FL[1]-P[1], zL-P[2]])
        tR = Rp.T @ np.array([FR[0]-P[0], FR[1]-P[1], zR-P[2]])
        qL, eL = fk.leg_ik('left', Rp.T @ (Rz(psiL) if RLt is None else RLt), tL, qL)
        qR, eR = fk.leg_ik('right', Rp.T @ (Rz(psiR) if RRt is None else RRt), tR, qR)"""
    assert old in src; src = src.replace(old, new)
    old = """        c = fk.com(q)
        P[0] = c_cmd[0] - c[0]; P[1] = c_cmd[1] - c[1]"""
    new = """        c = Rp @ fk.com(q)
        P[0] = c_cmd[0] - c[0]; P[1] = c_cmd[1] - c[1]"""
    assert old in src; src = src.replace(old, new)
    open('walk.py','w').write(src)

g = open('gait.py').read()
if 'W.att' not in g:
    old = """        qt, ikerr = walk.solve_pose(S, pl['C'][k] + off, self.Pz, FL, FR, pl['zL'][k], pl['zR'][k], S['psiL'], S['psiR'], qfull,
                                    RLt=W.tc.R('left', S['psiL']) if actL else None, RRt=W.tc.R('right', S['psiR']) if actR else None)"""
    new = """        if not hasattr(W, 'att'): W.att = np.zeros(2)
        gy = o['imu']['gyro']
        tgt = np.array([-self.Ga[0]*(o['imu']['roll'] + self.Dr*gy[0]), -self.Ga[1]*(o['imu']['pitch'] + self.Dr*gy[1])])
        W.att = W.att + self.alpha_att*(tgt - W.att)
        W.att = np.clip(W.att, -0.12, 0.12)
        Rp = fk.axang([0,1,0], W.att[1]) @ fk.axang([1,0,0], W.att[0])
        qt, ikerr = walk.solve_pose(S, pl['C'][k] + off, self.Pz, FL, FR, pl['zL'][k], pl['zR'][k], S['psiL'], S['psiR'], qfull, Rp=Rp)"""
    assert old in g; g = g.replace(old, new)
    old = """        Fl_ = o['foot']['left']['force_N']; Fr_ = o['foot']['right']['force_N']; ft_ = max(Fl_ + Fr_, 1.0)
        for s, w in (('left', Fl_/ft_), ('right', Fr_/ft_)):
            gs = float(np.clip((w - 0.75)/0.2, 0, 1))
            cmd[f'{s}_ankle_roll_joint'] += gs*self.Gr*(rl + self.Dr*gy[0])
            cmd[f'{s}_ankle_pitch_joint'] += gs*self.Gp*(pt + self.Dr*gy[1])
"""
    assert old in g; g = g.replace(old, "")
    g = g.replace("self.prev_c = None; self.v = np.zeros(2); self.cur_gain = None; self.Gr = Gr; self.Gp = Gp; self.Dr = Dr",
                  "self.prev_c = None; self.v = np.zeros(2); self.cur_gain = None; self.Gr = Gr; self.Gp = Gp; self.Dr = Dr; self.Ga = (Gr, Gp); self.alpha_att = 0.25")
    g = g.replace("""off=S['off'], tilt=""", """off=S['off'], att=W.att.tolist(), tilt=""")
    g = g.replace("cin=0.011, verbose=10", "cin=0.006, verbose=10")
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
    print("step1 ok", ok, "att", W.att)
if ok:
    ok = gait.qs_step(W, Pz, 'left', np.array(W.S['FR']) + (FL0 - FR0), verbose=20)
    print("step2 ok", ok, "att", W.att)
if ok:
    ok = gait.qs_center(W, Pz, verbose=25)
print("final ok", ok, "odo", W.o['odometry'])
W.save()
if ok:
    S2 = dict(W.S); S2['att'] = W.att.tolist(); json.dump(S2, open('state_ok.json','w'))

