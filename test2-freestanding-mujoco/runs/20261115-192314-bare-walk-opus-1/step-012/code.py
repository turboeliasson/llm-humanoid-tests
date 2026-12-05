src = open('walk.py').read()
# 1) ff_torques with override
src = src.replace("def ff_torques(q, Rimu, wL):", "def ff_torques(q, Rimu, wL, d_override=None):")
src = src.replace("""    d = horiz(ctot - base, up)
    d[0] = np.clip(d[0], -0.07, 0.08); d[1] = np.clip(d[1], -0.025, 0.025)""",
"""    d = horiz(ctot - base, up) if d_override is None else horiz(np.array(d_override, float), up)
    d[0] = np.clip(d[0], -0.07, 0.08); d[1] = np.clip(d[1], -0.025, 0.025)""")
# 2) capture point law in tick
src = src.replace("""        self.aborted = False
    def tick(""", """        self.aborted = False
        self.prev_cm = None; self.vf = np.zeros(2); self.prev_key = None
        self.cp_gain = 2.0; self.omega = 3.2; self.pmax = 0.022
    def tick(""")
old = """        tau, ctot, sL, sR, T = ff_torques(q, Rimu, wL)
        sref = wL*sL + (1-wL)*sR
        cm = (Rl @ (ctot - sref))[:2]
        Fref = wL*np.array(FL) + (1-wL)*np.array(FR)
        cd = np.array(c_des) - Fref
        err = cd - cm"""
new = """        tau, ctot, sL, sR, T = ff_torques(q, Rimu, wL)
        sref = wL*sL + (1-wL)*sR
        cm = (Rl @ (ctot - sref))[:2]
        Fref = wL*np.array(FL) + (1-wL)*np.array(FR)
        cd = np.array(c_des) - Fref
        err = cd - cm
        key = round(wL, 3)
        if self.prev_cm is not None and self.prev_key == key:
            self.vf = 0.5*self.vf + 0.5*(cm - self.prev_cm)/0.02
        elif self.prev_key is not None and self.prev_key != key:
            pass
        self.prev_cm = cm.copy(); self.prev_key = key
        p = None
        if support in ('L','R'):
            xi = cm[1] + self.vf[1]/self.omega
            p = cd[1] + self.cp_gain*(xi - cd[1])
            p = float(np.clip(p, -self.pmax, self.pmax))
            d_head = np.array([cm[0], p, 0.0])
            tau, ctot, sL, sR, T = ff_torques(q, Rimu, wL, d_override=Rl.T @ d_head)"""
assert old in src
src = src.replace(old, new)
src = src.replace("""                   meas=[o2['joint_torque'][j] for j in ['left_ankle_pitch_joint','right_ankle_pitch_joint','left_ankle_roll_joint','right_ankle_roll_joint']])""",
"""                   meas=[o2['joint_torque'][j] for j in ['left_ankle_pitch_joint','right_ankle_pitch_joint','left_ankle_roll_joint','right_ankle_roll_joint']],
                   p=p, vf=self.vf.tolist(), qerr={j: float(cmd[j]-o2['joint_pos'][j]) for j in fk.LEG['left']+fk.LEG['right']})""")
src = src.replace("""wL={wL:.2f} odo=""", """wL={wL:.2f} p={p} vy={self.vf[1]:+.3f} odo=""")
# 3) do_step: wait for settled before lift
old2 = """    ok = run(W, t_hold, lambda s: (c1, Pz, F['L'], F['R'], 0.0, 0.0, st))
    if not ok: return False"""
new2 = """    ok = run(W, t_hold, lambda s: (c1, Pz, F['L'], F['R'], 0.0, 0.0, st))
    if not ok: return False
    for k in range(75):
        r = W.log[-1]
        if abs(r['cm'][1]-r['cd'][1]) < 0.005 and abs(r['vf'][1]) < 0.01 and abs(r['cm'][0]-r['cd'][0]) < 0.01: break
        ok = run(W, 0.02, lambda s: (c1, Pz, F['L'], F['R'], 0.0, 0.0, st))
        if not ok: return False"""
assert old2 in src
src = src.replace(old2, new2)
open('walk.py','w').write(src)

import os, sys, math, json
sys.path.insert(0, os.getcwd())
import importlib, walk, fk, numpy as np
from robot_sdk import robot
robot.reset()
o = robot.observe()
print("after reset t=", o['time'], "odo", o['odometry'])
q = o['joint_pos']
walk.set_gains()
S = walk.init_state(o)
W = walk.Walker(S, verbose=25, ki=0.5)
W.blend = ({j: q[j] for j in walk.BODY}, 1.5)
FL = S['FL']; FR = S['FR']
mid = [(FL[0]+FR[0])/2 + 0.005, (FL[1]+FR[1])/2]
S['c'] = mid
h0 = S['Pz']; Pz = 0.99
ok = walk.run(W, 2.0, lambda s: (mid, h0 + (Pz-h0)*walk.smooth(s), FL, FR, 0.0, 0.0, 'D'))
ok = ok and walk.run(W, 2.0, lambda s: (mid, Pz, FL, FR, 0.0, 0.0, 'D'))
W.verbose = 10
if ok:
    ok = walk.do_step(W, 'right', [S['FR'][0] + 0.10, S['FR'][1]], Pz, t_swing=1.6)
    print("step ok", ok)
if ok:
    F_L, F_R = S['FL'], S['FR']
    c0 = np.array(S['c']); c1 = np.array([(F_L[0]+F_R[0])/2 + 0.005, (F_L[1]+F_R[1])/2])
    ok = walk.run(W, 2.0, lambda s: (c0 + (c1-c0)*walk.smooth(s), Pz, F_L, F_R, 0.0, 0.0, 'D'))
    ok = ok and walk.run(W, 1.0, lambda s: (c1, Pz, F_L, F_R, 0.0, 0.0, 'D'))
print("final ok", ok, "aborted", W.aborted, "odo", W.o['odometry'])
W.save()

