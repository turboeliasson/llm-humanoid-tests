import os, sys, math, json
sys.path.insert(0, os.getcwd())
import walk, fk, numpy as np
from robot_sdk import robot
robot.reset()
o = robot.observe()
print("after reset t=", o['time'], "odo", o['odometry'], "feet", o['foot']['left']['force_N'], o['foot']['right']['force_N'])
q = o['joint_pos']
tau, ctot, sL, sR, T = walk.ff_torques(q, np.eye(3), 0.5)
print("ff init:", {j: round(tau[j],1) for j in walk.BODY[:12]}, "waist_pitch", round(tau['waist_pitch_joint'],1))
walk.set_gains()
S = walk.init_state(o)
print("S", {k: S[k] for k in ['FL','FR','psiL','psiR','hL','hR']})
W = walk.Walker(S, verbose=10)
W.blend = ({j: q[j] for j in walk.BODY}, 0.4)
FL = S['FL']; FR = S['FR']
mid = [(FL[0]+FR[0])/2 + 0.005, (FL[1]+FR[1])/2]
h0 = S['Pz']; Pz1 = 0.99
def run(dur, fn):
    n = int(round(dur/0.02))
    for i in range(n):
        if W.aborted: return False
        W.tick(*fn((i+1)/n))
    return not W.aborted
ok = run(1.0, lambda s: (mid, h0 + (Pz1-h0)*walk.smooth(s), FL, FR, 0.0, 0.0, 'D'))
ok = ok and run(2.0, lambda s: (mid, Pz1, FL, FR, 0.0, 0.0, 'D'))
yl = mid[1] + 0.5*(FL[1]-mid[1])
ok = ok and run(2.5, lambda s: ([mid[0], mid[1] + (yl-mid[1])*walk.smooth(s)], Pz1, FL, FR, 0.0, 0.0, 'D'))
ok = ok and run(1.0, lambda s: ([mid[0], yl], Pz1, FL, FR, 0.0, 0.0, 'D'))
ok = ok and run(2.5, lambda s: ([mid[0], yl + (mid[1]-yl)*walk.smooth(s)], Pz1, FL, FR, 0.0, 0.0, 'D'))
ok = ok and run(1.0, lambda s: (mid, Pz1, FL, FR, 0.0, 0.0, 'D'))
print("ok", ok, "aborted", W.aborted)
W.save()

