import os, sys
print(os.getcwd(), os.listdir('.'))
sys.path.insert(0, os.getcwd())
import fk, numpy as np
from robot_sdk import robot
o = robot.observe()
q = o['joint_pos']
T = fk.fk_all(q)
c = fk.com(q, T)
print("total mass", fk.TOTAL_MASS)
print("com in pelvis", np.round(c,4))
for s in ('left','right'):
    p, R = fk.point(f'{s}_sole', T)
    print(s, "sole", np.round(p,4))
    qs = [q[j] for j in fk.LEG[s]]
    R2, p2 = fk.leg_fk(s, qs)
    print(s, "legfk", np.round(p2,4), np.round(R2,3).tolist())
    qi, err = fk.leg_ik(s, R2, p2 + np.array([0.05,0.0,0.02]), qs)
    print("ik test", np.round(qi,4), err, np.round(fk.leg_fk(s,qi)[1]-p2,4))
    for corner in ['toe_in','toe_out','heel_in','heel_out']:
        print(corner, np.round(fk.point(f'{s}_sole_{corner}', T)[0],4))

