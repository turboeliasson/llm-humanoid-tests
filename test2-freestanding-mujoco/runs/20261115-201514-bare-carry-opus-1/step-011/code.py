import os, sys
sys.path.insert(0, os.getcwd())
import kin, numpy as np
from robot_sdk import robot
o = robot.observe()
L = kin.LINKS
hand = [n for n in kin.ORDER if n.startswith('lh_')]
for n in hand:
    l=L[n]; j=l.get('joint')
    print(n, 'parent', l['parent'], 'pos', np.round(l['pos_in_parent'],4), 'quat', np.round(l['quat_wxyz_in_parent'],3), 'joint', (j['name'], j['axis_in_link'], np.round(j['range_rad'],2)) if j else None)
def hand_frame_pts(q, side='left'):
    T = kin.fk(q)
    Rw, pw = T[side+'_wrist_yaw_link']
    out={}
    for p in ['palm','hand_c','thumb_tip','index_tip','middle_tip','ring_tip','pinky_tip']:
        P = kin.point(T, side+'_'+p)
        Rp = kin.point_R(T, side+'_'+p)
        out[p]=(Rw.T@(P-pw), Rw.T@Rp[:,2])
    return out
q = {j:0.0 for j in robot.JOINTS}
for k,(p,n) in hand_frame_pts(q).items(): print('open', k, p.round(3), 'normal', n.round(2))

