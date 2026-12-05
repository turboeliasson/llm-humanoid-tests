import sys, os
sys.path.insert(0, os.getcwd())
print(os.getcwd(), os.listdir('.'))
import fk, numpy as np
from robot_sdk import robot
obs = robot.observe()
q = obs['joint_pos']
X = fk.fk(q)
ls = fk.point(X,'left_sole'); rs = fk.point(X,'right_sole')
print("left sole in pelvis", ls[:3,3], "right sole", rs[:3,3])
c, tot = fk.com(X); print("com in pelvis", c, tot)
print("right palm", fk.point(X,'right_palm')[:3,3], "hand_c", fk.point(X,'right_hand_c')[:3,3])
for f in ['thumb','index','middle']:
    P = fk.point(X,f'right_{f}_tip'); print(f, P[:3,3], "pad normal", P[:3,2])
C = fk.cam_pose(X); print("cam pos", C[:3,3], "cam look(-z)", -C[:3,2], "cam up", C[:3,1])
print("right arm chain", fk.chain('right_wrist_yaw_link'))
print("thumb chain", fk.chain('rh_right_thumb_DP'))
print("index chain", fk.chain('rh_right_index_DP'))
print("cam chain", fk.chain(fk.CAM['link']))
for n in ['torso_link','waist_yaw_link','waist_roll_link','right_shoulder_pitch_link','right_shoulder_roll_link','right_shoulder_yaw_link','right_elbow_link','right_wrist_roll_link','right_wrist_pitch_link','right_wrist_yaw_link','rh_right_hand_C_MC','head_yaw_link','head_pitch_link']:
    if n in fk.BYNAME:
        L = fk.BYNAME[n]; print(n, L['parent'], L['pos_in_parent'], L['quat_wxyz_in_parent'], (L.get('joint') or {}).get('axis_in_link'), L['mass_kg'])
print([L['name'] for L in fk.LINKS if not L['name'].startswith(('rh_','lh_'))])

