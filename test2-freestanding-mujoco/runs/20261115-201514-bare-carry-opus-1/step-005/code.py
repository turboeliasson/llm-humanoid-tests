import os, sys
sys.path.insert(0, os.getcwd())
s = open('kin.py').read()
s = s.replace("LINKS = M['links']\n", "LINKS = M['links']\nif isinstance(LINKS, list): LINKS = {l['name']: l for l in LINKS}\n")
open('kin.py','w').write(s)
import kin, numpy as np
from robot_sdk import robot
o = robot.observe()
q = o['joint_pos']
T = kin.fk(q)
for p in ['left_sole','right_sole','left_sole_toe_out','right_sole_heel_out','left_palm','right_palm','right_hand_c','right_index_tip','right_thumb_tip']:
    print(p, kin.point(T,p).round(4))
print('com', kin.com(T).round(4))
print([n for n in kin.ORDER if not n.startswith(('lh_','rh_'))])
for l in kin.ORDER:
    if not l.startswith(('lh_','rh_')) and ('shoulder_pitch' in l or 'head' in l or 'torso' in l or 'waist' in l):
        print(l, T[l][1].round(3))
for i in range(5):
    o = robot.step(5)
    print(o['time'], o['foot']['left']['force_N'], o['foot']['right']['force_N'], round(o['imu']['roll'],4), round(o['imu']['pitch'],4), o['foot']['left']['cop_xy_in_sole'], o['foot']['right']['cop_xy_in_sole'], o['odometry'])

