from robot_sdk import robot
import json, numpy as np
m = robot.model
print("frame_note", m['frame_note'])
print("root", m['root_link'])
for name, L in m['links'].items():
    if name.startswith('lh_') or name.startswith('rh_') or 'hand' in name and 'link' in name and ('finger' in name or 'thumb' in name or 'index' in name or 'middle' in name or 'ring' in name or 'pinky' in name):
        continue
    j = L.get('joint')
    print(name, "parent", L['parent'], "pos", np.round(L['pos_in_parent'],4).tolist(), "q", np.round(L['quat_wxyz_in_parent'],4).tolist(), "m", L['mass_kg'], "com", np.round(L['com_in_link'],4).tolist(), "J", (j['name'], j['axis_in_link'], j['anchor_in_link']) if j else None)
for p in ['imu','left_foot','left_sole','left_sole_toe_in','left_sole_toe_out','left_sole_heel_in','left_sole_heel_out','right_sole','right_foot']:
    print(p, m['points'][p])
print(type(m['motors']), (list(m['motors'].items())[:3] if isinstance(m['motors'],dict) else m['motors'][:3]))

