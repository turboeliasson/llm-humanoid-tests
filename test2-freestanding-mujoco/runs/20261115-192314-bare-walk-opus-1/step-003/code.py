from robot_sdk import robot
import json, numpy as np
m = robot.model
print(m['links'][0].keys())
for L in m['links']:
    name = L['name']
    if name.startswith('lh_') or name.startswith('rh_'):
        continue
    j = L.get('joint')
    print(name, "par", L['parent'], "pos", np.round(L['pos_in_parent'],4).tolist(), "q", np.round(L['quat_wxyz_in_parent'],4).tolist(), "m", L['mass_kg'], "com", np.round(L['com_in_link'],4).tolist(), "J", (j['name'], j['axis_in_link'], j['anchor_in_link']) if j else None)
hm = sum(L['mass_kg'] for L in m['links'] if L['name'].startswith('lh_') or L['name'].startswith('rh_'))
print("hand links mass", hm, len([L for L in m['links'] if L['name'].startswith('lh_')]))
for p in ['imu','left_foot','left_sole','left_sole_toe_in','left_sole_toe_out','left_sole_heel_in','left_sole_heel_out','right_sole','right_foot']:
    print(p, m['points'][p])
print(type(m['motors']), (list(m['motors'].items())[:3] if isinstance(m['motors'],dict) else m['motors'][:3]))

