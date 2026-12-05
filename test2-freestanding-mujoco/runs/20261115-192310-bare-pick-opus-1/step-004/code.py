
code = r'''
import json, numpy as np
_m = json.load(open('model.json'))
LINKS = _m['links']
BYNAME = {L['name']: L for L in LINKS}
POINTS = _m['points']
CAM = _m['camera']

def qmat(q):
    w,x,y,z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def axang(axis, a):
    axis = np.asarray(axis, float); axis = axis/np.linalg.norm(axis)
    K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3) + np.sin(a)*K + (1-np.cos(a))*K@K

def T(R, p):
    M = np.eye(4); M[:3,:3] = R; M[:3,3] = p; return M

# order links so parents come first
ORDER = []
_seen = set()
def _add(n):
    if n in _seen: return
    p = BYNAME[n]['parent']
    if p is not None: _add(p)
    _seen.add(n); ORDER.append(n)
for L in LINKS: _add(L['name'])

def fk(q, base=None):
    """q: dict joint->rad. base: 4x4 pelvis pose in world (default identity at origin)."""
    X = {}
    for n in ORDER:
        L = BYNAME[n]
        if L['parent'] is None:
            X[n] = np.eye(4) if base is None else base
            continue
        M = X[L['parent']] @ T(qmat(L['quat_wxyz_in_parent']), L['pos_in_parent'])
        j = L.get('joint')
        if j:
            a = q.get(j['name'], 0.0)
            anc = np.array(j['anchor_in_link'])
            R = axang(j['axis_in_link'], a)
            M = M @ T(R, anc - R@anc)
        X[n] = M
    return X

def point(X, name):
    P = POINTS[name]
    return X[P['link']] @ T(qmat(P['quat_wxyz_in_link']), P['pos_in_link'])

def com(X):
    tot = 0; c = np.zeros(3)
    for L in LINKS:
        mk = L.get('mass_kg', 0) or 0
        c += mk * (X[L['name']][:3,:3] @ np.array(L['com_in_link']) + X[L['name']][:3,3])
        tot += mk
    return c/tot, tot

def cam_pose(X):
    return X[CAM['link']] @ T(qmat(CAM['quat_wxyz_in_link']), CAM['pos_in_link'])

def rpy_to_R(roll, pitch, yaw=0.0):
    return axang([0,0,1],yaw) @ axang([0,1,0],pitch) @ axang([1,0,0],roll)

def chain(link):
    out = []
    while link is not None:
        L = BYNAME[link]
        if L.get('joint'): out.append(L['joint']['name'])
        link = L['parent']
    return out[::-1]
'''
open('fk.py','w').write(code)
import fk, numpy as np
from robot_sdk import robot
obs = robot.observe()
q = obs['joint_pos']
X = fk.fk(q)
# Place pelvis so that feet on ground: compute sole z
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
        L = fk.BYNAME[n]; print(n, L['parent'], L['pos_in_parent'], L['quat_wxyz_in_parent'], L.get('joint',{}).get('axis_in_link'), L['mass_kg'])
print([L['name'] for L in fk.LINKS if not L['name'].startswith(('rh_','lh_'))])

