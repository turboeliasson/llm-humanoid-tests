
code = r'''
import numpy as np
from robot_sdk import robot

def quat2mat(q):
    w,x,y,z = q
    n = np.sqrt(w*w+x*x+y*y+z*z); w,x,y,z = w/n,x/n,y/n,z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def axang(axis, a):
    axis = np.asarray(axis, float); axis = axis/np.linalg.norm(axis)
    K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3) + np.sin(a)*K + (1-np.cos(a))*K@K

M = robot.model
LINKS = M['links']
BYNAME = {L['name']: L for L in LINKS}
ORDER = []
_seen = set()
def _add(n):
    if n in _seen: return
    p = BYNAME[n]['parent']
    if p is not None: _add(p)
    _seen.add(n); ORDER.append(n)
for L in LINKS: _add(L['name'])
for n in ORDER:
    L = BYNAME[n]
    L['_p'] = np.array(L['pos_in_parent'], float)
    L['_R'] = quat2mat(L['quat_wxyz_in_parent'])
    j = L.get('joint')
    if j:
        L['_ax'] = np.array(j['axis_in_link'], float)
        L['_an'] = np.array(j['anchor_in_link'], float)
        L['_jn'] = j['name']
    else:
        L['_jn'] = None
TOTAL_MASS = sum(L['mass_kg'] for L in LINKS)

def fk_all(q):
    """returns dict link -> (R, p) in pelvis frame"""
    T = {}
    for n in ORDER:
        L = BYNAME[n]
        if L['parent'] is None:
            T[n] = (np.eye(3), np.zeros(3)); continue
        Rp, pp = T[L['parent']]
        R = Rp @ L['_R']; p = pp + Rp @ L['_p']
        if L['_jn'] is not None:
            a = q.get(L['_jn'], 0.0)
            Rj = axang(L['_ax'], a)
            # rotation about axis through anchor
            p = p + R @ (L['_an'] - Rj @ L['_an'])
            R = R @ Rj
        T[n] = (R, p)
    return T

def com(q, T=None):
    if T is None: T = fk_all(q)
    s = np.zeros(3)
    for n in ORDER:
        L = BYNAME[n]; R, p = T[n]
        s += L['mass_kg'] * (p + R @ np.array(L['com_in_link']))
    return s / TOTAL_MASS

def point(name, T):
    P = M['points'][name]
    R, p = T[P['link']]
    return p + R @ np.array(P['pos_in_link']), R @ quat2mat(P['quat_wxyz_in_link'])

LEG = {s: [f'{s}_hip_pitch_joint', f'{s}_hip_roll_joint', f'{s}_hip_yaw_joint', f'{s}_knee_joint', f'{s}_ankle_roll_joint', f'{s}_ankle_pitch_joint'] for s in ('left','right')}
LEGLINKS = {s: [f'{s}_hip_pitch_link', f'{s}_hip_roll_link', f'{s}_hip_yaw_link', f'{s}_knee_link', f'{s}_ankle_roll_link', f'{s}_ankle_pitch_link'] for s in ('left','right')}
SOLE = {s: np.array(M['points'][f'{s}_sole']['pos_in_link']) for s in ('left','right')}

def leg_fk(side, qs):
    R = np.eye(3); p = np.zeros(3)
    for n, a in zip(LEGLINKS[side], qs):
        L = BYNAME[n]
        p = p + R @ L['_p']; R = R @ L['_R']
        R = R @ axang(L['_ax'], a)
    return R, p + R @ SOLE[side]

def rotvec(R):
    c = (np.trace(R)-1)/2; c = np.clip(c,-1,1); a = np.arccos(c)
    if a < 1e-9: return np.zeros(3)
    v = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(2*np.sin(a))
    return v*a

def leg_ik(side, Rt, pt, q0, iters=50, tol=1e-7):
    q = np.array(q0, float)
    lims = np.array([robot.limits[j] for j in LEG[side]])
    for it in range(iters):
        R, p = leg_fk(side, q)
        e = np.concatenate([pt - p, rotvec(Rt @ R.T)])
        if np.linalg.norm(e) < tol: break
        J = np.zeros((6,6)); h = 1e-6
        for i in range(6):
            dq = q.copy(); dq[i] += h
            R2, p2 = leg_fk(side, dq)
            J[:3,i] = (p2-p)/h
            J[3:,i] = rotvec(R2 @ R.T)/h
        lam = 1e-6
        dq = np.linalg.solve(J.T@J + lam*np.eye(6), J.T@e)
        q = q + dq
        q = np.clip(q, lims[:,0], lims[:,1])
    return q, np.linalg.norm(e)

def rpy_mat(roll, pitch, yaw=0.0):
    return axang([0,0,1],yaw) @ axang([0,1,0],pitch) @ axang([1,0,0],roll)
'''
open('fk.py','w').write(code)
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

