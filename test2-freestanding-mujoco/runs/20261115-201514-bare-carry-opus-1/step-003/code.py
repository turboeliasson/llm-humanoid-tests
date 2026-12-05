
code = r'''
import json, numpy as np
M = json.load(open('model.json'))
LINKS = M['links']
POINTS = M['points']

def qmat(q):
    w,x,y,z = q
    n = np.sqrt(w*w+x*x+y*y+z*z); w,x,y,z = w/n,x/n,y/n,z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def axang(axis, a):
    axis = np.asarray(axis, float); axis = axis/np.linalg.norm(axis)
    K = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    return np.eye(3) + np.sin(a)*K + (1-np.cos(a))*K@K

def rpy_mat(r,p,y):
    return axang([0,0,1],y)@axang([0,1,0],p)@axang([1,0,0],r)

# topological order
ORDER = []
_done = set()
def _add(n):
    if n in _done: return
    par = LINKS[n]['parent']
    if par is not None: _add(par)
    ORDER.append(n); _done.add(n)
for n in LINKS: _add(n)
FIXED = {n:(np.array(LINKS[n]['pos_in_parent'],float), qmat(LINKS[n]['quat_wxyz_in_parent'])) for n in LINKS}
JOINT_OF = {n: LINKS[n]['joint'] for n in LINKS if LINKS[n].get('joint')}
LINK_OF_JOINT = {LINKS[n]['joint']['name']: n for n in JOINT_OF}

def fk(q, base_p=(0,0,1.03), base_R=None, links=None):
    """returns dict link -> (R, p) in world"""
    if base_R is None: base_R = np.eye(3)
    T = {}
    for n in ORDER:
        L = LINKS[n]
        if L['parent'] is None:
            R = np.asarray(base_R,float); p = np.asarray(base_p,float)
        else:
            Rp, pp = T[L['parent']]
            pos, Rf = FIXED[n]
            R = Rp@Rf; p = pp + Rp@pos
            j = L.get('joint')
            if j:
                a = q.get(j['name'], 0.0)
                Rj = axang(j['axis_in_link'], a)
                anc = np.array(j['anchor_in_link'],float)
                p = p + R@(anc - Rj@anc)
                R = R@Rj
        T[n] = (R, p)
    return T

def point(T, name):
    P = POINTS[name]
    R, p = T[P['link']]
    return p + R@np.array(P['pos_in_link'],float)

def point_R(T, name):
    P = POINTS[name]
    R, p = T[P['link']]
    return R@qmat(P['quat_wxyz_in_link'])

def com(T):
    tot = 0; s = np.zeros(3)
    for n in ORDER:
        L = LINKS[n]; m = L['mass_kg']
        R, p = T[n]
        s += m*(p + R@np.array(L['com_in_link'],float)); tot += m
    return s/tot

def rot_err(Rcur, Rdes):
    E = Rdes@Rcur.T
    ang = np.arccos(np.clip((np.trace(E)-1)/2,-1,1))
    if ang < 1e-9: return np.zeros(3)
    v = np.array([E[2,1]-E[1,2], E[0,2]-E[2,0], E[1,0]-E[0,1]])
    return v/(2*np.sin(ang))*ang

def ik(q0, joints, tasks, base_p=(0,0,1.03), base_R=None, iters=100, lam=1e-3, limits=None, tol=1e-5, step=1.0):
    """tasks: list of (kind, name, target, weight): kind 'pos' for point position, 'rot' for point orientation (target 3x3),
       'lpos' link origin position, 'lrot' link orientation, 'com' (name ignored, target xy or xyz)"""
    q = dict(q0)
    def resid(qq):
        T = fk(qq, base_p, base_R)
        r = []
        for kind, name, tgt, w in tasks:
            if kind=='pos': r.append(w*(np.asarray(tgt)-point(T,name)))
            elif kind=='rot': r.append(w*rot_err(point_R(T,name), tgt))
            elif kind=='lpos': r.append(w*(np.asarray(tgt)-T[name][1]))
            elif kind=='lrot': r.append(w*rot_err(T[name][0], tgt))
            elif kind=='com':
                c = com(T); tgt=np.asarray(tgt); r.append(w*(tgt-c[:len(tgt)]))
        return np.concatenate(r)
    for it in range(iters):
        r = resid(q)
        if np.linalg.norm(r) < tol: break
        J = np.zeros((len(r), len(joints)))
        eps = 1e-5
        for i,j in enumerate(joints):
            qq = dict(q); qq[j] += eps
            J[:,i] = -(resid(qq)-r)/eps
        # solve J dq = -r  (resid = target - current; d resid/dq = -dcur/dq, J here = dcur/dq)
        dq = np.linalg.solve(J.T@J + lam*np.eye(len(joints)), J.T@r)
        for i,j in enumerate(joints):
            v = q[j] + step*dq[i]
            if limits is not None:
                lo,hi = limits[j]; v = min(max(v,lo+1e-3),hi-1e-3)
            q[j] = v
    return q, np.linalg.norm(resid(q))
'''
open('kin.py','w').write(code)
import kin, numpy as np
from robot_sdk import robot
o = robot.observe()
q = o['joint_pos']
T = kin.fk(q)
for p in ['left_sole','right_sole','left_sole_toe_out','right_sole_heel_out','left_palm','right_palm','right_hand_c','right_index_tip','right_thumb_tip']:
    print(p, kin.point(T,p).round(4))
print('com', kin.com(T).round(4))
for l in ['left_shoulder_pitch_link','left_shoulder_roll_link','head_yaw_link','head_pitch_link','torso_link','waist_yaw_link']:
    if l in T: print(l, T[l][1].round(3))
print([n for n in kin.ORDER if not n.startswith(('lh_','rh_'))])
print(kin.LINKS['head_pitch_link'] if 'head_pitch_link' in kin.LINKS else '')
# step a bit to see settling
for i in range(5):
    o = robot.step(5)
    print(o['time'], o['foot']['left']['force_N'], o['foot']['right']['force_N'], o['imu']['roll'], o['imu']['pitch'], o['foot']['left']['cop_xy_in_sole'], o['odometry'])

