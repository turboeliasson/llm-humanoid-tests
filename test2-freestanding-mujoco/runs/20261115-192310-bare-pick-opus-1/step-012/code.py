import sys, os, json, time
sys.path.insert(0, os.getcwd())
# --- gravity compensation in fk
add = r'''

_CHILDREN = {}
for _L in LINKS:
    _CHILDREN.setdefault(_L['parent'], []).append(_L['name'])
def _subtree(n):
    out=[n]
    for c in _CHILDREN.get(n, []): out += _subtree(c)
    return out
JOINT_LINK = {L['joint']['name']: L['name'] for L in LINKS if L.get('joint')}
SUBTREE = {j: _subtree(l) for j,l in JOINT_LINK.items()}
def grav_torque(X, joints, extra=None):
    """motor torque needed to hold subtree against gravity. X must be world-aligned."""
    g = np.array([0,0,-9.81]); out = {}
    for j in joints:
        ln = JOINT_LINK[j]; L = BYNAME[ln]; M = X[ln]
        anc = M[:3,:3]@np.array(L['joint']['anchor_in_link']) + M[:3,3]
        ax = M[:3,:3]@np.array(L['joint']['axis_in_link'])
        t = np.zeros(3)
        for n in SUBTREE[j]:
            Ln = BYNAME[n]; m = Ln.get('mass_kg',0) or 0
            if m==0: continue
            cw = X[n][:3,:3]@np.array(Ln['com_in_link']) + X[n][:3,3]
            t += np.cross(cw-anc, m*g)
        if extra:
            for (ln2, pw, m) in extra:
                if ln2 in SUBTREE[j]: t += np.cross(pw-anc, m*g)
        out[j] = -float(ax@t)
    return out
'''
s = open('fk.py').read()
if 'def grav_torque' not in s: open('fk.py','w').write(s+add)
# --- ctl: add gravity comp + arm gains
c = open('ctl.py').read()
if 'GRAVJ' not in c:
    c = c.replace("MASS = 74.578", "MASS = 74.578\nGRAVJ = None")
    c = c.replace("        tau.update(self.extra_tau)\n        return tau", "        if self.gravcomp:\n            g = fk.grav_torque(X, WAIST+RARM+LARM+HEAD)\n            for j,v in g.items(): tau[j] = float(np.clip(v, -0.9*robot.max_torque[j], 0.9*robot.max_torque[j]))\n        tau.update(self.extra_tau)\n        return tau")
    c = c.replace("    for j in WAIST: kp[j]=1500; kd[j]=50\n", "    for j in WAIST: kp[j]=1500; kd[j]=50\n    for j in RARM+LARM:\n        if 'wrist' in j: kp[j]=120; kd[j]=4\n        else: kp[j]=500; kd[j]=25\n    for j in RHAND:\n        if any(k in j for k in ['PIP','DIP','IP']): kp[j]=2.5; kd[j]=0.08\n        else: kp[j]=8.0; kd[j]=0.3\n")
    c = c.replace("self.cs_prev=None; self.p_des=0.0", "self.cs_prev=None; self.p_des=0.0; self.gravcomp=True")
    open('ctl.py','w').write(c)
import importlib, fk, ik, numpy as np
from scipy.spatial.transform import Rotation as Rot
from robot_sdk import robot
inv = np.linalg.inv
# improve IK regularisation: legs toward nominal + symmetry
src = open('ik.py').read()
if 'w_leg' not in src:
    src = src.replace("def solve(qfix, base0, feet, hand_T, hand_pp, com_xy, w_ori=0.3, w_com=3.0, qnom=None, w_reg=0.02, x0=None):",
                      "def solve(qfix, base0, feet, hand_T, hand_pp, com_xy, w_ori=0.3, w_com=3.0, qnom=None, w_reg=0.02, x0=None, w_leg=0.5):")
    src = src.replace("        r += [0.3*(q['waist_roll_joint'])",
        "        for jj,v in [('hip_pitch_joint',-0.25),('knee_joint',0.5)]:\n            for sd in ['left_','right_']: r.append(w_leg*(q[sd+jj]-v))\n        r += [1.0*(q['left_knee_joint']-q['right_knee_joint']), 1.0*(q['left_hip_pitch_joint']-q['right_hip_pitch_joint'])]\n        r += [0.3*(q['waist_roll_joint'])")
    open('ik.py','w').write(src)
importlib.reload(ik)
G = json.load(open('grasp.json')); Mc = np.array(G['Mc']); pp = np.array(G['pp']); cube = np.array(G['cube'])
obs = robot.observe()
qcur = dict(obs['joint_pos'])
B0 = fk.base_pose(obs); X0 = fk.fk(qcur, B0)
feet = {s: fk.point(X0, s) for s in ['left_sole','right_sole']}
for s in feet: feet[s][:3,:3] = np.eye(3)
mid = (feet['left_sole'][:3,3]+feet['right_sole'][:3,3])/2
def handq(th, idx):
    return {'rh_right_thumb_CMC_FE':th[0],'rh_right_thumb_CMC_AA':th[1],'rh_right_thumb_MCP_FE':th[2],'rh_right_thumb_IP':th[3],
            'rh_right_index_MCP_FE':idx[0],'rh_right_index_PIP':idx[1],'rh_right_index_DIP':0.7*idx[1],
            'rh_right_middle_MCP_FE':idx[0],'rh_right_middle_PIP':idx[1],'rh_right_middle_DIP':0.7*idx[1]}
fingerlinks = [L['name'] for L in fk.LINKS if L['name'].startswith('rh_right_')]
tips = ['right_thumb_tip','right_index_tip','right_middle_tip','right_ring_tip','right_pinky_tip']
def pts_cube(hq):
    q = {j:0.0 for j in robot.JOINTS}; q.update(hq)
    X = fk.fk(q); Hi = inv(X['rh_right_hand_C_MC'])
    P = {n: Mc.T@((Hi@X[n])[:3,3]-pp) for n in fingerlinks}
    for t in tips: P[t] = Mc.T@((Hi@fk.point(X,t))[:3,3]-pp)
    return P
def clearance_ok(P, r=0.012):
    bad=[]
    for n,p in P.items():
        if abs(p[0])<0.025+r and abs(p[1])<0.025+r and p[2]<0.025+r: bad.append((n,p.round(3)))
        if p[2] < -0.025+0.008: bad.append((n,'table',p.round(3)))
    return bad
# search an open pre-shape
best=None
for a in [1.0,1.2,1.4,1.66]:
    for c3 in [-0.4,-0.2,0.0]:
        for d in [0.0,0.2]:
            for ia in [0.0,-0.15]:
                for ib in [0.0,0.2,0.4]:
                    hq = handq((a,0.3,c3,d),(ia,ib)); P = pts_cube(hq)
                    if not clearance_ok(P):
                        th = P['right_thumb_tip']; ix = P['right_index_tip']
                        sc = abs(th[0]+0.045)+abs(ix[0]-0.045)+abs(th[2])+abs(ix[2])
                        if best is None or sc<best[0]: best=(sc,(a,0.3,c3,d),(ia,ib),th.round(3),ix.round(3))
print("open preshape", best)
hq_close = handq(G['thumb'], G['idx'])
print("grasp-config clearance problems (expected: only tips touching):", clearance_ok(pts_cube(hq_close), r=0.0))
json.dump(dict(open_thumb=list(best[1]), open_idx=list(best[2])), open('preshape.json','w'))
hq_open = handq(best[1], best[2])
R_wh = Mc.T
def hand_T_for(p): return fk.T(R_wh, p - R_wh@pp)
sols = {}
xprev=None
for name, p in [('raise', np.array([0.18,-0.25,1.25])), ('pre', cube+np.array([0,0,0.12])), ('mid', cube+np.array([0,0,0.06])), ('grasp', cube), ('lift', cube+np.array([0,0,0.16]))]:
    qfix = dict(qcur); qfix.update(hq_open if name!='lift' else hq_close)
    t0=time.time()
    w_ori = 0.05 if name=='raise' else 0.3
    q, B, sol = ik.solve(qfix, B0, feet, hand_T_for(p), pp, mid[:2], w_ori=w_ori, x0=xprev)
    xprev = sol.x
    X = fk.fk(q, B); H = X['rh_right_hand_C_MC']; pw = (H@np.append(pp,1))[:3]
    oe = np.degrees(np.linalg.norm(Rot.from_matrix(R_wh.T@H[:3,:3]).as_rotvec()))
    cc,_ = fk.com(X)
    print(f"{name}: cost={sol.cost:.2e} pinch={pw.round(3)} tgt={p.round(3)} ori_err={oe:.1f}deg com-mid={(cc[:2]-mid[:2]).round(3)} base={B[:3,3].round(3)} t={time.time()-t0:.1f}s")
    print("   ", {j: round(q[j],3) for j in ik.VARJ})
    sols[name] = {j: float(q[j]) for j in ik.VARJ}
json.dump(sols, open('ik_sols.json','w'))
# check path cur->raise->pre for table collision (min hand z when x>0.28)
def path_check(qa, qb, n=20):
    worst = 9
    for s in np.linspace(0,1,n):
        q = dict(qcur); q.update({j: qa[j]+(qb[j]-qa[j])*s for j in ik.VARJ})
        X = fk.fk(q, B0)
        for ln in ['right_wrist_roll_link','right_wrist_yaw_link','rh_right_hand_C_MC','right_elbow_link']+[t for t in []]:
            p = X[ln][:3,3]
            if p[0] > 0.27: worst = min(worst, p[2]-1.0)
        for t in tips:
            p = fk.point(X,t)[:3,3]
            if p[0] > 0.27: worst = min(worst, p[2]-1.0)
    return worst
qc = {j: qcur[j] for j in ik.VARJ}
print("path cur->raise min height above table (x>0.27):", path_check(qc, sols['raise']))
print("path raise->pre:", path_check(sols['raise'], sols['pre']))

