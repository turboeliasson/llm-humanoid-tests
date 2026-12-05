import sys, os, json, time
sys.path.insert(0, os.getcwd())
ik_src = r'''
import sys, os, json, numpy as np
sys.path.insert(0, os.getcwd())
import fk
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
LEGJ = [s+j for s in ['left_','right_'] for j in ['hip_pitch_joint','hip_roll_joint','hip_yaw_joint','knee_joint','ankle_pitch_joint','ankle_roll_joint']]
WAIST = ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
RARM = ['right_shoulder_pitch_joint','right_shoulder_roll_joint','right_shoulder_yaw_joint','right_elbow_joint','right_wrist_roll_joint','right_wrist_pitch_joint','right_wrist_yaw_joint']
VARJ = LEGJ + WAIST + RARM
LIM = {L['joint']['name']: L['joint']['range_rad'] for L in fk.LINKS if L.get('joint')}

def unpack(x, qfix):
    q = dict(qfix)
    for i,j in enumerate(VARJ): q[j] = x[6+i]
    B = fk.T(Rot.from_rotvec(x[3:6]).as_matrix(), x[:3])
    return q, B

def solve(qfix, base0, feet, hand_T, hand_pp, com_xy, w_ori=0.3, w_com=3.0, qnom=None, w_reg=0.02, x0=None):
    """hand_T: desired 4x4 world pose of the hand frame (rh_right_hand_C_MC)."""
    qnom = qnom or qfix
    if x0 is None:
        x0 = np.concatenate([base0[:3,3], Rot.from_matrix(base0[:3,:3]).as_rotvec(), [qfix[j] for j in VARJ]])
    lo = np.concatenate([[-np.inf]*6, [LIM[j][0]+1e-3 for j in VARJ]])
    hi = np.concatenate([[np.inf]*6, [LIM[j][1]-1e-3 for j in VARJ]])
    x0 = np.clip(x0, lo+1e-6, hi-1e-6)
    ppw = hand_T @ np.append(hand_pp,1)
    def res(x):
        q, B = unpack(x, qfix)
        X = fk.fk(q, B)
        r = []
        for s in ['left_sole','right_sole']:
            P = fk.point(X, s)
            r += list(10*(P[:3,3]-feet[s][:3,3]))
            r += list(3*Rot.from_matrix(feet[s][:3,:3].T @ P[:3,:3]).as_rotvec())
        H = X['rh_right_hand_C_MC']
        pw = H @ np.append(hand_pp,1)
        r += list(10*(pw[:3]-ppw[:3]))
        r += list(w_ori*Rot.from_matrix(hand_T[:3,:3].T @ H[:3,:3]).as_rotvec())
        c,_ = fk.com(X)
        r += list(w_com*(c[:2]-com_xy))
        r += list(w_reg*np.array([x[6+i]-qnom[j] for i,j in enumerate(VARJ)]))
        r += [0.3*(q['waist_roll_joint']), 0.3*q['waist_yaw_joint'], 0.3*(q['left_hip_yaw_joint']), 0.3*q['right_hip_yaw_joint']]
        return np.array(r)
    sol = least_squares(res, x0, bounds=(lo,hi), x_scale=1.0, max_nfev=400)
    q, B = unpack(sol.x, qfix)
    return q, B, sol
'''
open('ik.py','w').write(ik_src)
import fk, ik, numpy as np
from robot_sdk import robot
from scipy.spatial.transform import Rotation as Rot
inv = np.linalg.inv
obs = robot.observe()
qcur = dict(obs['joint_pos'])
B0 = fk.base_pose(obs); X0 = fk.fk(qcur, B0)
feet = {s: fk.point(X0, s) for s in ['left_sole','right_sole']}
for s in feet: feet[s][:3,:3] = np.eye(3); 
mid = (feet['left_sole'][:3,3]+feet['right_sole'][:3,3])/2
print("feet", feet['left_sole'][:3,3], feet['right_sole'][:3,3], "mid", mid)
cands = json.load(open('pinch_cands.json'))
cube = np.array([0.3976, -0.172, 1.025])
# hand finger q for candidate
def handq(th, idx, ring=(0,0)):
    return {'rh_right_thumb_CMC_FE':th[0],'rh_right_thumb_CMC_AA':th[1],'rh_right_thumb_MCP_FE':th[2],'rh_right_thumb_IP':th[3],
            'rh_right_index_MCP_FE':idx[0],'rh_right_index_PIP':idx[1],'rh_right_index_DIP':0.7*idx[1],
            'rh_right_middle_MCP_FE':idx[0],'rh_right_middle_PIP':idx[1],'rh_right_middle_DIP':0.7*idx[1]}
fingerlinks = [L['name'] for L in fk.LINKS if L['name'].startswith('rh_right_')]
tips = ['right_thumb_tip','right_index_tip','right_middle_tip','right_ring_tip','right_pinky_tip']
def cube_frame(c):
    tp = np.array(c['tp']); cp = np.array(c['cp']); u = (cp-tp)/np.linalg.norm(cp-tp)
    up0 = np.array([-1.0,0,0]); up = up0 - up0.dot(u)*u; up/=np.linalg.norm(up)
    Y = np.cross(up, u)
    Mc = np.stack([u, Y, up], axis=1)  # columns in hand coords
    return Mc, (tp+cp)/2
def hand_points_cube(q, Mc, pp):
    X = fk.fk(q); H = X['rh_right_hand_C_MC']; Hi = inv(H)
    pts = {}
    for n in fingerlinks: pts[n] = Mc.T @ ((Hi@X[n])[:3,3] - pp)
    for t in tips: pts[t] = Mc.T @ ((Hi@fk.point(X,t))[:3,3] - pp)
    pts['hand_origin'] = Mc.T @ (-pp)
    return pts
c = cands[0]
Mc, pp = cube_frame(c)
print("pp in hand", pp.round(4), "Mc\n", Mc.round(3))
qh = {j:0.0 for j in robot.JOINTS}; qh.update(handq(c['thumb'], c['idx']))
pts = hand_points_cube(qh, Mc, pp)
print("--- grasp config, points in cube frame (x=pinch axis, z=up); cube is |x|,|y|,|z|<0.025, table z=-0.025")
for n,p in pts.items():
    flag = ' INSIDE' if np.all(np.abs(p)<0.03) else ''
    print(f"{n:28s} {p.round(3)}{flag}")
json.dump(dict(Mc=Mc.tolist(), pp=pp.tolist(), thumb=c['thumb'], idx=c['idx'], cube=cube.tolist()), open('grasp.json','w'))
# IK for grasp pose
R_wh = Mc.T
hand_T = fk.T(R_wh, cube - R_wh@pp)
qfix = dict(qcur); qfix.update(qh)
t0=time.time()
q, B, sol = ik.solve(qfix, B0, feet, hand_T, pp, mid[:2]+np.array([0.0,0.0]))
print("ik time", time.time()-t0, "cost", sol.cost, "status", sol.status)
X = fk.fk(q, B)
H = X['rh_right_hand_C_MC']; print("pinch world", (H@np.append(pp,1))[:3].round(4), "target", cube)
print("ori err deg", np.degrees(np.linalg.norm(Rot.from_matrix(hand_T[:3,:3].T@H[:3,:3]).as_rotvec())))
c_,_ = fk.com(X); print("com", c_.round(3), "mid", mid.round(3))
print("base", B[:3,3].round(3), Rot.from_matrix(B[:3,:3]).as_euler('xyz').round(3))
for j in ik.VARJ: print(f"  {j:28s} {q[j]:+.3f}  (cur {qcur[j]:+.3f}) lim {np.round(ik.LIM[j],2)}")
for s in ['left_sole','right_sole']: print(s, fk.point(X,s)[:3,3].round(4))
json.dump({j:q[j] for j in ik.VARJ}, open('ik_grasp.json','w'))

