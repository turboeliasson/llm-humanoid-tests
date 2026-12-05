import sys, os, json, time, itertools
sys.path.insert(0, os.getcwd())
import fk, numpy as np
from scipy.spatial.transform import Rotation as Rot
from robot_sdk import robot
inv = np.linalg.inv
src = open('ik.py').read()
if 'u_h=None' not in src:
    src = src.replace("w_leg=0.5):", "w_leg=0.5, u_h=None, up_h=None, w_ax=1.0, w_up=0.15, w_waist=1.0):")
    src = src.replace("        r += list(w_ori*Rot.from_matrix(hand_T[:3,:3].T @ H[:3,:3]).as_rotvec())",
"""        if u_h is None:
            r += list(w_ori*Rot.from_matrix(hand_T[:3,:3].T @ H[:3,:3]).as_rotvec())
        else:
            r += list(w_ax*(H[:3,:3]@u_h - np.array([1.0,0,0])))
            r += list(w_up*(H[:3,:3]@up_h - np.array([0,0,1.0])))
        r += [w_waist*q['waist_pitch_joint'], w_waist*q['left_hip_yaw_joint'], w_waist*q['right_hip_yaw_joint']]""")
    open('ik.py','w').write(src)
import ik
G = json.load(open('grasp.json')); Mc = np.array(G['Mc']); pp = np.array(G['pp']); cube = np.array(G['cube'])
u_h = Mc[:,0]; up_h = Mc[:,2]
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
def clearance_bad(P, r=0.012):
    bad=[]
    for n,p in P.items():
        if abs(p[0])<0.025+r and abs(p[1])<0.025+r and p[2]<0.025+r: bad.append(n)
        if p[2] < -0.025+0.008: bad.append(n+'_table')
    return bad
best=None
for a,b,c3,d in itertools.product([0.8,1.0,1.2,1.4,1.66],[-0.3,0,0.3],[-0.5,-0.3,-0.1],[0.0,0.3]):
    hq = handq((a,b,c3,d),(0.0,0.4)); P = pts_cube(hq)
    if clearance_bad(P): continue
    th = P['right_thumb_tip']
    sc = abs(th[0]+0.05)+abs(th[1]-0.0)*0.7+abs(th[2]-0.0)*0.5
    if best is None or sc<best[0]: best=(sc,(a,b,c3,d),th.round(3))
print("best open thumb", best)
open_thumb = best[1]; open_idx=(0.0,0.4)
json.dump(dict(open_thumb=list(open_thumb), open_idx=list(open_idx)), open('preshape.json','w'))
hq_open = handq(open_thumb, open_idx); hq_close = handq(G['thumb'], G['idx'])
obs = robot.observe()
qcur = dict(obs['joint_pos'])
B0 = fk.base_pose(obs); X0 = fk.fk(qcur, B0)
feet = {s: fk.point(X0, s) for s in ['left_sole','right_sole']}
for s in feet: feet[s][:3,:3] = np.eye(3)
mid = (feet['left_sole'][:3,3]+feet['right_sole'][:3,3])/2
R_wh = Mc.T
def hand_T_for(p): return fk.T(R_wh, p - R_wh@pp)
sols = {}; xprev=None; ok=True
for name, p in [('pre', cube+np.array([0,0,0.12])), ('mid', cube+np.array([0,0,0.06])), ('grasp', cube), ('lift', cube+np.array([0,0,0.16]))]:
    qfix = dict(qcur); qfix.update(hq_open if name!='lift' else hq_close)
    q, B, sol = ik.solve(qfix, B0, feet, hand_T_for(p), pp, mid[:2], x0=xprev, u_h=u_h, up_h=up_h)
    xprev = sol.x
    X = fk.fk(q, B); H = X['rh_right_hand_C_MC']; pw = (H@np.append(pp,1))[:3]
    ax = H[:3,:3]@u_h; up = H[:3,:3]@up_h
    cc,_ = fk.com(X)
    perr = np.linalg.norm(pw-p)
    print(f"{name}: cost={sol.cost:.2e} perr={perr*1000:.1f}mm axis={ax.round(3)} up={up.round(3)} com-mid={(cc[:2]-mid[:2]).round(3)}")
    print("   ", {j: round(float(q[j]),3) for j in ik.VARJ if not j.startswith(('left_hip_roll','right_hip_roll','left_ankle_roll','right_ankle_roll'))})
    sols[name] = {j: float(q[j]) for j in ik.VARJ}
    if perr>0.005 or ax[0]<0.97: ok=False
json.dump(sols, open('ik_sols.json','w'))
def path_check(qa, qb, n=25):
    worst = 9
    for s in np.linspace(0,1,n):
        q = dict(qcur); q.update({j: qa[j]+(qb[j]-qa[j])*s for j in ik.VARJ}); q.update(hq_open)
        X = fk.fk(q, B0)
        pts = [X[ln][:3,3] for ln in ['right_wrist_roll_link','right_wrist_yaw_link','rh_right_hand_C_MC','right_elbow_link']] + [fk.point(X,t)[:3,3] for t in tips]
        for p in pts:
            if p[0] > 0.27: worst = min(worst, p[2]-1.0)
    return worst
qc = {j: qcur[j] for j in ik.VARJ}
pc = path_check(qc, sols['pre']); print("path cur->pre min height above table:", pc)
if pc < 0.04: ok=False
print("OK to move:", ok)
if ok:
    import ctl
    ctl.setup_gains()
    c = ctl.Ctl()
    goal = dict(sols['pre']); goal.update(hq_open)
    # first hand preshape (fast, safe), then arm
    c.move(hq_open, 1.0)
    c.move(goal, 4.0)
    c.hold(1.5)
    c.report(25)
    o = c.obs
    B = fk.base_pose(o); X = fk.fk(o['joint_pos'], B)
    pw = (X['rh_right_hand_C_MC']@np.append(pp,1))[:3]
    print("measured pinch point (FK)", pw.round(4), "target", (cube+[0,0,0.12]).round(4))
    for j in ctl.RARM+ctl.WAIST: print(f"  {j:28s} tgt={c.target[j]:+.3f} meas={o['joint_pos'][j]:+.3f} tau={o['joint_torque'][j]:+.1f}")
    img = robot.camera(); robot.show(img['rgb'], 'pre')
    np.save('img_pre_rgb.npy', img['rgb']); np.save('img_pre_depth.npy', img['depth_m'])
    c.save()
    print("fall?", c.fall_check())

