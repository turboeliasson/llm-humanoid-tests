import sys, os, json
sys.path.insert(0, os.getcwd())
import fk, ik, numpy as np
from robot_sdk import robot
inv = np.linalg.inv
G = json.load(open('grasp2.json')); Mc=np.array(G['Mc']); pp=np.array(G['pp']); cube=np.array(G['cube'])
sols = json.load(open('ik_sols2.json'))
tips = ['right_thumb_tip','right_index_tip','right_middle_tip','right_ring_tip','right_pinky_tip']
fingerlinks = [L['name'] for L in fk.LINKS if L['name'].startswith('rh_right_')]
def handq(th, idx):
    return {'rh_right_thumb_CMC_FE':th[0],'rh_right_thumb_CMC_AA':th[1],'rh_right_thumb_MCP_FE':th[2],'rh_right_thumb_IP':th[3],
            'rh_right_index_MCP_FE':idx[0],'rh_right_index_PIP':idx[1],'rh_right_index_DIP':0.7*idx[1],
            'rh_right_middle_MCP_FE':idx[0],'rh_right_middle_PIP':idx[1],'rh_right_middle_DIP':0.7*idx[1]}
hq_open = handq(G['open_thumb'], G['open_idx'])
obs = robot.observe(); qcur = dict(obs['joint_pos'])
B0 = fk.base_pose(obs); X0 = fk.fk(qcur, B0)
feet = {s: fk.point(X0, s) for s in ['left_sole','right_sole']}
for s in feet: feet[s][:3,:3] = np.eye(3)
mid = (feet['left_sole'][:3,3]+feet['right_sole'][:3,3])/2
u_h = Mc[:,0]; up_h = Mc[:,2]; R_wh = Mc.T
p = np.array([0.14,-0.25,1.24])
qfix = dict(qcur); qfix.update(hq_open)
q,B,sol = ik.solve(qfix, B0, feet, fk.T(R_wh, p-R_wh@pp), pp, mid[:2], u_h=u_h, up_h=up_h, w_up=0.05, w_waist=0.3, w_ax=0.1)
sols['raise'] = {j: float(q[j]) for j in ik.VARJ}
print("raise arm", [round(float(q[j]),2) for j in ik.RARM])
json.dump(sols, open('ik_sols2.json','w'))
def path_check(qa, qb, hq, n=30):
    worst = 9
    for s in np.linspace(0,1,n):
        q = dict(qcur); q.update({j: qa[j]+(qb[j]-qa[j])*s for j in ik.VARJ}); q.update(hq)
        X = fk.fk(q, B0)
        pts = [X[ln][:3,3] for ln in ['right_wrist_roll_link','right_wrist_yaw_link','rh_right_hand_C_MC','right_elbow_link']] + [fk.point(X,t)[:3,3] for t in tips] + [X[n][:3,3] for n in fingerlinks]
        for pt in pts:
            if pt[0] > 0.26: worst = min(worst, pt[2]-1.0)
    return worst
qc = {j: qcur[j] for j in ik.VARJ}
p1 = path_check(qc, sols['raise'], hq_open); p2 = path_check(sols['raise'], sols['pre'], hq_open)
print("path cur->raise", round(p1,3), "raise->pre", round(p2,3))
if p1 > 0.015 and p2 > 0.05:
    import ctl
    ctl.setup_gains()
    C = ctl.Ctl()
    C.move(hq_open, 1.0)
    C.move(dict(sols['raise']), 3.0)
    C.move(dict(sols['pre']), 3.0)
    C.hold(1.0)
    C.report(50)
    o = C.obs
    B = fk.base_pose(o); X = fk.fk(o['joint_pos'], B)
    pw = (X['rh_right_hand_C_MC']@np.append(pp,1))[:3]
    print("measured pinch (FK)", pw.round(4), "target", (cube+[0,0,0.08]).round(4))
    print("arm tgt ", [round(C.target[j],3) for j in ctl.RARM]); print("arm meas", [round(o['joint_pos'][j],3) for j in ctl.RARM])
    print("legs meas", {j: round(o['joint_pos'][j],3) for j in ['left_hip_pitch_joint','left_knee_joint','left_ankle_pitch_joint','waist_pitch_joint']})
    img = robot.camera(); robot.show(img['rgb'], 'pre')
    np.save('img_pre_rgb.npy', img['rgb']); np.save('img_pre_depth.npy', img['depth_m'])
    C.save(); print("fall?", C.fall_check())
else:
    print("path not ok")

