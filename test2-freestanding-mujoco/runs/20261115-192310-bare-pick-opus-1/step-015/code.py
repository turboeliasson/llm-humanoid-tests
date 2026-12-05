import sys, os, json, time, itertools
sys.path.insert(0, os.getcwd())
import fk, ik, numpy as np
from robot_sdk import robot
inv = np.linalg.inv
cands = json.load(open('pinch_cands.json'))
G0 = json.load(open('grasp.json')); cube = np.array(G0['cube'])
c = cands[3]
fingerlinks = [L['name'] for L in fk.LINKS if L['name'].startswith('rh_right_')]
tips = ['right_thumb_tip','right_index_tip','right_middle_tip','right_ring_tip','right_pinky_tip']
def handq(th, idx):
    return {'rh_right_thumb_CMC_FE':th[0],'rh_right_thumb_CMC_AA':th[1],'rh_right_thumb_MCP_FE':th[2],'rh_right_thumb_IP':th[3],
            'rh_right_index_MCP_FE':idx[0],'rh_right_index_PIP':idx[1],'rh_right_index_DIP':0.7*idx[1],
            'rh_right_middle_MCP_FE':idx[0],'rh_right_middle_PIP':idx[1],'rh_right_middle_DIP':0.7*idx[1]}
tp = np.array(c['tp']); cp = np.array(c['cp']); u = (cp-tp)/np.linalg.norm(cp-tp)
up0 = np.array([-1.0,0,0]); up = up0 - up0.dot(u)*u; up/=np.linalg.norm(up)
Mc = np.stack([u, np.cross(up,u), up], axis=1); pp = (tp+cp)/2
def P_cube(hq):
    q = {j:0.0 for j in robot.JOINTS}; q.update(hq)
    X = fk.fk(q); Hi = inv(X['rh_right_hand_C_MC'])
    P = {n: Mc.T@((Hi@X[n])[:3,3]-pp) for n in fingerlinks}
    for t in tips: P[t] = Mc.T@((Hi@fk.point(X,t))[:3,3]-pp)
    return P
def bad(P, r=0.012):
    out=[]
    for n,p in P.items():
        if abs(p[0])<0.025+r and abs(p[1])<0.025+r and p[2]<0.025+r: out.append(n)
        if p[2] < -0.025+0.008: out.append(n+'_table')
    return out
hq_close = handq(c['thumb'], c['idx'])
P = P_cube(hq_close)
for n in tips+['rh_right_thumb_DP','rh_right_index_DP','rh_right_index_MP','rh_right_middle_DP']: print(n, P[n].round(3))
best=None
for a,b,c3,d,ia,ib in itertools.product([0.9,1.1,1.3,1.425],[-0.2,0,0.2],[-0.4,-0.2,-0.08],[0.0,0.4],[0.0,0.2,0.3],[0.0,0.3,0.5]):
    hq = handq((a,b,c3,d),(ia,ib)); P = P_cube(hq)
    if bad(P): continue
    th = P['right_thumb_tip']; ix = P['right_index_tip']; md = P['right_middle_tip']
    sc = abs(th[0]+0.05)+abs(ix[0]-0.05)+abs(md[0]-0.05)+0.5*abs(th[1])+0.5*abs(th[2])+0.3*abs(ix[2])
    if best is None or sc<best[0]: best=(sc,(a,b,c3,d),(ia,ib),th.round(3),ix.round(3),md.round(3))
print("open:", best)
hq_open = handq(best[1], best[2])
json.dump(dict(Mc=Mc.tolist(), pp=pp.tolist(), thumb=c['thumb'], idx=c['idx'], cube=cube.tolist(), open_thumb=list(best[1]), open_idx=list(best[2])), open('grasp2.json','w'))
obs = robot.observe(); qcur = dict(obs['joint_pos'])
B0 = fk.base_pose(obs); X0 = fk.fk(qcur, B0)
feet = {s: fk.point(X0, s) for s in ['left_sole','right_sole']}
for s in feet: feet[s][:3,:3] = np.eye(3)
mid = (feet['left_sole'][:3,3]+feet['right_sole'][:3,3])/2
u_h = Mc[:,0]; up_h = Mc[:,2]; R_wh = Mc.T
sols={}; xprev=None; ok=True
wps = [('raise', np.array([0.20,-0.24,1.22]), 0.05), ('pre', cube+[0,0,0.08], 0.5), ('mid', cube+[0,0,0.04], 0.5), ('grasp', cube, 0.5),
       ('lift1', cube+[0,0,0.05], 0.5), ('lift2', cube+[-0.04,0,0.10], 0.5), ('lift3', cube+[-0.07,0,0.14], 0.5)]
for name, p, wup in wps:
    qfix = dict(qcur); qfix.update(hq_close if name.startswith('lift') else hq_open)
    q,B,sol = ik.solve(qfix, B0, feet, fk.T(R_wh, p-R_wh@pp), pp, mid[:2], x0=xprev, u_h=u_h, up_h=up_h, w_up=wup, w_waist=0.3, w_ax=(0.1 if name=='raise' else 1.0))
    xprev = sol.x
    X = fk.fk(q,B); H = X['rh_right_hand_C_MC']; pw = (H@np.append(pp,1))[:3]
    perr = np.linalg.norm(pw-p); ax = H[:3,:3]@u_h; upv = H[:3,:3]@up_h; cc,_=fk.com(X)
    print(f"{name}: perr={perr*1000:.1f}mm ax={ax.round(2)} up={upv.round(2)} com-mid={(cc[:2]-mid[:2]).round(3)} arm={[round(float(q[j]),2) for j in ik.RARM]} waist_p={q['waist_pitch_joint']:.2f} hip={q['left_hip_pitch_joint']:.2f} knee={q['left_knee_joint']:.2f}")
    sols[name] = {j: float(q[j]) for j in ik.VARJ}
    if name!='raise' and (perr>0.003 or ax[0]<0.98): ok=False
json.dump(sols, open('ik_sols2.json','w'))
def path_check(qa, qb, hq, n=25):
    worst = 9
    for s in np.linspace(0,1,n):
        q = dict(qcur); q.update({j: qa[j]+(qb[j]-qa[j])*s for j in ik.VARJ}); q.update(hq)
        X = fk.fk(q, B0)
        pts = [X[ln][:3,3] for ln in ['right_wrist_roll_link','right_wrist_yaw_link','rh_right_hand_C_MC','right_elbow_link']] + [fk.point(X,t)[:3,3] for t in tips] + [X[n][:3,3] for n in fingerlinks]
        for p in pts:
            if p[0] > 0.26: worst = min(worst, p[2]-1.0)
    return worst
qc = {j: qcur[j] for j in ik.VARJ}
p1 = path_check(qc, sols['raise'], hq_open); p2 = path_check(sols['raise'], sols['pre'], hq_open)
print("path cur->raise", round(p1,3), "raise->pre", round(p2,3))
if p1 < 0.03 or p2 < 0.05: ok=False
print("OK", ok)
if ok:
    import ctl
    ctl.setup_gains()
    C = ctl.Ctl()
    C.move(hq_open, 1.0)
    g = dict(sols['raise']); C.move(g, 3.0)
    g = dict(sols['pre']); C.move(g, 3.0)
    C.hold(1.0)
    C.report(50)
    o = C.obs
    B = fk.base_pose(o); X = fk.fk(o['joint_pos'], B)
    pw = (X['rh_right_hand_C_MC']@np.append(pp,1))[:3]
    print("measured pinch (FK)", pw.round(4), "target", (cube+[0,0,0.08]).round(4))
    print("arm tgt ", [round(C.target[j],3) for j in ctl.RARM]); print("arm meas", [round(o['joint_pos'][j],3) for j in ctl.RARM])
    img = robot.camera(); robot.show(img['rgb'], 'pre')
    np.save('img_pre_rgb.npy', img['rgb']); np.save('img_pre_depth.npy', img['depth_m'])
    C.save(); print("fall?", C.fall_check())

