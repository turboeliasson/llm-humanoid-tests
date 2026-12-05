import sys, os, json, time, itertools
sys.path.insert(0, os.getcwd())
import fk, ik, numpy as np
from robot_sdk import robot
inv = np.linalg.inv
cands = json.load(open('pinch_cands.json'))
G = json.load(open('grasp.json')); cube = np.array(G['cube'])
fingerlinks = [L['name'] for L in fk.LINKS if L['name'].startswith('rh_right_')]
tips = ['right_thumb_tip','right_index_tip','right_middle_tip','right_ring_tip','right_pinky_tip']
def handq(th, idx):
    return {'rh_right_thumb_CMC_FE':th[0],'rh_right_thumb_CMC_AA':th[1],'rh_right_thumb_MCP_FE':th[2],'rh_right_thumb_IP':th[3],
            'rh_right_index_MCP_FE':idx[0],'rh_right_index_PIP':idx[1],'rh_right_index_DIP':0.7*idx[1],
            'rh_right_middle_MCP_FE':idx[0],'rh_right_middle_PIP':idx[1],'rh_right_middle_DIP':0.7*idx[1]}
def frame(c, phi=0.0):
    tp = np.array(c['tp']); cp = np.array(c['cp']); u = (cp-tp)/np.linalg.norm(cp-tp)
    up0 = np.array([-1.0,0,0]); up = up0 - up0.dot(u)*u; up/=np.linalg.norm(up)
    Y = np.cross(up, u)
    up2 = np.cos(phi)*up + np.sin(phi)*Y; Y2 = np.cross(up2,u)
    return np.stack([u, Y2, up2], axis=1), (tp+cp)/2
def bad(hq, Mc, pp, r=0.010):
    q = {j:0.0 for j in robot.JOINTS}; q.update(hq)
    X = fk.fk(q); Hi = inv(X['rh_right_hand_C_MC'])
    P = {n: Mc.T@((Hi@X[n])[:3,3]-pp) for n in fingerlinks}
    for t in tips: P[t] = Mc.T@((Hi@fk.point(X,t))[:3,3]-pp)
    out=[]
    for n,p in P.items():
        if n in ('right_thumb_tip','right_index_tip','right_middle_tip','rh_right_thumb_DP','rh_right_index_DP','rh_right_middle_DP'): 
            if abs(p[0])<0.02 and abs(p[1])<0.02 and p[2]<0.02: out.append(n)
            continue
        if abs(p[0])<0.025+r and abs(p[1])<0.025+r and p[2]<0.025+r: out.append(n)
        if p[2] < -0.025+0.008: out.append(n+'_table')
    return out
obs = robot.observe(); qcur = dict(obs['joint_pos'])
B0 = fk.base_pose(obs); X0 = fk.fk(qcur, B0)
feet = {s: fk.point(X0, s) for s in ['left_sole','right_sole']}
for s in feet: feet[s][:3,:3] = np.eye(3)
mid = (feet['left_sole'][:3,3]+feet['right_sole'][:3,3])/2
def margin(q):
    m = 9
    for j in ik.RARM: m = min(m, q[j]-ik.LIM[j][0], ik.LIM[j][1]-q[j])
    return m
results=[]
seen=set()
t0=time.time()
for ci,c in enumerate(cands[:25]):
    key=(tuple(np.round(c['thumb'],2)),tuple(np.round(c['idx'],2)))
    if key in seen: continue
    seen.add(key)
    for phi in [0.0, 0.35, -0.35]:
        Mc, pp = frame(c, phi)
        hq = handq(c['thumb'], c['idx'])
        b = bad(hq, Mc, pp)
        if b: continue
        u_h = Mc[:,0]; up_h = Mc[:,2]
        R_wh = Mc.T
        worst = 9; tot=0; okk=True
        for name,dz in [('lift',0.16),('grasp',0.0)]:
            p = cube+np.array([0,0,dz])
            qfix = dict(qcur); qfix.update(hq)
            q,B,sol = ik.solve(qfix, B0, feet, fk.T(R_wh, p-R_wh@pp), pp, mid[:2], u_h=u_h, up_h=up_h, w_up=0.5, w_waist=0.3)
            X = fk.fk(q,B); pw = (X['rh_right_hand_C_MC']@np.append(pp,1))[:3]
            perr = np.linalg.norm(pw-p); ax = X['rh_right_hand_C_MC'][:3,:3]@u_h; upv = X['rh_right_hand_C_MC'][:3,:3]@up_h
            worst = min(worst, margin(q)); tot += sol.cost
            if perr>0.003 or ax[0]<0.98 or upv[2]<0.9: okk=False
            if name=='lift': ql=q
        results.append((okk, worst, tot, ci, phi, c['thumb'], c['idx'], c['sep'], {j: round(float(ql[j]),2) for j in ik.RARM+['waist_pitch_joint']}))
        if time.time()-t0 > 600: break
results.sort(key=lambda r: (not r[0], -r[1]))
for r in results[:12]: print(r)
json.dump([dict(ok=r[0], margin=r[1], cost=r[2], ci=r[3], phi=r[4]) for r in results], open('cand_ik.json','w'))

