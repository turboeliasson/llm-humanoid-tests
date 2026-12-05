import sys, os, json
sys.path.insert(0, os.getcwd())
import fk, ik, ctl, numpy as np
from robot_sdk import robot
G = json.load(open('grasp2.json')); Mc=np.array(G['Mc']); pp=np.array(G['pp'])
feet = {k: np.array(v) for k,v in json.load(open('feet.json')).items()}
cube = np.array([0.4114, -0.1644, 1.025])
json.dump(dict(cube=cube.tolist()), open('cube_feet.json','w'))
def handq(th, idx):
    return {'rh_right_thumb_CMC_FE':th[0],'rh_right_thumb_CMC_AA':th[1],'rh_right_thumb_MCP_FE':th[2],'rh_right_thumb_IP':th[3],
            'rh_right_index_MCP_FE':idx[0],'rh_right_index_PIP':idx[1],'rh_right_index_DIP':0.7*idx[1],
            'rh_right_middle_MCP_FE':idx[0],'rh_right_middle_PIP':idx[1],'rh_right_middle_DIP':0.7*idx[1]}
hq_open = handq(G['open_thumb'], G['open_idx']); hq_close = handq(G['thumb'], G['idx'])
th=G['thumb']; ix=G['idx']
hq_sq = handq((th[0]+0.15, th[1], th[2]+0.10, th[3]+0.1), (ix[0]+0.18, ix[1]+0.15))
u_h = Mc[:,0]; up_h = Mc[:,2]; R_wh = Mc.T
mid_f = (feet['left_sole'][:3,3]+feet['right_sole'][:3,3])/2
def solve(p, hq, x0=None):
    o = robot.observe(); q = dict(o['joint_pos']); q.update(hq)
    B0 = fk.base_from_feet(o['joint_pos'], feet)
    qq,B,sol = ik.solve(q, B0, feet, fk.T(R_wh, p-R_wh@pp), pp, mid_f[:2]+np.array([0.005,0]), x0=x0, u_h=u_h, up_h=up_h, w_up=0.5, w_waist=0.3)
    return {j: float(qq[j]) for j in ik.VARJ}
def pinch_meas(C):
    o = C.obs; B = fk.base_from_feet(o['joint_pos'], feet); X = fk.fk(o['joint_pos'], B)
    return (X['rh_right_hand_C_MC']@np.append(pp,1))[:3]
def touch(C): 
    t = C.obs['touch']['right']; return {k: round(v,2) for k,v in t.items()}
ctl.setup_gains()
C = ctl.Ctl()
print("pinch now", pinch_meas(C).round(4))
corr = np.zeros(3)
g = solve(cube+[0,0,0.04]); C.move(g, 2.0); C.hold(0.5)
e = pinch_meas(C) - (cube+[0,0,0.04]); print("mid error", e.round(4), "touch", touch(C))
corr[:2] = -e[:2]
g = solve(cube+[0,0,0.04]+corr); C.move(g, 1.0); C.hold(0.5)
e2 = pinch_meas(C) - (cube+[0,0,0.04]); print("mid error after corr", e2.round(4))
corr[:2] -= e2[:2]
# descend with touch monitoring
g = solve(cube+corr)
start = {j: C.target[j] for j in g}
N = 100; aborted=False
for i in range(1,N+1):
    s = i/N; s = 3*s*s-2*s*s*s
    for j in g: C.target[j] = start[j]+(g[j]-start[j])*s
    C.tick(1)
    t = C.obs['touch']['right']
    if max(t.values()) > 1.5:
        print("contact during descent at step", i, touch(C)); aborted=True; break
C.hold(0.5)
eg = pinch_meas(C) - cube; print("grasp-height error", eg.round(4), "touch", touch(C))
C.report(50)
img = robot.camera(); robot.show(img['rgb'][40:300,300:620], 'at grasp height')
np.save('img_g_rgb.npy', img['rgb']); np.save('img_g_depth.npy', img['depth_m'])
C.save()
json.dump(dict(corr=corr.tolist()), open('corr.json','w'))
if not aborted and np.linalg.norm(eg[:2])<0.008 and abs(eg[2])<0.008:
    # close hand
    start = {j: C.target[j] for j in hq_open}
    N=75
    for i in range(1,N+1):
        s=i/N
        for j in hq_sq: C.target[j] = start[j] + (hq_sq[j]-start[j])*s
        C.tick(1)
        if i%15==0: print("closing", i, touch(C))
    C.hold(0.6)
    tt = touch(C); print("after close", tt)
    print("finger q", {j.replace('rh_right_',''): round(C.obs['joint_pos'][j],3) for j in hq_sq})
    C.save()
    if tt['thumb']>0.3 and (tt['index']>0.3 or tt['middle']>0.3):
        g = solve(cube+corr+[0,0,0.05], hq_sq); C.move(g, 1.5); C.hold(0.5)
        print("after lift1 touch", touch(C), "pinch", pinch_meas(C).round(4))
        C.report(50)
        img = robot.camera(); robot.show(img['rgb'][40:300,300:620], 'lift1')
        C.save()
print("fall?", C.fall_check())

