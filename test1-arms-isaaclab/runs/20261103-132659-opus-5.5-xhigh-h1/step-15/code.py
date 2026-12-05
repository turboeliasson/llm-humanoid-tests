from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import time
t0=time.time()
AJ = ARM_JOINTS["right"]
MID_H = np.array([0.08095,0.00941,0.12233]); D_H = np.array([0.4944,0.0898,-0.8646])
SOL = {"PRE": [-1.4538,-0.4445,-0.2139,1.0752,-0.9011,-0.1837,0.6549],
 "HOVER": [-1.4562,-0.4015,-0.22,1.2122,-1.0951,-0.239,0.4937],
 "D1": [-1.5012,-0.3593,-0.2048,1.37,-1.2836,-0.2211,0.3349],
 "GRASP": [-1.5306,-0.2366,-0.1058,1.4681,-1.511,-0.0213,0.1911]}
o = robot.observe(); q0 = dict(o["joint_pos"])
SHZ = kin.position(q0,"right_shoulder_pitch_link",(0,0,0))[2]
def qof(x, qb=None):
    qq=dict(q0 if qb is None else qb)
    for k,j in enumerate(AJ): qq[j]=x[k]
    return qq
def pinch_q(q):
    T = kin.fk(q,"right_hand_C_MC"); return T[:3,3]+T[:3,:3]@MID_H, T[:3,:3]@D_H
def tips(q):
    out=[]
    for f in ["thumb","index","middle","ring","pinky"]:
        Tl = kin.fk(q, f"right_{f}_DP"); out.append(Tl[:3,:3]@np.array([0.022,0,0])+Tl[:3,3]); out.append(Tl[:3,3])
    return np.array(out)
def resid(x, pt, xprev, wprev):
    qq = qof(x); pm, dw = pinch_q(qq)
    r = [30*(pm-pt), [3*dw[2], 3*dw[1]], 30*np.maximum(0, 1.047 - tips(qq)[:,2])]
    ez = kin.fk(qq,"right_elbow_link")[2,3]; r.append([10*max(0, ez-(SHZ-0.08))])
    m=[]
    for k,j in enumerate(AJ):
        lo,hi = kin.limits[j]; m += [max(0,(lo+0.2)-x[k]), max(0,x[k]-(hi-0.2))]
    r.append(5*np.array(m)); r.append(0.03*np.array([x[1], 0.5*x[2], x[5], x[6]])); r.append(wprev*(x-xprev))
    return np.concatenate([np.atleast_1d(a) for a in r])
def solve(pt, x0, wprev=0.02, iters=40):
    x = np.array(x0,float); x0=x.copy(); lam=1e-3
    for it in range(iters):
        r = resid(x,pt,x0,wprev); J=np.zeros((len(r),7))
        for k in range(7):
            xx=x.copy(); xx[k]+=1e-4; J[:,k]=(resid(xx,pt,x0,wprev)-r)/1e-4
        dx = np.clip(np.linalg.solve(J.T@J+lam*np.eye(7), -J.T@r),-0.15,0.15)
        xn = np.array([np.clip(x[k]+dx[k],*kin.limits[j]) for k,j in enumerate(AJ)])
        if np.sum(resid(xn,pt,x0,wprev)**2) < np.sum(r**2): x=xn; lam*=0.5
        else: lam*=4
        if np.linalg.norm(dx)<1e-5: break
    return x
def cube_avg(n=5):
    c=[np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(n)]; return np.mean(c,axis=0), np.std(c,axis=0)
def stopped(o, tag):
    if o.get("watchdog",{}).get("stopped"):
        print("STOPPED at", tag, o["watchdog"]["reason_state"]); return True
    return False
cube,_ = cube_avg(7); print("cube", np.round(cube,4))
pm_meas,_ = pinch_q(q0); pm_cmd,_ = pinch_q(qof(SOL["PRE"]))
off = pm_cmd - pm_meas; print("offset from PRE (cmd-meas) mm", np.round(off*1000,1))
GX, GY = cube[0]-0.006, cube[1]
H_des = np.array([GX,GY,1.13])
xh = solve(H_des+off, SOL["HOVER"])
o = robot.move_joints({j:v for j,v in zip(AJ,xh)}, 1.5, intent="lower the open palm-down hand to hover 7 cm above the cube centre, thumb behind and index in front of the cube", expect="hand descends about 4 cm straight down; all fingertips stay at least 3 cm above the cube top; nothing touches the cube, which stays put. The hand partly blocks the camera, so apparent cube shifts under 8 mm are vision noise.")
ok = not stopped(o,"HOVER")
time.sleep(0.3); o = robot.observe()
pm,_ = pinch_q(o["joint_pos"]); pc,_ = pinch_q(qof(xh))
off2 = pc - pm; err = pm - H_des
print("HOVER meas pinch", np.round(pm,4), "desired", np.round(H_des,4), "err mm", np.round(err*1000,1), "new offset mm", np.round(off2*1000,1))
cH,_ = cube_avg(5); print("cube at hover", np.round(cH,4), "moved mm", np.round((cH-cube)*1000,1))
if ok:
    x1 = solve(np.array([GX,GY,1.095])+off2, SOL["D1"]); x2 = solve(np.array([GX,GY,1.06])+off2, x1)
    p1,_=pinch_q(qof(x1)); p2,d2=pinch_q(qof(x2)); print("planned cmd D1", np.round(p1,4), "GRASP", np.round(p2,4), "d", np.round(d2,3), "solve time", round(time.time()-t0,1))
    print("X_GRASP_CMD", [round(v,4) for v in x2])
    o = robot.move_joints({j:v for j,v in zip(AJ,x1)}, 1.5, intent="descend the open hand straight down around the cube: thumb pad passes ~6 mm behind the cube's near (-x) face, index pad ~17 mm in front of its far face", expect="hand moves straight down 3.5 cm; fingers come down beside the cube without touching it; the cube does not move or tilt; no fingertip touches the table")
    ok = not stopped(o,"D1")
if ok:
    o = robot.move_joints({j:v for j,v in zip(AJ,x2)}, 1.5, intent="finish the straight-down descent so the pinch point sits at the cube's centre height (z=1.06), thumb just behind the cube, index in front", expect="hand moves straight down 3.5 cm more; fingertips end ~1.5 cm above the table; the cube does not move or tilt; nothing touches the table")
    ok = not stopped(o,"GRASP")
time.sleep(0.3); o = robot.observe()
pm,dm = pinch_q(o["joint_pos"]); G_des = np.array([GX,GY,1.06])
cG,sG = cube_avg(5)
print("ok", ok, "GRASP meas pinch", np.round(pm,4), "desired", np.round(G_des,4), "err mm", np.round((pm-G_des)*1000,1), "d", np.round(dm,3))
print("cube now", np.round(cG,4), "std", np.round(sG,4), "moved mm", np.round((cG-cube)*1000,1))
print("pinch - cube mm", np.round((pm-cG)*1000,1))
for k in ["right_thumb_DP","right_index_DP","right_middle_DP","right_pinky_DP"]: print(k, np.round(o["bodies"][k],4))
print("joints", [round(o["joint_pos"][j],4) for j in AJ], "time", round(time.time()-t0,1))

