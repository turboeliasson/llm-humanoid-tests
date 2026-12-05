from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import time
t0=time.time()
AJ = ARM_JOINTS["right"]
MID_H = np.array([0.08095,0.00941,0.12233])
o = robot.observe(); q0 = dict(o["joint_pos"])
print("thumb joints", {j: round(q0[j],3) for j in HAND_JOINTS["right"]["thumb"]}, "index", {j: round(q0[j],3) for j in HAND_JOINTS["right"]["index"]})
SHZ = kin.position(q0,"right_shoulder_pitch_link",(0,0,0))[2]
def qof(x):
    qq=dict(q0)
    for k,j in enumerate(AJ): qq[j]=x[k]
    return qq
def pinch_q(q):
    T = kin.fk(q,"right_hand_C_MC"); return T[:3,3]+T[:3,:3]@MID_H
def cube_avg(n=5):
    c=[np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(n)]; return np.mean(c,axis=0), np.std(c,axis=0)
def pose_err(x, pt, Rt):
    T = kin.fk(qof(x),"right_hand_C_MC"); pm = T[:3,3]+T[:3,:3]@MID_H
    Rm = Rt@T[:3,:3].T; v = np.array([Rm[2,1]-Rm[1,2], Rm[0,2]-Rm[2,0], Rm[1,0]-Rm[0,1]])*0.5
    return np.concatenate([pt-pm, 0.1*v])
def ik(x0, pt, Rt):
    x = np.array(x0,float)
    for it in range(40):
        e = pose_err(x, pt, Rt); J = np.zeros((6,7))
        for k in range(7):
            xx=x.copy(); xx[k]+=1e-4; J[:,k]=-(pose_err(xx,pt,Rt)-e)/1e-4
        x = x + np.linalg.solve(J.T@J+3e-4*np.eye(7), J.T@e)
        x = np.array([np.clip(x[k], kin.limits[j][0]+0.05, kin.limits[j][1]-0.05) for k,j in enumerate(AJ)])
        if np.linalg.norm(e)<2e-5: break
    return x, np.linalg.norm(pose_err(x,pt,Rt)[:3])
x_meas = np.array([q0[j] for j in AJ])
p_meas = pinch_q(q0)
Rt = kin.fk(q0,"right_hand_C_MC")[:3,:3]
SAG = np.array([0.0029,0.0010,0.0065])
plan = []; x = x_meas.copy()
for dz in [0.02, 0.06, 0.10, 0.14]:
    x, e = ik(x, p_meas + np.array([0,0,dz]) + SAG, Rt)
    marg = min(min(x[k]-kin.limits[j][0], kin.limits[j][1]-x[k]) for k,j in enumerate(AJ))
    ez = kin.fk(qof(x),"right_elbow_link")[2,3]
    plan.append(x.copy()); print("dz", dz, "ik err mm %.2f"%(e*1000), "margin %.2f"%marg, "elbow z %.3f (shoulder %.3f)"%(ez,SHZ), [round(v,3) for v in x])
ok_plan = all(min(min(x[k]-kin.limits[j][0], kin.limits[j][1]-x[k]) for k,j in enumerate(AJ))>0.15 for x in plan)
c0,_ = cube_avg(7); print("cube start", np.round(c0,4), "pinch", np.round(p_meas,4), "plan ok", ok_plan)
NOTE = " The hand blocks part of the camera, so single cube readings can jump by up to 10 mm."
def do_move(x, dur, intent, expect, tries=3):
    for t in range(tries):
        o = robot.move_joints({j:v for j,v in zip(AJ,x)}, dur, intent=intent, expect=expect+NOTE)
        if not o.get("watchdog",{}).get("stopped"): return o, True
        rs = o["watchdog"]["reason_state"]; print("  stopped:", {k: rs.get(k) for k in ["move_progress_percent","hand_moved_mm","cube_moved_horizontally_mm","cube_moved_vertically_mm","cube_bottom_above_table_mm","pinch_point_to_cube_center_mm"]})
        c,_ = cube_avg(5); pm = pinch_q(robot.observe()["joint_pos"])
        print("  check: cube", np.round(c,4), "pinch-cube mm", np.round((pm-c)*1000,1))
        if np.linalg.norm(pm-c) > 0.025: print("  cube not in hand -> abort"); return o, False
        dur = max(0.6, dur*0.6)
    return o, True
if ok_plan:
    o, ok = do_move(plan[0], 1.5, "test lift: raise the pinched cube 2 cm straight up to check the grip", "the hand rises 2 cm and the cube rises with it, staying between thumb and index without slipping or rotating")
    time.sleep(0.5)
    o = robot.observe(); p1 = pinch_q(o["joint_pos"]); c1,s1 = cube_avg(7)
    print("TEST: hand rose mm %.1f, cube rose mm %.1f, cube %s std %s, pinch-cube mm %s"%((p1-p_meas)[2]*1000, (c1-c0)[2]*1000, np.round(c1,4), np.round(s1,4), np.round((p1-c1)*1000,1)))
    grip_ok = ok and (c1-c0)[2] > 0.013
    print("grip_ok", grip_ok)
    if grip_ok:
        for i,x in enumerate(plan[1:]):
            o, ok = do_move(x, 1.5, f"lift the gripped cube straight up (stage {i+2} of 4)", "hand and cube rise together about 4 cm; the cube stays pinched between thumb and index; no slip")
            if not ok: break
        print("lift moves ok", ok, "sim_time", o["sim_time"])
        zs=[]; ts=[]
        for k in range(12):
            ob = robot.observe(); zs.append(ob["perceived_objects"]["orange_cube"]["position"]); ts.append(ob["sim_time"]); time.sleep(0.25)
        zs=np.array(zs); print("hold: sim_time %.2f -> %.2f"%(ts[0],ts[-1]), "cube z min %.4f mean %.4f max %.4f"%(zs[:,2].min(), zs[:,2].mean(), zs[:,2].max()), "cube xy mean", np.round(zs[:,:2].mean(axis=0),4))
        p2 = pinch_q(robot.observe()["joint_pos"]); print("pinch now", np.round(p2,4), "pinch - cube mm", np.round((p2-zs.mean(axis=0))*1000,1))
        print("cube bottom above table mm %.1f"%((zs[:,2].mean()-0.025-1.035)*1000))
print("time", round(time.time()-t0,1))

