from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import json, time
obs = robot.observe(); lim=kin.limits
AJ = ARM_JOINTS["right"]
def fk(q,l): return np.array(kin.fk(q,l),dtype=np.float64)
def rotvec(Rm):
    v=np.array([Rm[2,1]-Rm[1,2],Rm[0,2]-Rm[2,0],Rm[1,0]-Rm[0,1]])/2
    s=np.linalg.norm(v); c=(np.trace(Rm)-1)/2; a=np.arctan2(s,c)
    return np.zeros(3) if s<1e-9 else v/s*a
nat = {"right_wrist_pitch_joint":0.0,"right_wrist_yaw_joint":0.0,"right_shoulder_yaw_joint":0.0}
def ik_pose(qi, pdes, Rd, iters=300):
    q=dict(qi)
    for it in range(iters):
        T=fk(q,"right_hand_C_MC"); ep=pdes-T[:3,3]; er=rotvec(Rd@T[:3,:3].T)
        e=np.concatenate([ep,0.3*er])
        if np.linalg.norm(ep)<2e-4 and np.linalg.norm(er)<2e-3: break
        J=np.zeros((6,7))
        for k,j in enumerate(AJ):
            qq=dict(q); qq[j]+=2e-3; T2=fk(qq,"right_hand_C_MC")
            J[:3,k]=(T2[:3,3]-T[:3,3])/2e-3; J[3:,k]=0.3*rotvec(T2[:3,:3]@T[:3,:3].T)/2e-3
        Jp=J.T@np.linalg.inv(J@J.T+1e-4*np.eye(6))
        dq=Jp@e + (np.eye(7)-Jp@J)@np.array([(nat[j]-q[j])*0.05 if j in nat else 0.0 for j in AJ])
        for k,j in enumerate(AJ): q[j]=float(np.clip(q[j]+np.clip(dq[k],-0.15,0.15), lim[j][0]+0.05, lim[j][1]-0.05))
    T=fk(q,"right_hand_C_MC"); return q, np.linalg.norm(pdes-T[:3,3]), np.linalg.norm(rotvec(Rd@T[:3,:3].T))
def cube_avg(n=4): return np.mean([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(n)],axis=0)
grasp={"right_shoulder_pitch_joint": -1.2638049396351076, "right_shoulder_roll_joint": -0.17796521038006788, "right_shoulder_yaw_joint": -0.027467167729370197, "right_elbow_joint": 0.9607787744215465, "right_wrist_roll_joint": -1.3855701781636145, "right_wrist_pitch_joint": 0.137360915308611, "right_wrist_yaw_joint": 0.2571365406686564}
q0=dict(obs["joint_pos"])
Tg=fk(dict(q0,**grasp),"right_hand_C_MC"); Rg=Tg[:3,:3]; pg=Tg[:3,3]
qs=dict(q0); qs.update(grasp); sols={}
for name,dz in [("l2",0.02),("l15",0.15)]:
    qs,ep,er=ik_pose(qs, pg+np.array([0,0,dz]), Rg); sols[name]={j:qs[j] for j in AJ}
def hand_z(): return fk(robot.observe()["joint_pos"],"right_hand_C_MC")[:3,3][2]
def lift_to(tg, dur, target_z, intent, expect, tries=4):
    for k in range(tries):
        r=robot.move_joints(tg, dur, intent=intent, expect=expect)
        wd=r.get("watchdog",{}); o=robot.observe(); tch=o["right_hand_touch_N"]
        ngood=sum(1 for f in ["index","middle","ring","pinky"] if tch[f]>0.2)
        print(f"  try {k}: stopped={wd.get('stopped')} at {wd.get('at_progress')} hand z {hand_z():.4f} touch {dict((a,round(b,2)) for a,b in tch.items())}")
        if not wd.get("stopped"): return True
        if tch["thumb"]<0.2 or ngood<2: print("  lost grip contacts; abort"); return False
        if hand_z()>=target_z-0.002: return True
        dur=max(1.0, dur*0.8)
    return False
h0=hand_z(); c0=cube_avg(5); print("start hand z", round(h0,4), "cube", np.round(c0,4))
EXP=" The cube starts resting on the table inside the closed hand; it may lag the hand by a few mm at first while the fingers flex; vision on the covered cube jitters by several mm."
ok=lift_to(sols["l2"], 1.5, pg[2]+0.02, "test lift: raise the grasping hand 2 cm to confirm the cube comes up with it",
           "hand and cube rise together about 2 cm; thumb and finger pads keep contact; cube does not drop."+EXP)
h1=hand_z(); c1=cube_avg(5); dh=h1-h0; dc=c1[2]-c0[2]
print("hand rose", round(dh*1000,1), "mm; cube rose", round(dc*1000,1), "mm")
if ok and dh>0.012 and dc>0.6*dh:
    ok2=lift_to(sols["l15"], 2.5, pg[2]+0.15, "lift the grasped cube smoothly to 15 cm above the grasp height",
                "hand rises about 13 cm more carrying the cube in the five-finger grasp; cube stays in the hand; no slip."+EXP)
    o=robot.observe(); c2=cube_avg(5)
    print("hand z", round(hand_z(),4), "cube", np.round(c2,4), "cube bottom above table mm", round((c2[2]-0.025-1.035)*1000,1), "touch", {k:round(v,2) for k,v in o["right_hand_touch_N"].items()})
else:
    print("not lifting further")

