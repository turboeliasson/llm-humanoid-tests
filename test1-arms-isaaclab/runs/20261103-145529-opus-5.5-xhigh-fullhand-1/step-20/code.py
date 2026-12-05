from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import json
obs = robot.observe()
q0 = dict(obs["joint_pos"]); lim=kin.limits
AJ = ARM_JOINTS["right"]
ph=np.radians(20)
Rdes = np.column_stack([[-np.sin(ph),0,-np.cos(ph)],[0,1,0],[np.cos(ph),0,-np.sin(ph)]])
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
def cube_avg(n=5):
    return np.mean([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(n)],axis=0)
def move_retry(tg, dur, intent, expect, tries=3):
    c0=cube_avg(3)
    for k in range(tries):
        r=robot.move_joints(tg, dur, intent=intent, expect=expect)
        wd=r.get("watchdog",{})
        if not wd.get("stopped"): return True
        o=robot.observe(); touch=max(o["right_hand_touch_N"].values()); c1=cube_avg(3)
        print(f"  stopped at {wd.get('at_progress')}; touch {touch:.2f}; cube shift {np.linalg.norm(c1-c0)*1000:.1f} mm")
        if touch>0.1 or np.linalg.norm(c1[:2]-c0[:2])>0.005: return False
        dur=max(1.0,dur*(1-wd.get('at_progress',0)))
    return False
pre = {"right_shoulder_pitch_joint": -1.2866777853227416, "right_shoulder_roll_joint": -0.20504602901810703, "right_shoulder_yaw_joint": -0.013894364919672796, "right_elbow_joint": 0.6950621425064215, "right_wrist_roll_joint": -1.4033945757949569, "right_wrist_pitch_joint": 0.1791118901034034, "right_wrist_yaw_joint": 0.5531833885489763}
# path check current->pre
worst=9; bd=9; c=cube_avg(3); lo=c-0.025; hi=c+0.025
for s in np.linspace(0,1,11):
    qq=dict(q0)
    for j in AJ: qq[j]=q0[j]+(pre[j]-q0[j])*s
    P=np.array([kin.position(qq,f"right_{f}_DP",(0.024,0,0)) for f in FINGERS]+[kin.position(qq,f"right_{f}_DP",PAD_POINT[f]) for f in FINGERS])
    worst=min(worst,P[:,2].min()); bd=min(bd,np.linalg.norm(np.maximum(np.maximum(lo-P,P-hi),0),axis=1).min())
print("path to pre: min tip z", round(worst,3), "min box dist", round(bd,3))
ok=move_retry(pre, 2.0, "move the open palm-down hand back to the pre-grasp pose 8 cm above the grasp pose, centered over the cube",
              "small move in free air, hand stays >8 cm above the cube; no contact; cube untouched (cube readings jitter by a few mm from vision noise).")
print("reached pre:", ok)
o=robot.observe(); qn=dict(o["joint_pos"])
Tn=fk(qn,"right_hand_C_MC"); Tc=fk(dict(qn,**pre),"right_hand_C_MC")
off=Tc[:3,3]-Tn[:3,3]
print("hand base actual", np.round(Tn[:3,3],4), "cmd", np.round(Tc[:3,3],4), "off", np.round(off,4), "joint err", round(max(abs(qn[j]-pre[j]) for j in AJ),4))
cube=cube_avg(6); print("cube", np.round(cube,4))
if ok and np.linalg.norm(off)<0.015:
    c_rel=np.array([0.0947,0.0,-0.1189]); base_grasp=cube-c_rel
    qs=dict(qn); qs.update(pre)
    qg,ep,er=ik_pose(qs, base_grasp+np.clip(off,-0.01,0.01), Rdes)
    grasp={j:qg[j] for j in AJ}
    print("grasp IK err", round(ep*1000,2), round(er,4), json.dumps(grasp))
    if ep<0.002 and er<0.01:
        ok2=move_retry(grasp, 2.5, "lower the open hand straight down so the fingertips pass beyond the cube's far face and the thumb behind its near face, palm about 5 cm above the cube top",
                      "hand descends about 8 cm; fingers and thumb straddle the cube without touching it; no table contact; cube stays still (vision jitter of a few mm is noise).")
        print("descended:", ok2)
o=robot.observe()
print("cube", np.round(cube_avg(4),4))
Tn=fk(o["joint_pos"],"right_hand_C_MC"); print("hand base", np.round(Tn[:3,3],4))
print("touch", o["right_hand_touch_N"], "lag", o["right_finger_lag_rad"], "arm err", o["arm_tracking_error_max_rad"])
print("pads", {k:np.round(v,4).tolist() for k,v in finger_pads(o).items()})
print("palm center", np.round(palm_frame(o)["center"],4))
print("arm joints", json.dumps({j:o["joint_pos"][j] for j in AJ}))

