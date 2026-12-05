from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
def clipm(n,v):
    lo,hi = kin.limits[n]; lo2,hi2 = lo+0.15, hi-0.15
    if lo2>hi2: return (lo+hi)/2
    return float(np.clip(v,lo2,hi2))
def lm(o): return {k:np.array(v) for k,v in o["perceived_objects"]["bedding_landmarks"].items()}
def diff(o):
    q=o["joint_pos"]; b=o["bodies"]
    return {s: np.round(np.array(b[f"{s}_hand_C_MC"])-kin.fk(q,f"{s}_hand_C_MC")[:3,3],3) for s in ["left","right"]}
def report(o,tag):
    Lc=lm(o); print("==",tag,"t",o["sim_time"],"body-kin",diff(o),"waist",round(o["joint_pos"]["waist_pitch_joint"],3))
    for k in ["cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_bottom_2","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_foot_xneg","cover_corner_foot_xpos"]:
        print("  ",k,np.round(Lc[k],3))
    for s in ["left","right"]: print("  ",s,"index_DP body",np.round(o["bodies"][f"{s}_index_DP"],3),"thumb_DP",np.round(o["bodies"][f"{s}_thumb_DP"],3))
    print("  lag",o["right_finger_lag_rad"])
t={}
for s in ["left","right"]:
    H=HAND_JOINTS[s]
    t.update(dict(zip(H["thumb"],[0.5,0.0,0.0,0.0,0.16])))
    t.update(dict(zip(H["index"],[0.0,0.0,0.15,0.15])))
    t.update(dict(zip(H["middle"],[0.0,0.0,0.15,0.15])))
t={k:clipm(k,v) for k,v in t.items()}
o=robot.move_joints(t,1.0,intent="open both hands fully to let go of the cover's top layer",expect="the cover's top layer edge slips off the fingers and falls back toward the bed; duvet settles")
report(o,"opened")
# lower arms a bit forward/down via shoulder pitch, then retract
t={"left_shoulder_pitch_joint":clipm("left_shoulder_pitch_joint",q0["left_shoulder_pitch_joint"]-0.0),
   "right_shoulder_pitch_joint":clipm("right_shoulder_pitch_joint",q0["right_shoulder_pitch_joint"]-0.0),
   "left_elbow_joint":clipm("left_elbow_joint",q0["left_elbow_joint"]+0.35),"right_elbow_joint":clipm("right_elbow_joint",q0["right_elbow_joint"]+0.35)}
o=robot.move_joints(t,1.0,intent="lower the forearms so the released cloth drops back onto the bed",expect="cloth lies back down at the foot end; hands no longer hold it")
report(o,"lowered")
t={"left_shoulder_pitch_joint":0.9,"right_shoulder_pitch_joint":0.9,"left_elbow_joint":0.3,"right_elbow_joint":0.3,"waist_pitch_joint":0.3}
t={k:clipm(k,v) for k,v in t.items()}
o=robot.move_joints(t,1.5,intent="pull hands back and down toward the robot, away from the bedding",expect="hands clear of the cloth; cloth does not follow the hands")
report(o,"retracted")

