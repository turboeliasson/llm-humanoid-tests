from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
def clipm(n,v):
    lo,hi = kin.limits[n]; lo2,hi2 = lo+0.15, hi-0.15
    if lo2>hi2: return (lo+hi)/2
    return float(np.clip(v,lo2,hi2))
def hand_posture(side, thumb):
    H = HAND_JOINTS[side]; t={}
    t.update(dict(zip(H["index"],[0.95,0.19,0.55,0.15])))
    t.update(dict(zip(H["middle"],[0.45,0.19,1.38,1.24])))
    t.update(dict(zip(H["ring"],[0.1,0.19,1.59,1.24])))
    t.update(dict(zip(H["pinky"],[0.13,0.1,0.19,1.59,1.24])))
    t.update(dict(zip(H["thumb"],thumb)))
    return {k:clipm(k,v) for k,v in t.items()}
OPEN=[1.77,-0.19,-0.37,0.19,0.16]; CLOSED=[1.471,0.0,-0.104,-0.066,0.632]
SOL={'left': {'W0': {'left_shoulder_pitch_joint': 0.7746, 'left_shoulder_roll_joint': -0.2579, 'left_shoulder_yaw_joint': 0.3037, 'left_elbow_joint': -0.4214, 'left_wrist_roll_joint': -1.2781, 'left_wrist_pitch_joint': 0.4137, 'left_wrist_yaw_joint': 0.126}, 'W1': {'left_shoulder_pitch_joint': 0.4323, 'left_shoulder_roll_joint': -0.2295, 'left_shoulder_yaw_joint': 0.4087, 'left_elbow_joint': 0.169, 'left_wrist_roll_joint': -1.1027, 'left_wrist_pitch_joint': 0.2512, 'left_wrist_yaw_joint': -0.1479}, 'W2': {'left_shoulder_pitch_joint': 0.1992, 'left_shoulder_roll_joint': -0.2354, 'left_shoulder_yaw_joint': 0.4281, 'left_elbow_joint': 0.0985, 'left_wrist_roll_joint': -1.1016, 'left_wrist_pitch_joint': 0.2741, 'left_wrist_yaw_joint': 0.1355}},
 'right': {'W0': {'right_shoulder_pitch_joint': 0.806, 'right_shoulder_roll_joint': -0.1826, 'right_shoulder_yaw_joint': -0.0024, 'right_elbow_joint': -0.3681, 'right_wrist_roll_joint': 1.5347, 'right_wrist_pitch_joint': 0.0143, 'right_wrist_yaw_joint': -0.1651}, 'W1': {'right_shoulder_pitch_joint': 0.4578, 'right_shoulder_roll_joint': -0.117, 'right_shoulder_yaw_joint': -0.0041, 'right_elbow_joint': 0.2514, 'right_wrist_roll_joint': 1.4697, 'right_wrist_pitch_joint': -0.0404, 'right_wrist_yaw_joint': 0.1054}, 'W2': {'right_shoulder_pitch_joint': 0.2404, 'right_shoulder_roll_joint': -0.1323, 'right_shoulder_yaw_joint': -0.0216, 'right_elbow_joint': 0.1817, 'right_wrist_roll_joint': 1.4762, 'right_wrist_pitch_joint': -0.0233, 'right_wrist_yaw_joint': -0.1791}}}
def lm(o): return {k:np.array(v) for k,v in o["perceived_objects"]["bedding_landmarks"].items()}
L0 = lm(obs)
def report(o, tag):
    Lc=lm(o); 
    print("==",tag,"t=",o["sim_time"])
    for k in ["cover_opening_top_1","cover_opening_top_3","cover_opening_bottom_1","cover_opening_bottom_3","duvet_corner_foot_xneg","duvet_corner_foot_xpos","cover_corner_head_xneg"]:
        print("  ",k,np.round(Lc[k],3),"d",np.round(Lc[k]-L0[k],3))
    for s in ["left","right"]:
        print("  ",s,"index pad",np.round(kin.position(o["joint_pos"],f"{s}_index_DP",PAD_POINT["index"]),3),"thumb pad",np.round(kin.position(o["joint_pos"],f"{s}_thumb_DP",PAD_POINT["thumb"]),3))
    print("  lag",o["right_finger_lag_rad"])
def tgt(wp, thumb):
    t={"waist_pitch_joint":0.37,"waist_yaw_joint":0.0,"waist_roll_joint":0.0}
    for s in ["left","right"]:
        t.update(SOL[s][wp]); t.update(hand_posture(s,thumb))
    return t
o=robot.move_joints(tgt("W0",OPEN),2.0,intent="raise hands back in front of the cover's foot opening, open thumbs",expect="no cloth contact; bedding does not move")
report(o,"W0")
o=robot.move_joints(tgt("W1",OPEN),1.5,intent="lower index fingertips to just below the top layer's open edge, in front of it",expect="no or light cloth contact; bedding essentially still")
report(o,"W1")
o=robot.move_joints(tgt("W2",OPEN),1.5,intent="slide index fingertips 3.5cm under the top layer's open edge",expect="index slides under the top layer edge; top layer edge may lift slightly; duvet stays")
report(o,"W2")
o=robot.move_joints(tgt("W2",CLOSED),1.0,intent="close thumbs onto index pads to pinch the top layer edge",expect="top layer edge pinched between thumb and index; nothing else moves")
report(o,"closed")

