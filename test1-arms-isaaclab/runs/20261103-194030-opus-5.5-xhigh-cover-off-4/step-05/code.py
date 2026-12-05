from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
print("chain right:", kin.chain_joints("right_index_DP") if hasattr(kin,'chain_joints') else None)
try:
    print(inspect.signature(kin.chain), inspect.signature(kin.chain_joints), inspect.signature(kin.fk), inspect.signature(kin.position))
except Exception as e: print(e)
import inspect
print(inspect.signature(kin.chain), inspect.signature(kin.chain_joints))
for s in ["left","right"]:
    t = kin.position(q, f"{s}_thumb_DP", PAD_POINT["thumb"]); i = kin.position(q, f"{s}_index_DP", PAD_POINT["index"])
    print(s, "mid pads", np.round((np.array(t)+np.array(i))/2,3), "hand_point", np.round(hand_point(obs,s),3), "body thumbDP", obs["bodies"][f"{s}_thumb_DP"])
    T = kin.fk(q, f"{s}_hand_C_MC"); print(s, "C_MC fk pos", np.round(T[:3,3],3), "\nR", np.round(T[:3,:3],3))
    for lk in ["shoulder_pitch_link","shoulder_roll_link","shoulder_yaw_link"]:
        try:
            print(lk, np.round(kin.fk(q, f"{s}_{lk}")[:3,3],3))
        except Exception as e: print(lk, e)
print(kin.chain_joints("right_hand_C_MC"))

