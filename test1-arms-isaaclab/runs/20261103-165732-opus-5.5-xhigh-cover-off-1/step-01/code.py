from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
print("sim_time", obs["sim_time"])
print("base", obs["base_pose_xyzw"])
for k,v in obs["bodies"].items():
    print(k, np.round(v,3))
print("hand_quat", obs["hand_quat_xyzw"])
po = obs["perceived_objects"]
for k,v in po["bedding_landmarks"].items():
    print(k, np.round(v,3))
print("extent", po["bedding_extent"])
print("lag", obs["right_finger_lag_rad"])
print(ARM_JOINTS)
print(WAIST_JOINTS)
print(HAND_JOINTS)
print(list(obs["joint_pos"].keys()) if isinstance(obs["joint_pos"], dict) else len(obs["joint_pos"]))

