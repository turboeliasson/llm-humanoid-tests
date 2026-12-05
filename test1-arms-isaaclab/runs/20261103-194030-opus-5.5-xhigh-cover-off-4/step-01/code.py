from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
print("sim_time", obs["sim_time"])
print("base", obs["base_pose_xyzw"])
for k,v in obs["bodies"].items():
    print(k, np.round(v,3))
print("lag", obs["right_finger_lag_rad"])
po = obs["perceived_objects"]
for k,v in po["bedding_landmarks"].items():
    print(k, np.round(v,3))
print("extent", po["bedding_extent"])
print("ARM", ARM_JOINTS)
print("WAIST", WAIST_JOINTS)
jp = obs["joint_pos"]
for n in ARM_JOINTS["left"]+ARM_JOINTS["right"]+WAIST_JOINTS:
    print(n, round(jp[n],3), kin.limits[n])
print([k for k in jp.keys() if k not in sum([sum(HAND_JOINTS[s].values(),[]) for s in HAND_JOINTS],[])])

