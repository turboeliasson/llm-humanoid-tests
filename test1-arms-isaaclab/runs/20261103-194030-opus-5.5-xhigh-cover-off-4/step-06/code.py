from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
print("sim_time", obs["sim_time"], "base", obs["base_pose_xyzw"])
for k in ["left_thumb_DP","left_index_DP","right_thumb_DP","right_index_DP","right_hand_C_MC","left_hand_C_MC","right_wrist_yaw_link","pelvis","torso_link"]:
    print(k, obs["bodies"][k])
jp = obs["joint_pos"]
print({n: round(jp[n],3) for n in ARM_JOINTS["right"]+WAIST_JOINTS})
print("lag", obs["right_finger_lag_rad"])
print("watchdog" in obs, obs.get("watchdog"))

