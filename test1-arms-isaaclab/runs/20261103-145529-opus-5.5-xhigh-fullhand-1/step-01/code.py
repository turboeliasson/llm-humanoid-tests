from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
print("time", obs["sim_time"])
print("keys", list(obs.keys()))
print("bodies", {k: np.round(v,3).tolist() for k,v in obs["bodies"].items()})
print("hand_quat", obs["hand_quat_xyzw"])
print("objects", obs["perceived_objects"])
print("touch", obs["right_hand_touch_N"])
print("lag", obs["right_finger_lag_rad"])
print("arm err", obs["arm_tracking_error_max_rad"])
print("ARM_JOINTS", ARM_JOINTS)
print("WAIST", WAIST_JOINTS)
jp = obs["joint_pos"]
for j in ARM_JOINTS["right"] + WAIST_JOINTS:
    print(j, round(jp[j],3), kin.limits[j])
print("HAND right", HAND_JOINTS["right"])
for f, js in HAND_JOINTS["right"].items():
    for j in js:
        print(j, round(jp[j],3), kin.limits[j])
pf = palm_frame(obs)
print("palm", {k: np.round(v,3).tolist() for k,v in pf.items()})
fp = finger_pads(obs)
print("pads", {k: np.round(v,3).tolist() for k,v in fp.items()})
print("PAD_POINT", PAD_POINT)
print("PALM_CENTER", PALM_CENTER, "PALM_POINT", PALM_POINT)
print("FINGERS", FINGERS)

