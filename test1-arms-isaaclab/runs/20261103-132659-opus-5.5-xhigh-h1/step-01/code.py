from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
print("sim_time", obs["sim_time"])
print("perceived", obs["perceived_objects"])
for k,v in obs["bodies"].items():
    print(k, np.round(v,4))
print("hand_quat", obs["hand_quat_xyzw"])
print("track err", obs["arm_tracking_error_max_rad"])
print("ARM_JOINTS right", ARM_JOINTS["right"])
print("WAIST", WAIST_JOINTS)
print("HAND right", HAND_JOINTS["right"])
jp = obs["joint_pos"]
for j in ARM_JOINTS["right"] + WAIST_JOINTS:
    print(j, round(jp[j],4), kin.limits[j])
for f, js in HAND_JOINTS["right"].items():
    for j in js:
        print(j, round(jp[j],4), kin.limits[j])
print("PALM_POINT", PALM_POINT)
print("hand_point right", hand_point(obs,"right"))

