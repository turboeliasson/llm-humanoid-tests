from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = obs["joint_pos"]
names = ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint','head_pitch_joint','head_yaw_joint'] + ARM_JOINTS['left'] + ARM_JOINTS['right']
for n in names:
    print(n, round(q[n],3), np.round(kin.limits[n],3))
for f in HAND_JOINTS['right']:
    print(f, [(j, round(q[j],3), np.round(kin.limits[j],2)) for j in HAND_JOINTS['right'][f]])
for n in ['left_hip_pitch_joint','left_knee_joint','left_ankle_pitch_joint']:
    print(n, round(q[n],3), np.round(kin.limits[n],3))
pf = palm_frame(obs)
print("palm", {k: np.round(v,3) for k,v in pf.items()})
fp = finger_pads(obs)
print("pads", {k: np.round(v,3) for k,v in fp.items()})
for f in ['thumb','index','middle']:
    print(f, "normal", np.round(pad_normal(obs,f),3))
print("PAD_POINT", PAD_POINT, "PALM_CENTER", PALM_CENTER, "PALM_POINT", PALM_POINT)
import inspect
try:
    print(inspect.signature(kin.ik_position))
    print(inspect.signature(hand_point))
    print(hand_point.__doc__)
    print(jev.ask.__doc__)
    print(robot.walk_to.__doc__)
except Exception as e: print(e)

