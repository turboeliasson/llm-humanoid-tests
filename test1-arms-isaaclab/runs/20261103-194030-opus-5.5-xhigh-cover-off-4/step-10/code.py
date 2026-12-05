from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
print(inspect.getsource(pad_normal)[:1500] if False else "")
import inspect
try:
    print(inspect.getsource(pad_normal))
    print(inspect.getsource(hand_point))
    print(inspect.getsource(finger_pads))
except Exception as e: print("src err", e)

