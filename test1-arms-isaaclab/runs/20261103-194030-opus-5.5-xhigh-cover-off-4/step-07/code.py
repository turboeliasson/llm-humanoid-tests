from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import time
for i in range(3):
    obs = robot.observe()
    jp = obs["joint_pos"]
    print("t", obs["sim_time"], "R thumb", obs["bodies"]["right_thumb_DP"], "L thumb", obs["bodies"]["left_thumb_DP"], {n: round(jp[n],3) for n in ["right_shoulder_pitch_joint","right_elbow_joint","left_elbow_joint","waist_pitch_joint"]})
    time.sleep(5)

