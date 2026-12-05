from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

print([a for a in dir(kin) if not a.startswith('_')])
try:
    links = kin.links if hasattr(kin,'links') else None
    print([l for l in (links or []) if 'right' in l and ('index' in l or 'thumb' in l or 'ring' in l or 'middle' in l or 'pinky' in l or 'hand' in l or 'wrist' in l)])
except Exception as e:
    print("err", e)
print(robot.move_joints.__doc__)
print(finger_pads.__doc__); print(palm_frame.__doc__); print(pad_normal.__doc__)

