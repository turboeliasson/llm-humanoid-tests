from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

bc = kin.by_child
print(type(bc))
keys = list(bc.keys()) if hasattr(bc,'keys') else bc
print([k for k in keys if 'right' in k and not ('hip' in k or 'knee' in k or 'ankle' in k)])
print(kin.chain.__doc__, kin.chain_joints.__doc__)
try:
    print(kin.chain("right_index_DP"))
    print(kin.chain_joints("right_index_DP"))
except Exception as e: print("err", e)

