from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import inspect
print(type(kin.chain), type(kin.by_child), type(kin.chain_joints))
try:
    print(inspect.signature(kin.chain))
except Exception as e: print(e)
try:
    print(inspect.signature(kin.chain_joints))
except Exception as e: print(e)
try:
    print(inspect.signature(kin.ik_position))
except Exception as e: print(e)
bc = kin.by_child
if isinstance(bc, dict):
    keys = list(bc.keys())
    print(len(keys))
    print([k for k in keys if "right" in k and ("thumb" in k or "index" in k or "hand" in k or "wrist" in k)])
    k0 = [k for k in keys if "right_index" in k][0]
    print(k0, bc[k0])
else:
    print(bc)

