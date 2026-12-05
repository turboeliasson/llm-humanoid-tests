from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
obs = robot.observe()
jp = obs["joint_pos"]
for s in ["left","right"]:
    for f,js in HAND_JOINTS[s].items():
        print(s, f, [(j.split('_',2)[-1], round(jp[j],3), tuple(round(x,2) for x in kin.limits[j])) for j in js])
print(inspect.signature(jev.ask))
print(jev.ask.__doc__)
print(robot.move_joints.__doc__)
print(robot.walk_to.__doc__)
print(hand_point.__doc__, inspect.signature(hand_point))
print("PALM_POINT", PALM_POINT, "PAD_POINT", PAD_POINT, "PALM_CENTER", PALM_CENTER)
print(kin.ik_position.__doc__, inspect.signature(kin.ik_position))
import robot_sdk
print([n for n in dir(robot_sdk) if not n.startswith('_')])
print([n for n in dir(robot) if not n.startswith('_')])
print([n for n in dir(kin) if not n.startswith('_')])
print([n for n in dir(jev) if not n.startswith('_')])

