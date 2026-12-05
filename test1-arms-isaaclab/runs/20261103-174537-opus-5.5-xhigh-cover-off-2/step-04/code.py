from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import inspect
try:
    print(inspect.getsource(jev.ask))
except Exception as e:
    print("no source", e)
obs = robot.observe()
ans = jev.ask(obs, {
 "obstacles": "Is there a headboard, wall or any obstacle at the head end of the bed (y > 1.0) or behind the robot (y < -1.4)? How much free floor space is around the bed?",
 "opening": "At the foot end opening of the duvet cover, describe where the duvet's foot edge is relative to the cover's top layer edge and bottom layer edge. Is any part of the duvet exposed at the opening? Is there a gap between the top layer and the duvet?",
})
print(ans)

