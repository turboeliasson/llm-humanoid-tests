from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
import inspect
print(inspect.getdoc(jev.ask))
print(inspect.signature(jev.ask))
ans = jev.ask(obs, ["Is there a wall, headboard or furniture near the head end (+y) or the sides of the bed that would block the robot from walking there? How much free floor is there around the bed?",
                    "At the foot end, is the duvet's foot edge visible/exposed below the cover's top layer edge, or is it fully inside the cover?",
                    "Describe the drape of the cover and duvet at the foot end and the head end (do they hang down, how far)."])
print(ans)

