from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
qs = {
 "R_holds": ("choice", "What is the RIGHT hand holding between its thumb and index finger right now?", {"nothing":"nothing","cover_top":"the cover's top layer (its open edge)","duvet":"the duvet","both":"the cover's top layer together with the duvet","other":"something else"}),
 "L_holds": ("choice", "What is the LEFT hand holding between its thumb and index finger right now?", {"nothing":"nothing","cover_top":"the cover's top layer (its open edge)","duvet":"the duvet","both":"the cover's top layer together with the duvet","other":"something else"}),
 "opening_open": ("noul", "Is the cover's opening at the foot end currently held open, with the top layer lifted off the duvet so the duvet's foot end is visible inside?"),
 "duvet_lifted": ("noul", "Has the duvet's foot end been lifted up off the mattress along with the cover's top layer?"),
}
r = jev.ask(obs, qs)
for k,v in r.items(): print(k, v)
print("pads R", {k: np.round(v,3) for k,v in finger_pads(obs).items()})

