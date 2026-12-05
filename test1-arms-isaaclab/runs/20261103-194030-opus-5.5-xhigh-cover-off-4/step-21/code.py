from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
print("t", obs["sim_time"])
for s in ["left","right"]:
    for f in ["thumb","index","middle"]:
        print(s, f, obs["bodies"][f"{s}_{f}_DP"])
lm = obs["perceived_objects"]["bedding_landmarks"]
for k in ["cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_bottom_2"]:
    print(k, lm[k])
r = jev.ask(obs, {"lip_on_hands": ("choice", "Where is the cover's top layer open edge at the foot end now?", {"on_hands":"draped over or caught on the robot's hands/thumbs","on_duvet":"lying back down on the duvet","hanging":"hanging down in front of the foot end"}),
                  "R_contact": ("noul", "Is the right hand touching the cover?"), "L_contact": ("noul", "Is the left hand touching the cover?")})
print(r)

