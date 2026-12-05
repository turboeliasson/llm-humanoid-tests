from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
qs = {
 "room_behind": ("choice", "How much free floor space is there behind the robot (toward -y, away from the foot end of the bed) before a wall or furniture?", {"lt1":"less than 1 m","1to2":"1 to 2 m","gt2":"more than 2 m"}),
 "room_head": ("choice", "How much free floor space is there beyond the head end of the bed (y > 1.0) before a wall, headboard or furniture?", {"none":"the bed's head end is against a wall/headboard","lt1":"less than 1 m","1to2":"1 to 2 m","gt2":"more than 2 m"}),
 "room_sides": ("choice", "How much free floor space is there along the +x long side of the bed?", {"lt0.6":"less than 0.6 m","0.6to1.5":"0.6 to 1.5 m","gt1.5":"more than 1.5 m"}),
 "room_sides_neg": ("choice", "How much free floor space is there along the -x long side of the bed?", {"lt0.6":"less than 0.6 m","0.6to1.5":"0.6 to 1.5 m","gt1.5":"more than 1.5 m"}),
 "hands_touch": ("noul", "Are the robot's fingers currently touching or holding any cloth (cover or duvet)?"),
 "duvet_exposed": ("noul", "At the foot end, is part of the duvet itself (not the cover) visible hanging out beyond the edge of the cover's top layer?"),
}
r = jev.ask(obs, qs)
for k,v in r.items(): print(k, v)
pf = palm_frame(obs)
print({k: np.round(v,3) for k,v in pf.items()})
print("pads", {k: np.round(v,3) for k,v in finger_pads(obs).items()})
print("hand_point R", np.round(hand_point(obs,"right"),3), "L", np.round(hand_point(obs,"left"),3))

