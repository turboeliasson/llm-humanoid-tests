from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
qs = {
 "headboard": ("noul", "Is there a headboard or wall right at the head end of the bed (y = 1.0) that would stop cloth from being pulled off the head end?"),
 "headboard_h": ("choice", "If there is a headboard at the head end, how tall is it above the mattress top?", {"none":"there is no headboard","low":"lower than 20 cm above the mattress","high":"taller than 20 cm above the mattress"}),
 "floor_head": ("noul", "Is there open floor where a person could stand just beyond the head end of the bed?"),
 "floor_foot": ("noul", "Is there at least 1.5 m of open floor behind the robot at the foot end of the bed?"),
 "objects": ("choice", "What is right next to the bed on the -x long side?", {"floor":"open floor","wall":"a wall","furniture":"furniture such as a nightstand"}),
}
r = jev.ask(obs, qs)
for k,v in r.items(): print(k, v)

