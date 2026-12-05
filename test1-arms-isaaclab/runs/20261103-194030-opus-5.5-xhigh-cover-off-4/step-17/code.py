from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
qs = {
 "edge_x06": ("choice", "Look at the duvet (not the cover) where it hangs over the bed's foot end at x≈0.6 (about 8 cm in from the +x foot corner). How low does the duvet's lower edge hang there?", {"z55":"about z=0.55","z50":"about z=0.50","z45":"about z=0.45","z40":"about z=0.40 or lower"}),
 "edge_xm015": ("choice", "Look at the duvet where it hangs over the foot end at x≈-0.15 (about 8 cm in from the -x foot corner). How low does the duvet's lower edge hang there?", {"z55":"about z=0.55","z50":"about z=0.50","z45":"about z=0.45","z40":"about z=0.40 or lower"}),
 "below_bottom_06": ("noul", "At x≈0.6 on the foot end, does the duvet hang down clearly below the lower edge of the cover's bottom layer, so that the lowest few cm of the duvet have no cover cloth behind them?"),
 "gap_06": ("choice", "At x≈0.6 on the foot end, how far does the hanging duvet stand away from the mattress's foot face?", {"flush":"it lies flat against the foot face (under 1 cm)","small":"1 to 4 cm","large":"more than 4 cm"}),
}
r = jev.ask(obs, qs)
for k,v in r.items(): print(k, v)

