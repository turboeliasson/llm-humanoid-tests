from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
qs = {
 "between_R": ("choice", "What is between the RIGHT hand's thumb pad and index pad right now?", {"nothing":"nothing, the pads touch each other or air","duvet":"the duvet only","cover_top":"the cover's top layer only","cover_bottom":"the cover's bottom layer only","several":"several layers"}),
 "between_L": ("choice", "What is between the LEFT hand's thumb pad and index pad right now?", {"nothing":"nothing, the pads touch each other or air","duvet":"the duvet only","cover_top":"the cover's top layer only","cover_bottom":"the cover's bottom layer only","several":"several layers"}),
 "duvet_edge_h": ("choice", "At the middle of the bed's foot end, how low does the duvet's foot edge hang down the foot face of the mattress (mattress top is z=0.60)?", {"none":"it does not hang over at all","z55":"to about z=0.55","z50":"to about z=0.50","z45":"to about z=0.45","z40":"to about z=0.40 or lower"}),
 "duvet_vs_bottom": ("choice", "At the foot end, compare the lowest edge of the duvet with the lowest edge of the cover's bottom layer hanging on the foot face.", {"duvet_lower":"the duvet hangs lower than the bottom layer (duvet edge visible below it)","same":"about the same height","bottom_lower":"the bottom layer hangs lower than the duvet"}),
 "corner_xpos": ("choice", "At the bed's foot corner on the +x side, how is the duvet's corner arranged relative to the cover's corner?", {"inside":"the duvet corner is inside the cover's corner pocket","outside":"the duvet corner hangs outside the cover, free","beside":"they hang side by side, touching"}),
}
r = jev.ask(obs, qs)
for k,v in r.items(): print(k, v)

