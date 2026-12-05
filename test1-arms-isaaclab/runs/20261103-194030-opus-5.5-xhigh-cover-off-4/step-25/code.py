from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
side="right"; H = HAND_JOINTS[side]
curl = {}
for f in ["index","middle","ring"]:
    curl.update({H[f][0]: 1.35, H[f][1]: 0.0, H[f][2]: 1.4, H[f][3]: 0.9})
curl.update({H["pinky"][0]: 0.1, H["pinky"][1]: 1.35, H["pinky"][2]: 0.0, H["pinky"][3]: 1.4, H["pinky"][4]: 0.9})
lm0 = obs["perceived_objects"]["bedding_landmarks"]
r = robot.move_joints(curl, 1.5, intent="Curl the right hand's four fingers so the fingertips sweep under the duvet's hanging lower edge near the +x foot corner and close behind it, squeezing the duvet's edge against the palm.",
                      expect="the duvet's hanging foot edge near the +x corner is lifted slightly and held in the curled fingers; the cover's layers do not move more than 2 cm")
print("watchdog", r.get("watchdog"))
print("lag", r["right_finger_lag_rad"])
jp = r["joint_pos"]
print({f: [round(jp[j],2) for j in H[f]] for f in ["index","middle","ring","pinky","thumb"]})
lm1 = r["perceived_objects"]["bedding_landmarks"]
for k in lm0:
    d = np.array(lm1[k]) - np.array(lm0[k])
    if np.linalg.norm(d) > 0.008: print("moved", k, np.round(lm1[k],3), "d", np.round(d,3))
print("pads", {k: np.round(v,3) for k,v in finger_pads(r).items()})
q = jev.ask(r, {"grip": ("choice", "What is inside the right hand's curled fingers?", {"nothing":"nothing","duvet":"the duvet's edge only","cover":"cover cloth only","both":"duvet and cover cloth"})})
print(q)

