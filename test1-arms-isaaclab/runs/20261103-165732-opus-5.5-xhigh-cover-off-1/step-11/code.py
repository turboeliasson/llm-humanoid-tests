from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

np.set_printoptions(precision=3, suppress=True)
obs = robot.observe()
q=obs["joint_pos"]
lm = obs["perceived_objects"]["bedding_landmarks"]
for k,v in lm.items(): print(k, np.round(v,3))
print(obs["perceived_objects"]["bedding_extent"])
for s in ["left","right"]:
    for f in ["index","middle","ring","pinky","thumb"]:
        print(s,f, kin.position(q,f"{s}_{f}_DP",(0.03,0,0)), kin.position(q,f"{s}_{f}_DP",(0,0,0)))
print("lag", obs["right_finger_lag_rad"])
ans = jev.ask(obs, {"caught": ("choice", "Is any cloth (cover or duvet) caught on or lifted by the robot's fingers?", {"none":"no cloth touches the hands", "left":"cloth caught on the left hand only", "right":"cloth caught on the right hand only", "both":"cloth caught on both hands"}),
                     "drape": ("noul", "Does the foot end of the cover and duvet now hang down over the end of the mattress?")})
print(ans)

