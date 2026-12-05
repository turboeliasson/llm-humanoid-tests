from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

for l in ["right_index_DP","right_thumb_DP"]:
    for e in kin.chain(l):
        if "right" in e["child"] and ("index" in e["child"] or "thumb" in e["child"] or "hand" in e["child"] or "wrist" in e["child"]):
            print(e["name"], e["parent"],"->",e["child"], np.round(e["X_p"],4), e["axis"])
    print()
for e in kin.chain("right_hand_C_MC"):
    print(e["name"], e["parent"],"->",e["child"], np.round(e["X_p"],4), e["axis"])

