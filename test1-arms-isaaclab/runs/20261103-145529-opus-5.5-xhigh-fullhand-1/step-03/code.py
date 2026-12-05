from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import time, itertools
obs = robot.observe()
q0 = dict(obs["joint_pos"])
T = kin.fk(q0, "right_hand_C_MC"); R = T[:3,:3]; p = T[:3,3]
def inhand(qq, link, off):
    Tl = kin.fk(qq, link)
    pt = Tl[:3,:3] @ np.array(off) + Tl[:3,3]
    return R.T @ (pt - p), R.T @ Tl[:3,:3]
t0=time.time()
for i in range(20): kin.fk(q0,"right_index_DP")
print("fk time", (time.time()-t0)/20)
print("chain index", kin.chain_joints("right_index_DP") if callable(kin.chain_joints) else None)
# knuckle positions
for f in ["index","middle","ring","pinky"]:
    for ln in [f"right_{f}_MC", f"right_{f}_PP", f"right_{f}_MP", f"right_{f}_DP"]:
        try:
            pp,_ = inhand(q0, ln, (0,0,0)); print(ln, np.round(pp,4))
        except Exception as e: print(ln, "err", e)
for ln in ["right_thumb_MC","right_thumb_PP","right_thumb_DP","right_thumb_CMC","right_thumb_MCP"]:
    try:
        pp,_ = inhand(q0, ln, (0,0,0)); print(ln, np.round(pp,4))
    except Exception as e: print(ln, "err", e)

