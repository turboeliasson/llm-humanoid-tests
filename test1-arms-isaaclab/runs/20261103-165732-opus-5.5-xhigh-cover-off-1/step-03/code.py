from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = obs["joint_pos"]
np.set_printoptions(precision=3, suppress=True)
for l in ["right_wrist_yaw_link","right_hand_C_MC","right_index_DP","right_thumb_DP","right_middle_DP","left_hand_C_MC","left_index_DP","left_thumb_DP"]:
    T = kin.fk(q, l)
    print(l); print(T)
print("pinch R", hand_point(obs,"right"), "pinch L", hand_point(obs,"left"))
# left pads
for f in ["thumb","index"]:
    T = kin.fk(q, f"left_{f}_DP")
    p = kin.position(q, f"left_{f}_DP", PAD_POINT[f])
    pm = kin.position(q, f"left_{f}_DP", (PAD_POINT[f][0], -PAD_POINT[f][1], 0))
    print("left", f, "pad(+y)", p, "pad(-y)", pm)
# Fingertip extents: try offsets along DP x
for off in [0.0,0.02,0.03,0.04]:
    print(off, kin.position(q,"right_index_DP",(off,0,0)), kin.position(q,"right_thumb_DP",(off,0,0)))

