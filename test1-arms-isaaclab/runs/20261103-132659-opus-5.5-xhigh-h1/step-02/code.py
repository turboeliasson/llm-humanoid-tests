from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
np.set_printoptions(precision=4, suppress=True)
T = kin.fk(q, "right_hand_C_MC")
print("hand T\n", T)
for l in ["right_shoulder_pitch_link","right_shoulder_roll_link","right_shoulder_yaw_link","right_elbow_link","right_wrist_roll_link","right_wrist_pitch_link","right_wrist_yaw_link","right_hand_C_MC","right_thumb_DP","right_index_DP"]:
    try:
        print(l, kin.position(q, l, (0,0,0)))
    except Exception as e:
        print(l, "ERR", e)
R = T[:3,:3]; p = T[:3,3]
for l in ["right_thumb_DP","right_index_DP"]:
    Tl = kin.fk(q,l)
    print(l, "in hand frame", R.T@(Tl[:3,3]-p), "\n  R_l in hand:\n", R.T@Tl[:3,:3])
# closed pinch config
qc = dict(q)
closed = dict(right_thumb_CMC_FE=1.87, right_thumb_CMC_AA=0.27, right_thumb_MCP_FE=-0.49, right_thumb_MCP_AA=0.0, right_thumb_IP=0.03, right_index_MCP_FE=0.95, right_index_MCP_AA=0.29, right_index_PIP=0.55, right_index_DIP=0.03)
qc.update(closed)
for l in ["right_thumb_DP","right_index_DP"]:
    Tl = kin.fk(qc,l)
    print("closed", l, "in hand frame", R.T@(Tl[:3,3]-p))
print("palm point hand frame", PALM_POINT["right"])
print("thumb-index dist open", np.linalg.norm(kin.position(q,"right_thumb_DP",(0,0,0))-kin.position(q,"right_index_DP",(0,0,0))))
print("thumb-index dist closed", np.linalg.norm(kin.position(qc,"right_thumb_DP",(0,0,0))-kin.position(qc,"right_index_DP",(0,0,0))))
print([n for n in dir(kin) if not n.startswith("_")])
print(kin.ik_position.__doc__)
print(kin.position.__doc__)

