from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's define a wide-open pinch and a closed pinch (and squeezed pinch) where thumb and index oppose each other symmetrically around PALM_POINT!
# Wait: let's look at the local coordinates of thumb pad (DP + 0.015) and index pad (DP + 0.015)
# In q_closed (demo):
#   thumb: CMC_FE=1.87, CMC_AA=0.27, MCP_FE=-0.49, MCP_AA=0.0, IP=0.03
#   index: MCP_FE=0.95, MCP_AA=0.29, PIP=0.55, DIP=0.03
# Let's check what open finger joints move thumb pad and index pad symmetrically away from PALM_POINT = [0.0861, 0.0067, 0.1157]!

T_hand0 = kin.fk(q0, "right_hand_C_MC")
T_inv0 = np.linalg.inv(T_hand0)
def loc_pt(q, link, off=(0,0,0)):
    return (T_inv0 @ np.append(kin.position(q, link, off), 1.0))[:3]

# Let's find an OPEN hand pose where:
# - thumb DP (base, mid, tip) and PP are at z_local <= 0.075 (at least 4cm from PALM_POINT z=0.1157)
# - index DP (base, mid, tip) and MP are at z_local >= 0.155 (at least 4cm from PALM_POINT z=0.1157)
# - middle, ring, pinky are curled or positioned so they are high above the table and out of the way of the cube!
q_open_test = dict(q0)
q_open_test.update({
    "right_thumb_CMC_FE": 1.65,
    "right_thumb_CMC_AA": -0.15,
    "right_thumb_MCP_FE": -0.50,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.0,
    "right_index_MCP_FE": 0.35,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.35,
    "right_index_DIP": 0.0,
    "right_middle_MCP_FE": 1.3, "right_middle_PIP": 1.4, "right_middle_DIP": 1.2,
    "right_ring_MCP_FE": 1.4, "right_ring_PIP": 1.5, "right_ring_DIP": 1.2,
    "right_pinky_MCP_FE": 1.4, "right_pinky_PIP": 1.5, "right_pinky_DIP": 1.2,
})

print("Open test local coords (rel to PALM_POINT [0.0861, 0.0067, 0.1157]):")
for link in ["right_thumb_PP", "right_thumb_DP", "right_index_PP", "right_index_MP", "right_index_DP", "right_middle_MP", "right_middle_DP", "right_ring_MP", "right_ring_DP", "right_pinky_MP", "right_pinky_DP"]:
    b = loc_pt(q_open_test, link, (0,0,0))
    t = loc_pt(q_open_test, link, (0.025,0,0))
    print(f"  {link:16s}: base={np.round(b,4)} (dz={b[2]-0.1157:+.4f}), tip={np.round(t,4)} (dz={t[2]-0.1157:+.4f})")

