from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])

print("Right hand joint limits:")
for finger, jlist in HAND_JOINTS["right"].items():
    print(f"  {finger}:")
    for j in jlist:
        print(f"    {j}: val={q0[j]:.4f}, limits={kin.limits[j]}")

# Check local coordinates of fingertips in right_hand_C_MC frame
T_hand = kin.fk(q0, "right_hand_C_MC")
T_hand_inv = np.linalg.inv(T_hand)

def local_pos(q, link, offset=(0,0,0)):
    p_world = kin.position(q, link, offset)
    p_h = T_hand_inv @ np.append(p_world, 1.0)
    return p_h[:3], p_world

print("\nIn initial q0 (open version of demo):")
for name in ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]:
    loc, wld = local_pos(q0, name)
    print(f"  {name}: local={np.round(loc, 4)}, world={np.round(wld, 4)}")
print("  PALM_POINT local:", np.round(PALM_POINT["right"], 4), "world:", np.round(hand_point(obs, "right"), 4))

# Check closed demo configuration
q_closed = dict(q0)
q_closed.update({
    "right_thumb_CMC_FE": 1.87,
    "right_thumb_CMC_AA": 0.27,
    "right_thumb_MCP_FE": -0.49,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.55,
    "right_index_DIP": 0.03,
})
print("\nIn closed demo configuration:")
for name in ["right_thumb_DP", "right_index_DP"]:
    loc, wld = local_pos(q_closed, name)
    print(f"  {name}: local={np.round(loc, 4)}, world={np.round(wld, 4)}")

# Check what happens when we open index and thumb wider for approach
q_wide = dict(q0)
q_wide.update({
    "right_thumb_CMC_FE": 1.4,
    "right_thumb_CMC_AA": 0.0,
    "right_thumb_MCP_FE": -0.6,
    "right_thumb_MCP_AA": 0.1,
    "right_thumb_IP": 0.0,
    "right_index_MCP_FE": 0.4,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.3,
    "right_index_DIP": 0.0,
    # Also curl middle, ring, pinky more so they stay out of the way? Let's check!
    "right_middle_MCP_FE": 1.4,
    "right_ring_MCP_FE": 1.4,
    "right_pinky_MCP_FE": 1.4,
})
print("\nIn wide open configuration (with middle/ring/pinky MCP_FE=1.4):")
for name in ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]:
    loc, wld = local_pos(q_wide, name)
    print(f"  {name}: local={np.round(loc, 4)}, world={np.round(wld, 4)}")

