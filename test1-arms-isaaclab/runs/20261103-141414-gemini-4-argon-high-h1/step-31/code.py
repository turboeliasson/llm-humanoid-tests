from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

wr, wp, wy = -0.90, -0.05, -0.10
q_g = dict(q0)
q_g["right_wrist_roll_joint"] = wr
q_g["right_wrist_pitch_joint"] = wp
q_g["right_wrist_yaw_joint"] = wy
for _ in range(6):
    sol, err = kin.ik_position(q_g, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
    q_g.update(sol)

# Let's design OPEN, CLOSED, and SQUEEZE finger configurations:
# Wait: in OPEN, we want:
# 1) thumb_PP and thumb_DP to be at dx <= -0.038 (at least 1.3cm behind cube back face dx=-0.025) and z >= 1.050 (at least 1.5cm above table 1.035)
# 2) index_MP and index_DP to be at dx >= +0.038 (at least 1.3cm in front of cube front face dx=+0.025) and z >= 1.050
# 3) middle, ring, pinky to be high above the cube (dz >= +0.030, i.e., z >= 1.090, above the cube top 1.085!)
# Let's check where middle, ring, pinky are if we set their MCP_FE = 0.0, PIP = 0.2, DIP = 0.2 vs q0!

for mrp_mode, mrp_vals in [("q0_mrp", None), (" lifted_mrp (MCP=0, PIP=0.3, DIP=0.2)", (0.0, 0.3, 0.2))]:
    q_open = dict(q_g)
    q_open.update({
        "right_thumb_CMC_FE": 1.75,
        "right_thumb_CMC_AA": -0.08,
        "right_thumb_MCP_FE": -0.50,
        "right_thumb_MCP_AA": 0.15,
        "right_thumb_IP": 0.0,
        "right_index_MCP_FE": 0.45,
        "right_index_MCP_AA": 0.25,
        "right_index_PIP": 0.35,
        "right_index_DIP": 0.0,
    })
    if mrp_vals is not None:
        for f in ["middle", "ring", "pinky"]:
            q_open[f"right_{f}_MCP_FE"] = mrp_vals[0]
            q_open[f"right_{f}_PIP"] = mrp_vals[1]
            q_open[f"right_{f}_DIP"] = mrp_vals[2]
    print(f"\n--- OPEN finger check with {mrp_mode} ---")
    for link in ["right_hand_C_MC", "right_thumb_PP", "right_thumb_DP",
                 "right_index_PP", "right_index_MP", "right_index_DP",
                 "right_middle_PP", "right_middle_MP", "right_middle_DP",
                 "right_ring_PP", "right_ring_MP", "right_ring_DP",
                 "right_pinky_PP", "right_pinky_MP", "right_pinky_DP"]:
        b = kin.position(q_open, link, (0,0,0))
        t = kin.position(q_open, link, (0.025,0,0))
        b_rel = b - cube_xyz
        t_rel = t - cube_xyz
        print(f"  {link:17s}: base_rel={np.round(b_rel,4)} (z={b[2]:.4f}), tip_rel={np.round(t_rel,4)} (z={t[2]:.4f})")

