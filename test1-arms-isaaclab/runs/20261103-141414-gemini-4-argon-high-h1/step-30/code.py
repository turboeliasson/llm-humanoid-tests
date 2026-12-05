from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

# Let's test wr = -0.95, wp = -0.05, wy = -0.10 (and nearby values) at hover, grasp, lift
for (wr, wp, wy) in [(-0.95, -0.05, -0.10), (-1.00, -0.08, -0.08), (-0.85, 0.00, -0.15)]:
    q_g = dict(q0)
    q_g["right_wrist_roll_joint"] = wr
    q_g["right_wrist_pitch_joint"] = wp
    q_g["right_wrist_yaw_joint"] = wy
    for _ in range(6):
        sol, err = kin.ik_position(q_g, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
        q_g.update(sol)
    print(f"\n=== Test wrist (wr={wr}, wp={wp}, wy={wy}) grasp err={err*1000:.2f}mm ===")
    for j in ARM_JOINTS["right"]:
        lo, hi = kin.limits[j]
        print(f"  {j:28s}: {q_g[j]:+.4f} (margin={min(q_g[j]-lo, hi-q_g[j]):.3f})")

    # Now let's find open finger joints where thumb_DP is at (dx ~ -0.048, dy ~ 0, dz ~ +0.005)
    # and index_DP is at (dx ~ +0.045, dy ~ 0, dz ~ +0.005)!
    for th_fe in [1.75, 1.82]:
        for th_aa in [-0.10, 0.0, 0.05]:
            q_o = dict(q_g)
            q_o.update({
                "right_thumb_CMC_FE": th_fe,
                "right_thumb_CMC_AA": th_aa,
                "right_thumb_MCP_FE": -0.50,
                "right_thumb_MCP_AA": 0.05,
                "right_thumb_IP": 0.0,
                "right_index_MCP_FE": 0.50,
                "right_index_MCP_AA": 0.29,
                "right_index_PIP": 0.35,
                "right_index_DIP": 0.0,
            })
            th_b = kin.position(q_o, "right_thumb_DP", (0,0,0)) - cube_xyz
            th_m = kin.position(q_o, "right_thumb_DP", (0.015,0,0)) - cube_xyz
            th_t = kin.position(q_o, "right_thumb_DP", (0.028,0,0)) - cube_xyz
            in_b = kin.position(q_o, "right_index_DP", (0,0,0)) - cube_xyz
            in_m = kin.position(q_o, "right_index_DP", (0.015,0,0)) - cube_xyz
            in_t = kin.position(q_o, "right_index_DP", (0.028,0,0)) - cube_xyz
            print(f"  Open (th_fe={th_fe}, th_aa={th_aa:+.2f}):")
            print(f"    thumb_DP rel: base={np.round(th_b,4)}, mid={np.round(th_m,4)}, tip={np.round(th_t,4)}")
            print(f"    index_DP rel: base={np.round(in_b,4)}, mid={np.round(in_m,4)}, tip={np.round(in_t,4)}")

    # And check CLOSED (demo closed vs extra squeeze)
    q_c = dict(q_g)
    q_c.update({
        "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.03,
        "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55, "right_index_DIP": 0.03,
    })
    th_m_c = kin.position(q_c, "right_thumb_DP", (0.015,0,0)) - cube_xyz
    in_m_c = kin.position(q_c, "right_index_DP", (0.015,0,0)) - cube_xyz
    print(f"  Closed demo: th_mid={np.round(th_m_c,4)}, in_mid={np.round(in_m_c,4)}, gap={np.round(in_m_c - th_m_c, 4)}")

