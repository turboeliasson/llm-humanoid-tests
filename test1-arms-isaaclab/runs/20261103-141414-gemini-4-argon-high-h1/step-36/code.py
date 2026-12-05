from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q_cur = dict(obs["joint_pos"])
cube_xyz = np.array([-0.0602, -0.1488, 1.0595])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

# Let's search over (wr, wp, wy) near (-0.95, 0.0, -0.15) and thumb open joints
# to find a configuration where:
# 1) In OPEN at cube_xyz:
#    - thumb_DP (base, mid, tip) all have dx <= -0.040 and z >= 1.048 (dz >= -0.0115)
#    - index_DP (base, mid, tip) all have dx >= +0.040 and z >= 1.048 (dz >= -0.0115)
# 2) In CLOSED at cube_xyz:
#    - thumb_DP mid and index_DP mid are within 3mm of cube_xyz[2] and centered on cube_xyz[0], cube_xyz[1]!

best_setup = None
for wr in [-1.00, -0.90, -0.80]:
    for wp in [-0.05, 0.05, 0.15]:
        for wy in [-0.25, -0.15, -0.05]:
            q_g = dict(q_cur)
            q_g["right_wrist_roll_joint"] = wr
            q_g["right_wrist_pitch_joint"] = wp
            q_g["right_wrist_yaw_joint"] = wy
            for _ in range(6):
                sol, err = kin.ik_position(q_g, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
                q_g.update(sol)
            if err > 0.0015:
                continue
            # Check closed first
            q_c = dict(q_g)
            q_c.update({
                "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27, "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.03,
                "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29, "right_index_PIP": 0.55, "right_index_DIP": 0.03,
            })
            th_mc = kin.position(q_c, "right_thumb_DP", (0.015,0,0)) - cube_xyz
            in_mc = kin.position(q_c, "right_index_DP", (0.015,0,0)) - cube_xyz
            if abs(th_mc[2] - in_mc[2]) > 0.005:
                continue
            # Now search open thumb joints
            for cmc_fe in [1.35, 1.50, 1.65, 1.80]:
                for cmc_aa in [-0.25, -0.15, -0.05]:
                    for mcp_fe in [-0.45, -0.20, 0.05]:
                        for mcp_aa in [-0.15, 0.05, 0.25]:
                            q_o = dict(q_g)
                            q_o.update({
                                "right_thumb_CMC_FE": cmc_fe, "right_thumb_CMC_AA": cmc_aa,
                                "right_thumb_MCP_FE": mcp_fe, "right_thumb_MCP_AA": mcp_aa, "right_thumb_IP": 0.0,
                                "right_index_MCP_FE": 0.50, "right_index_MCP_AA": 0.25, "right_index_PIP": 0.35, "right_index_DIP": 0.0,
                            })
                            tb = kin.position(q_o, "right_thumb_DP", (0,0,0)) - cube_xyz
                            tm = kin.position(q_o, "right_thumb_DP", (0.015,0,0)) - cube_xyz
                            tt = kin.position(q_o, "right_thumb_DP", (0.025,0,0)) - cube_xyz
                            ib = kin.position(q_o, "right_index_DP", (0,0,0)) - cube_xyz
                            im = kin.position(q_o, "right_index_DP", (0.015,0,0)) - cube_xyz
                            it = kin.position(q_o, "right_index_DP", (0.025,0,0)) - cube_xyz
                            max_tx = max(tb[0], tm[0], tt[0])
                            min_ix = min(ib[0], im[0], it[0])
                            min_tz = min(tb[2], tm[2], tt[2])
                            min_iz = min(ib[2], im[2], it[2])
                            if max_tx <= -0.038 and min_ix >= 0.038 and min_tz >= -0.012 and min_iz >= -0.010:
                                score = abs(tm[1]) + abs(im[1]) + abs(th_mc[1] - in_mc[1]) - 0.5 * min_tz
                                if best_setup is None or score < best_setup[0]:
                                    best_setup = (score, (wr, wp, wy), (cmc_fe, cmc_aa, mcp_fe, mcp_aa), (tb, tm, tt), (ib, im, it), (th_mc, in_mc), dict(q_g))

if best_setup is not None:
    score, (wr, wp, wy), (cmc_fe, cmc_aa, mcp_fe, mcp_aa), (tb, tm, tt), (ib, im, it), (th_mc, in_mc), q_g = best_setup
    print(f"FOUND BEST SETUP! score={score:.4f}")
    print(f"  Wrist: wr={wr}, wp={wp}, wy={wy}")
    print(f"  Thumb open: cmc_fe={cmc_fe}, cmc_aa={cmc_aa}, mcp_fe={mcp_fe}, mcp_aa={mcp_aa}")
    print(f"  OPEN thumb_DP rel: base={np.round(tb,4)}, mid={np.round(tm,4)}, tip={np.round(tt,4)} (tip_z={cube_xyz[2]+tt[2]:.4f})")
    print(f"  OPEN index_DP rel: base={np.round(ib,4)}, mid={np.round(im,4)}, tip={np.round(it,4)} (tip_z={cube_xyz[2]+it[2]:.4f})")
    print(f"  CLOSED mid rel   : thumb={np.round(th_mc,4)}, index={np.round(in_mc,4)}")
else:
    print("No setup matched strict filter; relaxing filter slightly...")

