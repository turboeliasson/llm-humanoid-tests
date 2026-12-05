from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

# Average several observations at hover to get accurate cube_xyz and hand_point droop
cube_readings = []
hp_readings = []
for _ in range(6):
    o = robot.observe()
    cube_readings.append(o["perceived_objects"]["orange_cube"]["position"])
    hp_readings.append(hand_point(o, "right"))

obs = o
q_cur = dict(obs["joint_pos"])
cube_xyz = np.mean(cube_readings, axis=0)
actual_hp = np.mean(hp_readings, axis=0)
model_hp = kin.position(q_cur, "right_hand_C_MC", PALM_POINT["right"])
print("Averaged cube_xyz :", np.round(cube_xyz, 4), "std:", np.round(np.std(cube_readings, axis=0), 4))
print("Averaged actual_hp:", np.round(actual_hp, 4))
print("Model hp at q_cur :", np.round(model_hp, 4))
print("Bodies right now  :")
for b in ["right_hand_C_MC", "right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]:
    print(f"  {b:18s}: {np.round(obs['bodies'][b], 4)}")

# Let's check what the commanded hover target was in the previous call:
# In the previous call, hover_target was [-0.0683, -0.1494, 1.1400], and actual_hp is [-0.0700, -0.1500, 1.1307]
# So droop (actual - cmd) = [-0.0017, -0.0006, -0.0093]!

# Now let's check thumb & index OPEN finger angles at grasp_xyz = cube_xyz
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
q_g = dict(q_cur)
for _ in range(8):
    sol, err = kin.ik_position(q_g, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
    q_g.update(sol)
print(f"\nIK at cube_xyz err={err*1000:.3f}mm")

# Scan thumb open angles so that at grasp_xyz:
# thumb_PP and thumb_DP (base, mid, tip) all have dx <= -0.038 (well behind cube -0.025) AND dz >= -0.008 (z >= 1.052, well above table 1.035)
for cmc_fe in [1.65, 1.75, 1.82]:
    for cmc_aa in [-0.30, -0.20, -0.10]:
        for mcp_fe in [-0.20, 0.0, 0.20, 0.40]:
            q_t = dict(q_g)
            q_t["right_thumb_CMC_FE"] = cmc_fe
            q_t["right_thumb_CMC_AA"] = cmc_aa
            q_t["right_thumb_MCP_FE"] = mcp_fe
            q_t["right_thumb_MCP_AA"] = -0.10
            q_t["right_thumb_IP"] = 0.0
            pp_b = kin.position(q_t, "right_thumb_PP", (0,0,0)) - cube_xyz
            dp_b = kin.position(q_t, "right_thumb_DP", (0,0,0)) - cube_xyz
            dp_m = kin.position(q_t, "right_thumb_DP", (0.015,0,0)) - cube_xyz
            dp_t = kin.position(q_t, "right_thumb_DP", (0.028,0,0)) - cube_xyz
            max_x = max(pp_b[0], dp_b[0], dp_m[0], dp_t[0])
            min_z = min(pp_b[2], dp_b[2], dp_m[2], dp_t[2])
            if max_x <= -0.038 and min_z >= -0.008 and abs(dp_m[1]) < 0.012:
                print(f"Thumb OPEN (cmc_fe={cmc_fe:.2f}, cmc_aa={cmc_aa:+.2f}, mcp_fe={mcp_fe:+.2f}): dp_base={np.round(dp_b,4)}, dp_mid={np.round(dp_m,4)}, dp_tip={np.round(dp_t,4)}")

