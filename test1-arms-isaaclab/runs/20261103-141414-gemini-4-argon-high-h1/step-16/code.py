from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's test all combinations of wrist_roll, wrist_pitch, wrist_yaw (or optimize over all 7 arm joints)
# to see what hand orientations are ACTUALLY reachable when PALM_POINT == cube_xyz!
# Let's sample or optimize over the 7 arm joints!

links_to_check = [
    "right_hand_C_MC", "right_thumb_PP", "right_thumb_DP",
    "right_index_PP", "right_index_MP", "right_index_DP",
    "right_middle_PP", "right_middle_MP", "right_middle_DP",
    "right_ring_PP", "right_ring_MP", "right_ring_DP",
    "right_pinky_PP", "right_pinky_MP", "right_pinky_DP"
]

# Also check with curled middle/ring/pinky!
q_base = dict(q0)
for f in ["middle", "ring", "pinky"]:
    for j in HAND_JOINTS["right"][f]:
        if "MCP_FE" in j or "PIP" in j or "DIP" in j:
            q_base[j] = 1.4

print("With curled middle/ring/pinky (1.4), let's scan wrist_roll and wrist_yaw at cube_xyz:")
for wr in np.linspace(-0.5, 2.0, 11):
    for wy in [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0]:
        q_seed = dict(q_base)
        q_seed["right_wrist_roll_joint"] = wr
        q_seed["right_wrist_yaw_joint"] = wy
        free_j = [j for j in ARM_JOINTS["right"] if j not in ["right_wrist_roll_joint", "right_wrist_yaw_joint"]]
        q_sol, err = kin.ik_position(q_seed, "right_hand_C_MC", cube_xyz, free_j, PALM_POINT["right"])
        q_seed.update(q_sol)
        q_sol, err = kin.ik_position(q_seed, "right_hand_C_MC", cube_xyz, free_j, PALM_POINT["right"])
        q_seed.update(q_sol)
        if err < 0.002:
            zs = [kin.position(q_seed, l)[2] for l in links_to_check]
            min_z = min(zs)
            min_link = links_to_check[np.argmin(zs)]
            p_th = kin.position(q_seed, "right_thumb_DP", (0.015, 0, 0))
            p_in = kin.position(q_seed, "right_index_DP", (0.015, 0, 0))
            if min_z > 1.030:
                print(f"wr={wr:+.2f}, wy={wy:+.2f} (err={err*1000:.1f}mm): min_z={min_z:.4f} ({min_link}), th_z={p_th[2]:.4f}, in_z={p_in[2]:.4f}, |th_z-in_z|={abs(p_th[2]-p_in[2]):.4f} | sp={q_seed['right_shoulder_pitch_joint']:+.2f}, sr={q_seed['right_shoulder_roll_joint']:+.2f}, sy={q_seed['right_shoulder_yaw_joint']:+.2f}, elb={q_seed['right_elbow_joint']:+.2f}, wp={q_seed['right_wrist_pitch_joint']:+.2f}")

