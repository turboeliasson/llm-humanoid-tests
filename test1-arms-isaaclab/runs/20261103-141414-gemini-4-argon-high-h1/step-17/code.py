from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's see: at cube_xyz, what is the full range of R_hand achievable across ALL valid 7-DOF arm solutions?
# Let's grid-sample (wrist_roll, wrist_pitch, wrist_yaw) and solve 4-DOF IK for (sp, sr, sy, elb)!
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

results = []
for wr in np.linspace(-1.5, 2.2, 16):
    for wp in np.linspace(-0.45, 0.45, 7):
        for wy in np.linspace(-1.05, 0.8, 8):
            q_seed = dict(q0)
            q_seed["right_wrist_roll_joint"] = wr
            q_seed["right_wrist_pitch_joint"] = wp
            q_seed["right_wrist_yaw_joint"] = wy
            q_sol, err = kin.ik_position(q_seed, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
            if err < 0.005:
                q_seed.update(q_sol)
                q_sol, err = kin.ik_position(q_seed, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
                q_seed.update(q_sol)
            if err < 0.0015:
                # Check joint margins
                margins = [min(q_seed[j] - kin.limits[j][0], kin.limits[j][1] - q_seed[j]) for j in ARM_JOINTS["right"]]
                if min(margins) >= 0.12:
                    p_th = kin.position(q_seed, "right_thumb_DP", (0.015, 0, 0))
                    p_in = kin.position(q_seed, "right_index_DP", (0.015, 0, 0))
                    p_el = kin.position(q_seed, "right_elbow_link")
                    p_sh = kin.position(q_seed, "right_shoulder_roll_link")
                    # Check min_z of all hand links (with q0 fingers)
                    links = ["right_hand_C_MC", "right_thumb_PP", "right_thumb_DP", "right_index_PP", "right_index_MP", "right_index_DP",
                             "right_middle_PP", "right_middle_MP", "right_middle_DP", "right_ring_MP", "right_ring_DP", "right_pinky_MP", "right_pinky_DP"]
                    min_z_q0 = min(kin.position(q_seed, l)[2] for l in links)
                    results.append((abs(p_th[2] - p_in[2]), min_z_q0, wr, wp, wy, q_seed, p_th, p_in, p_el[2] - p_sh[2]))

print(f"Found {len(results)} valid 7-DOF solutions with margin >= 0.12 rad and err < 1.5mm!")
# Sort by min_z_q0 descending or |th_z - in_z| ascending
results.sort(key=lambda x: (-x[1], x[0]))
print("\nTop 15 by highest table clearance (min_z_q0):")
for dz_ti, min_z, wr, wp, wy, q_s, p_th, p_in, elb_rel_sh in results[:15]:
    print(f"  min_z={min_z:.4f}, |th_z-in_z|={dz_ti:.4f} (th_z={p_th[2]:.4f}, in_z={p_in[2]:.4f}) | wr={wr:+.2f}, wp={wp:+.2f}, wy={wy:+.2f}, sp={q_s['right_shoulder_pitch_joint']:+.2f}, sr={q_s['right_shoulder_roll_joint']:+.2f}, sy={q_s['right_shoulder_yaw_joint']:+.2f}, elb={q_s['right_elbow_joint']:+.2f} | elb_z-sh_z={elb_rel_sh:+.3f}")

print("\nSolutions with wr >= 0.8 sorted by min_z_q0:")
res_wr = [r for r in results if r[2] >= 0.8]
res_wr.sort(key=lambda x: -x[1])
for dz_ti, min_z, wr, wp, wy, q_s, p_th, p_in, elb_rel_sh in res_wr[:15]:
    print(f"  min_z={min_z:.4f}, |th_z-in_z|={dz_ti:.4f} (th_z={p_th[2]:.4f}, in_z={p_in[2]:.4f}) | wr={wr:+.2f}, wp={wp:+.2f}, wy={wy:+.2f}, sp={q_s['right_shoulder_pitch_joint']:+.2f}, sr={q_s['right_shoulder_roll_joint']:+.2f}, sy={q_s['right_shoulder_yaw_joint']:+.2f}, elb={q_s['right_elbow_joint']:+.2f} | elb_z-sh_z={elb_rel_sh:+.3f}")

