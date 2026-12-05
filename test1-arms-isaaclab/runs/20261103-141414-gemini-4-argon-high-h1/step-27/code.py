from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

# Let's check the direction of v_pinch_world = (p_in - p_th) / |p_in - p_th| across all reachable wrist orientations!
links_all = [
    "right_hand_C_MC", "right_thumb_PP", "right_thumb_DP",
    "right_index_PP", "right_index_MP", "right_index_DP",
    "right_middle_PP", "right_middle_MP", "right_middle_DP",
    "right_ring_PP", "right_ring_MP", "right_ring_DP",
    "right_pinky_PP", "right_pinky_MP", "right_pinky_DP"
]

candidates = []
for wr in np.linspace(-1.6, 1.6, 17):
    for wp in np.linspace(-0.42, 0.42, 7):
        for wy in np.linspace(-1.0, 0.6, 9):
            q_s = dict(q0)
            q_s["right_wrist_roll_joint"] = wr
            q_s["right_wrist_pitch_joint"] = wp
            q_s["right_wrist_yaw_joint"] = wy
            sol, err = kin.ik_position(q_s, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
            q_s.update(sol)
            if err < 0.005:
                sol, err = kin.ik_position(q_s, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
                q_s.update(sol)
            if err < 0.0015:
                margins = [min(q_s[j] - kin.limits[j][0], kin.limits[j][1] - q_s[j]) for j in ARM_JOINTS["right"]]
                if min(margins) < 0.15:
                    continue
                p_th = kin.position(q_s, "right_thumb_DP", (0.015, 0, 0))
                p_in = kin.position(q_s, "right_index_DP", (0.015, 0, 0))
                v = p_in - p_th
                v_unit = v / np.linalg.norm(v)
                min_z = min(kin.position(q_s, l)[2] for l in links_all)
                if min_z > 1.045 and abs(v_unit[2]) < 0.25:
                    candidates.append((v_unit, min_z, wr, wp, wy, dict(q_s), p_th, p_in))

print(f"Found {len(candidates)} candidates with min_z > 1.045 and |v_z| < 0.25")
# Sort by most aligned with X axis (|v_unit[0]| largest)
candidates.sort(key=lambda x: -abs(x[0][0]))
print("\nMost X-aligned (front-back pinch):")
for v_u, mz, wr, wp, wy, qs, p_th, p_in in candidates[:8]:
    print(f"  v_pinch={np.round(v_u, 3)}, min_z={mz:.4f} | wr={wr:+.2f}, wp={wp:+.2f}, wy={wy:+.2f}, sp={qs['right_shoulder_pitch_joint']:+.2f}, sr={qs['right_shoulder_roll_joint']:+.2f}, sy={qs['right_shoulder_yaw_joint']:+.2f}, elb={qs['right_elbow_joint']:+.2f}")

# Sort by most aligned with Y axis (|v_unit[1]| largest)
candidates.sort(key=lambda x: -abs(x[0][1]))
print("\nMost Y-aligned (left-right pinch):")
for v_u, mz, wr, wp, wy, qs, p_th, p_in in candidates[:8]:
    print(f"  v_pinch={np.round(v_u, 3)}, min_z={mz:.4f} | wr={wr:+.2f}, wp={wp:+.2f}, wy={wy:+.2f}, sp={qs['right_shoulder_pitch_joint']:+.2f}, sr={qs['right_shoulder_roll_joint']:+.2f}, sy={qs['right_shoulder_yaw_joint']:+.2f}, elb={qs['right_elbow_joint']:+.2f}")

