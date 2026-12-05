from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's check for each fixed wrist_roll in [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.56]:
# What is the minimum possible |th_z - in_z| and maximum table clearance min_z when we optimize over the other 6 arm joints
# (subject to PALM_POINT == cube_xyz, joint limits with 0.15 rad margin, and elbow below shoulder)?

links_all = [
    "right_hand_C_MC", "right_thumb_PP", "right_thumb_DP",
    "right_index_PP", "right_index_MP", "right_index_DP",
    "right_middle_PP", "right_middle_MP", "right_middle_DP",
    "right_ring_PP", "right_ring_MP", "right_ring_DP",
    "right_pinky_PP", "right_pinky_MP", "right_pinky_DP"
]

# Let's test both with q0 middle/ring/pinky AND with straight/curled middle/ring/pinky
for wr in [-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.56]:
    best = None
    for wp in np.linspace(-0.42, 0.42, 9):
        for wy in np.linspace(-1.05, 0.6, 12):
            for sr_seed in [-0.4, -0.2, 0.0]:
                q_s = dict(q0)
                q_s["right_wrist_roll_joint"] = wr
                q_s["right_wrist_pitch_joint"] = wp
                q_s["right_wrist_yaw_joint"] = wy
                q_s["right_shoulder_roll_joint"] = sr_seed
                free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
                sol, err = kin.ik_position(q_s, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
                q_s.update(sol)
                if err < 0.005:
                    sol, err = kin.ik_position(q_s, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
                    q_s.update(sol)
                if err < 0.0015:
                    margins = [min(q_s[j] - kin.limits[j][0], kin.limits[j][1] - q_s[j]) for j in ARM_JOINTS["right"]]
                    if min(margins) < 0.15:
                        continue
                    p_el = kin.position(q_s, "right_elbow_link")
                    p_sh = kin.position(q_s, "right_shoulder_roll_link")
                    if p_el[2] > p_sh[2] - 0.05:
                        continue
                    p_th = kin.position(q_s, "right_thumb_DP", (0.015, 0, 0))
                    p_in = kin.position(q_s, "right_index_DP", (0.015, 0, 0))
                    dz = abs(p_th[2] - p_in[2])
                    min_z = min(kin.position(q_s, l)[2] for l in links_all)
                    # score: want min_z > 1.045 and small dz and small |sr|, |sy|
                    score = dz - 0.5 * min(0.0, min_z - 1.050) + 0.05 * (abs(q_s["right_shoulder_roll_joint"] + 0.2) + abs(q_s["right_shoulder_yaw_joint"]))
                    if best is None or score < best[0]:
                        best = (score, dz, min_z, p_th[2], p_in[2], dict(q_s))
    if best:
        sc, dz, mz, thz, inz, qs = best
        print(f"wr={wr:+.2f}: |th_z-in_z|={dz*100:.2f}cm (th={thz:.4f}, in={inz:.4f}), min_z_q0={mz:.4f} | sp={qs['right_shoulder_pitch_joint']:+.2f} sr={qs['right_shoulder_roll_joint']:+.2f} sy={qs['right_shoulder_yaw_joint']:+.2f} elb={qs['right_elbow_joint']:+.2f} wp={qs['right_wrist_pitch_joint']:+.2f} wy={qs['right_wrist_yaw_joint']:+.2f}")
    else:
        print(f"wr={wr:+.2f}: no valid solution")

