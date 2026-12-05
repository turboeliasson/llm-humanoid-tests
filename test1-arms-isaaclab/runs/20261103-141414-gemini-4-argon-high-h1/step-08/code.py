from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's see how wrist_yaw, wrist_pitch, wrist_roll affect the hand orientation when PALM_POINT is at cube_xyz!
# Let's write a small posture/orientation IK or scan wrist_yaw & wrist_roll.
for wy in np.linspace(-1.1, 0.2, 8):
    for wr in [1.0, 1.3, 1.56]:
        q_seed = dict(q0)
        q_seed["right_wrist_yaw_joint"] = wy
        q_seed["right_wrist_roll_joint"] = wr
        # Solve IK using only the first 4 joints + wrist_pitch so wy and wr stay fixed!
        free_joints = [j for j in ARM_JOINTS["right"] if j not in ["right_wrist_yaw_joint", "right_wrist_roll_joint"]]
        q_sol, err = kin.ik_position(q_seed, "right_hand_C_MC", cube_xyz, free_joints, PALM_POINT["right"])
        if err < 0.005:
            q_full = dict(q_seed); q_full.update(q_sol)
            p_th = kin.position(q_full, "right_thumb_DP", (0.015, 0, 0))
            p_in = kin.position(q_full, "right_index_DP", (0.015, 0, 0))
            p_mid_mp = kin.position(q_full, "right_middle_MP")
            p_ring_mp = kin.position(q_full, "right_ring_MP")
            p_elb = kin.position(q_full, "right_elbow_link")
            print(f"wr={wr:.2f}, wy={wy:+.2f} (err={err*1000:.1f}mm) -> sp={q_full['right_shoulder_pitch_joint']:+.2f}, sr={q_full['right_shoulder_roll_joint']:+.2f}, sy={q_full['right_shoulder_yaw_joint']:+.2f}, elb={q_full['right_elbow_joint']:+.2f}, wp={q_full['right_wrist_pitch_joint']:+.2f} | th_z={p_th[2]:.4f}, in_z={p_in[2]:.4f}, mid_MP_z={p_mid_mp[2]:.4f}, ring_MP_z={p_ring_mp[2]:.4f}, elb_z={p_elb[2]:.3f}")

