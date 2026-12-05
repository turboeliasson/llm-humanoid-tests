from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's check what R_hand is when all arm joints are 0, or when reaching forward with different wrist_roll / wrist_pitch / wrist_yaw
# Better yet, let's write a pose IK solver (position + orientation) and also test scanning wrist orientations or target R_hand!

def rot_err(R_cur, R_des):
    R_rel = R_des @ R_cur.T
    tr = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(tr)
    if angle < 1e-6:
        return np.zeros(3)
    axis = np.array([R_rel[2,1] - R_rel[1,2], R_rel[0,2] - R_rel[2,0], R_rel[1,0] - R_rel[0,1]]) / (2.0 * np.sin(angle))
    return angle * axis

# Let's see what happens when we vary wrist_roll, wrist_pitch, wrist_yaw, shoulder_roll while keeping PALM_POINT at cube_xyz!
# We can run nullspace / weighted DLS IK that optimizes:
# 1. PALM_POINT == target_xyz
# 2. thumb_DP and index_DP at same z (or desired R_hand)
# First let's see what R_hand is achievable at cube_xyz by varying wrist_roll_joint from -1.5 to +2.0!

for wr in np.linspace(-0.5, 2.2, 10):
    q_seed = dict(q0)
    q_seed["right_wrist_roll_joint"] = wr
    # Do position IK on the other joints or all joints with strong weight on wrist_roll
    q_sol, err = kin.ik_position(q_seed, "right_hand_C_MC", cube_xyz, ARM_JOINTS["right"], PALM_POINT["right"])
    q_full = dict(q0); q_full.update(q_sol)
    p_th = kin.position(q_full, "right_thumb_DP", (0.015, 0, 0))
    p_in = kin.position(q_full, "right_index_DP", (0.015, 0, 0))
    p_mid_mp = kin.position(q_full, "right_middle_MP")
    p_ring_mp = kin.position(q_full, "right_ring_MP")
    print(f"seed wr={wr:+.2f} -> sol wr={q_sol['right_wrist_roll_joint']:+.2f}, wp={q_sol['right_wrist_pitch_joint']:+.2f}, wy={q_sol['right_wrist_yaw_joint']:+.2f} | th_z={p_th[2]:.4f}, in_z={p_in[2]:.4f}, mid_MP_z={p_mid_mp[2]:.4f}, ring_MP_z={p_ring_mp[2]:.4f}")

