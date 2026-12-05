from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Let's build a clean 6D Pose IK solver (position of PALM_POINT + orientation of right_hand_C_MC)
# using damped least squares with numerical Jacobians and posture regularization!

def rot_err_vec(R_cur, R_des):
    R_rel = R_des @ R_cur.T
    tr = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(tr)
    if angle < 1e-7:
        return np.zeros(3)
    axis = np.array([R_rel[2,1] - R_rel[1,2], R_rel[0,2] - R_rel[2,0], R_rel[1,0] - R_rel[0,1]]) / (2.0 * np.sin(angle))
    return angle * axis

def solve_pose_ik(q_seed, target_xyz, R_des, rot_weight=0.25, post_weight=0.02, q_nom=None, n_iter=80):
    q = dict(q_seed)
    joints = ARM_JOINTS["right"]
    if q_nom is None:
        q_nom = q_seed
    eps = 1e-5
    for it in range(n_iter):
        T_cur = kin.fk(q, "right_hand_C_MC")
        R_cur = T_cur[:3, :3]
        p_cur = kin.position(q, "right_hand_C_MC", PALM_POINT["right"])
        e_pos = target_xyz - p_cur
        e_rot = rot_err_vec(R_cur, R_des) * rot_weight
        err6 = np.concatenate([e_pos, e_rot])
        if np.linalg.norm(e_pos) < 1e-4 and np.linalg.norm(e_rot) < 1e-3:
            break
        J = np.zeros((6, len(joints)))
        for idx, j in enumerate(joints):
            orig = q[j]
            q[j] = orig + eps
            T_p = kin.fk(q, "right_hand_C_MC")
            p_p = kin.position(q, "right_hand_C_MC", PALM_POINT["right"])
            q[j] = orig
            J[:3, idx] = (p_p - p_cur) / eps
            J[3:, idx] = rot_err_vec(R_cur, T_p[:3, :3]) * rot_weight / eps
        # Posture gradient towards q_nom and away from limits
        dq_nom = np.array([q_nom[j] - q[j] for j in joints])
        lam = 0.01
        H = J.T @ J + (lam + post_weight) * np.eye(len(joints))
        rhs = J.T @ err6 + post_weight * dq_nom
        dq = np.linalg.solve(H, rhs)
        # step clip
        max_step = np.max(np.abs(dq))
        if max_step > 0.15:
            dq *= 0.15 / max_step
        for idx, j in enumerate(joints):
            lo, hi = kin.limits[j]
            q[j] = float(np.clip(q[j] + dq[idx], lo + 0.12, hi - 0.12))
    p_final = kin.position(q, "right_hand_C_MC", PALM_POINT["right"])
    R_final = kin.fk(q, "right_hand_C_MC")[:3, :3]
    pos_err = np.linalg.norm(target_xyz - p_final)
    ang_err = np.linalg.norm(rot_err_vec(R_final, R_des))
    return q, pos_err, ang_err

# First get a nice R_des at grasp using wr=-0.50, wp=0.20, wy=-0.35
q_init = dict(q0)
q_init["right_wrist_roll_joint"] = -0.50
q_init["right_wrist_pitch_joint"] = 0.20
q_init["right_wrist_yaw_joint"] = -0.35
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]
for _ in range(4):
    sol, _ = kin.ik_position(q_init, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
    q_init.update(sol)
R_des = kin.fk(q_init, "right_hand_C_MC")[:3, :3]
print("R_des:\n", np.round(R_des, 4))

# Test solving across the whole vertical trajectory: z_offset from 0.0 to +0.15
q_prev = dict(q_init)
for dz in [0.08, 0.04, 0.00, 0.025, 0.08, 0.14]:
    tgt = cube_xyz + np.array([0.0, 0.0, dz])
    q_sol, perr, aerr = solve_pose_ik(q_prev, tgt, R_des, rot_weight=0.3, post_weight=0.01, q_nom=q_init)
    q_prev = dict(q_sol)
    margins = {j: min(q_sol[j] - kin.limits[j][0], kin.limits[j][1] - q_sol[j]) for j in ARM_JOINTS["right"]}
    min_m_j = min(margins, key=margins.get)
    p_th = kin.position(q_sol, "right_thumb_DP", (0.015, 0, 0))
    p_in = kin.position(q_sol, "right_index_DP", (0.015, 0, 0))
    print(f"dz={dz:+.3f}: pos_err={perr*1000:.2f}mm, ang_err={ np.degrees(aerr):.2f}deg, min_margin={margins[min_m_j]:.3f} ({min_m_j.replace('right_','').replace('_joint','')}) | th_z-tgt_z={p_th[2]-tgt[2]:+.4f}, in_z-tgt_z={p_in[2]-tgt[2]:+.4f}")
    print("   joints:", {j.replace('right_','').replace('_joint',''): round(q_sol[j], 3) for j in ARM_JOINTS["right"]})

