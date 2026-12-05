We will now complete the tightening of the pinch and perform a 7 cm vertical test lift with `watch=False` so noisy vision Z estimates do not prematurely interrupt the trajectory. If the cube rises with the hand, we will lift it to at least 15 cm above the table and hold for 2.2 seconds; otherwise, from the elevated hover pose we will align the hand for a level-jaw pinch at `z = 1.058` and close symmetrically onto the cube.

```python
obs = robot.observe()
q_cur = dict(obs["joint_pos"])

# Compute distal pad offsets in right_thumb_DP and right_index_DP frames from NVIDIA reference pinch
q_nvidia = dict(q_cur)
q_nvidia.update({
    "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27,
    "right_thumb_MCP_FE": -0.49, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95, "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.55, "right_index_DIP": 0.03,
})
p_palm_nv = kin.position(q_nvidia, "right_hand_C_MC", PALM_POINT["right"])
thumb_pad_offset_dp = tuple((np.linalg.inv(kin.fk(q_nvidia, "right_thumb_DP")) @ np.append(p_palm_nv, 1.0))[:3])
index_pad_offset_dp = tuple((np.linalg.inv(kin.fk(q_nvidia, "right_index_DP")) @ np.append(p_palm_nv, 1.0))[:3])

q_other_fingers = {
    "right_middle_MCP_FE": 0.45, "right_middle_MCP_AA": 0.28, "right_middle_PIP": 1.40, "right_middle_DIP": 1.25,
    "right_ring_MCP_FE": 0.20,   "right_ring_MCP_AA": 0.28,   "right_ring_PIP": 1.50,   "right_ring_DIP": 1.25,
    "right_pinky_CMC": 0.05,     "right_pinky_MCP_FE": 0.15,  "right_pinky_MCP_AA": 0.28, "right_pinky_PIP": 1.55, "right_pinky_DIP": 1.25,
}

q_tight_fingers = {
    "right_thumb_CMC_FE": 1.85, "right_thumb_CMC_AA": 0.30,
    "right_thumb_MCP_FE": -0.25, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.38,
    "right_index_MCP_FE": 1.12, "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.72, "right_index_DIP": 0.25,
}
q_tight_fingers.update(q_other_fingers)

arm_joints = ARM_JOINTS["right"]
ik_joints_10 = WAIST_JOINTS + ARM_JOINTS["right"]

def solve_pose_ik(q_seed, target_xyz, target_rot, joints, offset_local, iters=40, damping=1.5e-2):
    q = dict(q_seed)
    eps = 1e-4
    for _ in range(iters):
        T = kin.fk(q, "right_hand_C_MC")
        R = T[:3, :3]
        p = T[:3, 3] + R @ offset_local
        e_pos = target_xyz - p
        R_err = target_rot @ R.T
        e_rot = 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1]
        ])
        err6 = np.concatenate([e_pos, 0.35 * e_rot])
        if np.linalg.norm(e_pos) < 1.5e-4 and np.linalg.norm(e_rot) < 4e-3:
            break
        J = np.zeros((6, len(joints)))
        for idx, jname in enumerate(joints):
            qp = dict(q)
            qp[jname] += eps
            Tp = kin.fk(qp, "right_hand_C_MC")
            Rp = Tp[:3, :3]
            pp = Tp[:3, 3] + Rp @ offset_local
            Rp_err = Rp @ R.T
            dw = 0.5 * np.array([
                Rp_err[2, 1] - Rp_err[1, 2],
                Rp_err[0, 2] - Rp_err[2, 0],
                Rp_err[1, 0] - Rp_err[0, 1]
            ]) / eps
            J[:, idx] = np.concatenate([(pp - p) / eps, 0.35 * dw])
        dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(6), err6)
        dq = np.clip(dq, -0.15, 0.15)
        for idx, jname in enumerate(joints):
            lo, hi = kin.limits[jname]
            q[jname] = float(np.clip(q[jname] + dq[idx], lo + 0.01, hi - 0.01))
    T_f = kin.fk(q, "right_hand_C_MC")
    p_f = T_f[:3, 3] + T_f[:3, :3] @ offset_local
    return q, float(np.linalg.norm(target_xyz - p_f))

# Step 1: Complete pinch tightening (0.5 s)
log("move_intent", intent="tighten thumb and index pinch on cube")
obs = robot.move_joints(q_tight_fingers, duration=0.5, watch=False)
q_after_tight = dict(obs["joint_pos"])
th_pad_0 = kin.position(q_after_tight, "right_thumb_DP", thumb_pad_offset_dp)
in_pad_0 = kin.position(q_after_tight, "right_index_DP", index_pad_offset_dp)
pad_gap_0 = float(np.linalg.norm(in_pad_0 - th_pad_0))
cube_0 = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print(f"After tighten -> pad_gap={pad_gap_0:.4f} m, th_pad={np.round(th_pad_0, 4)}, in_pad={np.round(in_pad_0, 4)}, cube={np.round(cube_0, 4)}")

# Step 2: Test lift 7 cm straight up (1.0 s)
T_hand_cur = kin.fk(q_after_tight, "right_hand_C_MC")
R_hand_cur = T_hand_cur[:3, :3].copy()
palm_loc = np.array(PALM_POINT["right"])
p_palm_0 = hand_point(obs, "right")

test_lift_target = p_palm_0 + np.array([0.0, 0.0, 0.070])
q_lift1, err_l1 = solve_pose_ik(q_after_tight, test_lift_target, R_hand_cur, arm_joints, palm_loc)
if err_l1 > 0.003:
    q_lift1, err_l1 = solve_pose_ik(q_after_tight, test_lift_target, R_hand_cur, ik_joints_10, palm_loc)

cmd_lift1 = {j: q_lift1[j] for j in ik_joints_10}
cmd_lift1.update(q_tight_fingers)
log("move_intent", intent="test lift orange cube 7 cm straight up")
obs = robot.move_joints(cmd_lift1, duration=1.0, watch=False)

q_after_l1 = dict(obs["joint_pos"])
th_pad_1 = kin.position(q_after_l1, "right_thumb_DP", thumb_pad_offset_dp)
in_pad_1 = kin.position(q_after_l1, "right_index_DP", index_pad_offset_dp)
pad_gap_1 = float(np.linalg.norm(in_pad_1 - th_pad_1))
dp_gap_1 = float(np.linalg.norm(np.array(obs["bodies"]["right_index_DP"]) - np.array(obs["bodies"]["right_thumb_DP"])))
cube_1 = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print(f"After 7 cm test lift -> pad_gap={pad_gap_1:.4f} m, dp_gap={dp_gap_1:.4f} m, hand_point={np.round(hand_point(obs, 'right'), 4)}, cube={np.round(cube_1, 4)}")

if cube_1[2] > 1.095 and pad_gap_1 > 0.025:
    print("Grasp confirmed! Lifting to >= 15 cm above table top and holding for 2.2 seconds.")
    full_lift_target = p_palm_0 + np.array([-0.02, 0.02, 0.155])
    q_lift2, err_l2 = solve_pose_ik(q_after_l1, full_lift_target, R_hand_cur, arm_joints, palm_loc)
    if err_l2 > 0.003:
        q_lift2, err_l2 = solve_pose_ik(q_after_l1, full_lift_target, R_hand_cur, ik_joints_10, palm_loc)

    cmd_lift2 = {j: q_lift2[j] for j in ik_joints_10}
    cmd_lift2.update(q_tight_fingers)
    log("move_intent", intent="lift orange cube to 15.5 cm above table")
    obs = robot.move_joints(cmd_lift2, duration=1.2, watch=False)
    t_start = obs["sim_time"]
    cube_top = np.array(obs["perceived_objects"]["orange_cube"]["position"])
    print(f"At full lift (t={t_start:.2f}s) -> hand_point={np.round(hand_point(obs, 'right'), 4)}, cube={np.round(cube_top, 4)}")

    log("move_intent", intent="hold orange cube stationary for 2.2 seconds")
    obs = robot.move_joints(cmd_lift2, duration=2.2, watch=False)
    t_end = obs["sim_time"]
    cube_end = np.array(obs["perceived_objects"]["orange_cube"]["position"])
    q_end = dict(obs["joint_pos"])
    pad_gap_end = float(np.linalg.norm(
        kin.position(q_end, "right_index_DP", index_pad_offset_dp) -
        kin.position(q_end, "right_thumb_DP", thumb_pad_offset_dp)
    ))
    print(f"After hold (t={t_end:.2f}s, held={t_end - t_start:.2f}s) -> pad_gap={pad_gap_end:.4f} m, cube={np.round(cube_end, 4)}")
    if cube_end[2] >= 1.145 and (t_end - t_start) >= 2.0:
        print("TASK_COMPLETE")
else:
    print("Cube remained on table; executing level-jaw re-grasp from hover.")
    # Level-jaw open and contact postures with thumb_CMC_FE = 1.78..1.87 so thumb & index pads stay in the same plane
    q_open_level = {
        "right_thumb_CMC_FE": 1.78, "right_thumb_CMC_AA": 0.22,
        "right_thumb_MCP_FE": -0.53, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.0,
        "right_index_MCP_FE": 0.32, "right_index_MCP_AA": 0.29,
        "right_index_PIP": 0.28, "right_index_DIP": 0.02,
    }
    q_open_level.update(q_other_fingers)

    q_contact_level = {
        "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.27,
        "right_thumb_MCP_FE": -0.44, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.14,
        "right_index_MCP_FE": 0.86, "right_index_MCP_AA": 0.29,
        "right_index_PIP": 0.48, "right_index_DIP": 0.06,
    }
    q_contact_level.update(q_other_fingers)

    q_squeeze_level = {
        "right_thumb_CMC_FE": 1.87, "right_thumb_CMC_AA": 0.28,
        "right_thumb_MCP_FE": -0.30, "right_thumb_MCP_AA": 0.0, "right_thumb_IP": 0.30,
        "right_index_MCP_FE": 1.10, "right_index_MCP_AA": 0.29,
        "right_index_PIP": 0.68, "right_index_DIP": 0.20,
    }
    q_squeeze_level.update(q_other_fingers)

    T_h_now = kin.fk(q_after_l1, "right_hand_C_MC")
    R_h_now = T_h_now[:3, :3].copy()
    T_h_inv = np.linalg.inv(T_h_now)

    def to_hand_local(q_f, link, offset=(0.0, 0.0, 0.0)):
        qt = dict(q_after_l1)
        qt.update(q_f)
        return (T_h_inv @ np.append(kin.position(qt, link, offset), 1.0))[:3]

    th_open_l = to_hand_local(q_open_level, "right_thumb_DP", thumb_pad_offset_dp)
    in_open_l = to_hand_local(q_open_level, "right_index_DP", index_pad_offset_dp)
    th_cont_l = to_hand_local(q_contact_level, "right_thumb_DP", thumb_pad_offset_dp)
    in_cont_l = to_hand_local(q_contact_level, "right_index_DP", index_pad_offset_dp)

    # Control point is midpoint of contact pads; align R_level so contact pad vector is strictly horizontal (world Z = 0)
    ctrl_loc = 0.5 * (th_cont_l + in_cont_l)
    jaw_vec = in_cont_l - th_cont_l
    v_w = R_h_now @ jaw_vec
    v_n = v_w / np.linalg.norm(v_w)
    v_h = np.array([v_n[0], v_n[1], 0.0])
    v_h = v_h / np.linalg.norm(v_h)
    ax = np.cross(v_n, v_h)
    sa = np.linalg.norm(ax)
    ca = float(np.dot(v_n, v_h))
    if sa > 1e-6:
        ax = ax / sa
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R_level = (np.eye(3) + sa * K + (1.0 - ca) * (K @ K)) @ R_h_now
    else:
        R_level = R_h_now.copy()

    # Step 3a: Open fingers and align R_level at hover (z = 1.115)
    cube_xy = np.mean(np.array([[0.0703, -0.3372], [0.0732, -0.3477], cube_0[:2], cube_1[:2]]), axis=0)
    hover_xyz = np.array([cube_xy[0], cube_xy[1], 1.115])
    q_h, err_h = solve_pose_ik(q_after_l1, hover_xyz, R_level, arm_joints, ctrl_loc)
    if err_h > 0.002:
        q_h, err_h = solve_pose_ik(q_after_l1, hover_xyz, R_level, ik_joints_10, ctrl_loc)
    cmd_h = {j: q_h[j] for j in ik_joints_10}
    cmd_h.update(q_open_level)
    log("move_intent", intent="open fingers and align level jaw at hover")
    obs = robot.move_joints(cmd_h, duration=1.0, watch=False)

    q_after_h = dict(obs["joint_pos"])
    th_pad_h = kin.position(q_after_h, "right_thumb_DP", thumb_pad_offset_dp)
    in_pad_h = kin.position(q_after_h, "right_index_DP", index_pad_offset_dp)
    cube_2 = np.array(obs["perceived_objects"]["orange_cube"]["position"])
    cube_xy = np.mean(np.array([cube_0[:2], cube_1[:2], cube_2[:2]]), axis=0)
    print(f"At aligned hover -> open_pad_gap={np.linalg.norm(in_pad_h - th_pad_h):.4f} m, th_pad={np.round(th_pad_h, 4)}, in_pad={np.round(in_pad_h, 4)}, cube_xy={np.round(cube_xy, 4)}")

    # Step 3b: Descend straight down so contact pad midpoint is at [cube_x, cube_y, 1.058]
    grasp_xyz = np.array([cube_xy[0], cube_xy[1], 1.058])
    q_d, err_d = solve_pose_ik(q_after_h, grasp_xyz, R_level, arm_joints, ctrl_loc)
    if err_d > 0.002:
        q_d, err_d = solve_pose_ik(q_after_h, grasp_xyz, R_level, ik_joints_10, ctrl_loc)
    cmd_d = {j: q_d[j] for j in ik_joints_10}
    cmd_d.update(q_open_level)
    log("move_intent", intent="descend open hand to level pre-grasp at z=1.058")
    obs = robot.move_joints(cmd_d, duration=1.0, watch=False)

    q_after_d = dict(obs["joint_pos"])
    th_pad_d = kin.position(q_after_d, "right_thumb_DP", thumb_pad_offset_dp)
    in_pad_d = kin.position(q_after_d, "right_index_DP", index_pad_offset_dp)
    print(f"After level descent -> th_pad={np.round(th_pad_d, 4)}, in_pad={np.round(in_pad_d, 4)}, mid={np.round(0.5*(th_pad_d+in_pad_d), 4)}, cube={np.round(obs['perceived_objects']['orange_cube']['position'], 4)}")

    # Step 3c: Close thumb and index symmetrically onto the cube (0.8 s)
    log("move_intent", intent="close thumb and index pads onto opposite sides of cube")
    obs = robot.move_joints(q_squeeze_level, duration=0.8, watch=False)
    q_after_c = dict(obs["joint_pos"])
    th_pad_c = kin.position(q_after_c, "right_thumb_DP", thumb_pad_offset_dp)
    in_pad_c = kin.position(q_after_c, "right_index_DP", index_pad_offset_dp)
    p_th_c = np.array(obs["bodies"]["right_thumb_DP"])
    p_in_c = np.array(obs["bodies"]["right_index_DP"])
    print(f"After level pinch closure -> pad_gap={np.linalg.norm(in_pad_c - th_pad_c):.4f} m, dp_gap={np.linalg.norm(p_in_c - p_th_c):.4f} m")
    print("  th_pad:", np.round(th_pad_c, 4), "in_pad:", np.round(in_pad_c, 4))
    print("  thumb_DP:", np.round(p_th_c, 4), "index_DP:", np.round(p_in_c, 4))
    print("  perceived cube:", obs["perceived_objects"]["orange_cube"]["position"])
```