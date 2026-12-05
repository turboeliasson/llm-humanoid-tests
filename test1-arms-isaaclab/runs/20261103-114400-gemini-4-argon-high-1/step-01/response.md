I will compute an inverse-kinematics pre-grasp configuration that positions the open thumb-index pinch 8 cm above the orange cube with the pinch axis horizontal and the rest of the hand angled safely above it. Then I will move the waist, right arm, and right hand into this pre-grasp pose and print the resulting fingertip and object positions.

```python
obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_pos = np.array(obs["perceived_objects"]["orange_cube"]["position"], dtype=float)
print("Initial cube_pos:", np.round(cube_pos, 4))
print("PALM_POINT right:", np.round(PALM_POINT["right"], 4))

# Define finger configurations: curl middle/ring/pinky out of the way, and set open vs closed thumb-index pinch
q_test = dict(q0)
for finger in ["middle", "ring", "pinky"]:
    for j in HAND_JOINTS["right"][finger]:
        lo, hi = kin.limits[j]
        if "MCP_FE" in j:
            q_test[j] = min(hi, 1.35)
        elif "PIP" in j:
            q_test[j] = min(hi, 1.55)
        elif "DIP" in j:
            q_test[j] = min(hi, 1.25)

# Closed reference pinch (near NVIDIA demo pinch)
pinch_closed = {
    "right_thumb_CMC_FE": 1.87,
    "right_thumb_CMC_AA": 0.27,
    "right_thumb_MCP_FE": -0.49,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.03,
    "right_index_MCP_FE": 0.95,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.55,
    "right_index_DIP": 0.03,
}

# Open pinch for pre-grasp and descent around the 5 cm cube
pinch_open = {
    "right_thumb_CMC_FE": 1.35,
    "right_thumb_CMC_AA": 0.20,
    "right_thumb_MCP_FE": -0.65,
    "right_thumb_MCP_AA": 0.0,
    "right_thumb_IP": 0.0,
    "right_index_MCP_FE": 0.35,
    "right_index_MCP_AA": 0.29,
    "right_index_PIP": 0.25,
    "right_index_DIP": 0.03,
}

for k, v in pinch_closed.items():
    lo, hi = kin.limits[k]
    pinch_closed[k] = float(np.clip(v, lo, hi))
for k, v in pinch_open.items():
    lo, hi = kin.limits[k]
    pinch_open[k] = float(np.clip(v, lo, hi))

q_closed_ref = dict(q_test)
q_closed_ref.update(pinch_closed)
q_open_ref = dict(q_test)
q_open_ref.update(pinch_open)

T_mc = kin.fk(q_closed_ref, "right_hand_C_MC")
R_mc = T_mc[:3, :3]
p_mc = T_mc[:3, 3]

def local_pt(q, link):
    return R_mc.T @ (kin.position(q, link) - p_mc)

thumb_c_loc = local_pt(q_closed_ref, "right_thumb_DP")
index_c_loc = local_pt(q_closed_ref, "right_index_DP")
mid_c_loc = 0.5 * (thumb_c_loc + index_c_loc)

thumb_o_loc = local_pt(q_open_ref, "right_thumb_DP")
index_o_loc = local_pt(q_open_ref, "right_index_DP")
mid_o_loc = 0.5 * (thumb_o_loc + index_o_loc)

ring_loc = local_pt(q_open_ref, "right_ring_DP")
pinky_loc = local_pt(q_open_ref, "right_pinky_DP")
middle_loc = local_pt(q_open_ref, "right_middle_DP")

print("Closed gap (m):", round(float(np.linalg.norm(thumb_c_loc - index_c_loc)), 4))
print("Open gap (m):", round(float(np.linalg.norm(thumb_o_loc - index_o_loc)), 4))
print("Midpoint shift open vs closed (m):", np.round(mid_o_loc - mid_c_loc, 4))

# Construct local 'up' unit vector orthogonal to thumb-index axis so thumb and index are at equal world Z
# and C_MC + curled fingers stay above the pinch midpoint
v_ti = thumb_o_loc - index_o_loc
v_up_pref = (-mid_o_loc) + 1.5 * (ring_loc - mid_o_loc)
u_z_loc = v_up_pref - (np.dot(v_up_pref, v_ti) / np.dot(v_ti, v_ti)) * v_ti
u_z_loc = u_z_loc / np.linalg.norm(u_z_loc)

print("When u_z_loc points +Z, relative heights above open pinch mid (m):")
for name, pt in [("C_MC", np.zeros(3)), ("middle_DP", middle_loc), ("ring_DP", ring_loc), ("pinky_DP", pinky_loc), ("thumb_DP", thumb_o_loc), ("index_DP", index_o_loc)]:
    print(f"  {name}: {float(np.dot(u_z_loc, pt - mid_o_loc)):+.4f}")

# Damped least-squares solver over waist + right arm for position + horizontal pinch orientation
ik_joints = ["waist_yaw_joint", "waist_pitch_joint"] + list(ARM_JOINTS["right"])
for j in ik_joints:
    print(f"Limit {j}: {np.round(kin.limits[j], 3)}, cur={round(q0[j], 3)}")

def solve_pose(q_seed, target_xyz, pinch_loc):
    q = dict(q_seed)
    # Initial position IK step
    q_ik, _ = kin.ik_position(q, "right_hand_C_MC", target_xyz, ik_joints, offset=tuple(pinch_loc))
    q.update(q_ik)
    eps = 1e-4
    for _ in range(60):
        T = kin.fk(q, "right_hand_C_MC")
        R = T[:3, :3]
        p_pinch = T[:3, 3] + R @ pinch_loc
        u_z_world = R @ u_z_loc
        err_pos = target_xyz - p_pinch
        err_ori = np.array([0.0, 0.0, 1.0]) - u_z_world
        # Soft regularization to keep waist reasonable
        err_reg = np.array([0.0 - q["waist_yaw_joint"], 0.45 - q["waist_pitch_joint"]])
        res = np.concatenate([10.0 * err_pos, 3.0 * err_ori, 0.2 * err_reg])
        if np.linalg.norm(err_pos) < 5e-4 and np.linalg.norm(err_ori) < 5e-2:
            break
        J = np.zeros((len(res), len(ik_joints)))
        for idx, jn in enumerate(ik_joints):
            qp = dict(q)
            qp[jn] += eps
            Tp = kin.fk(qp, "right_hand_C_MC")
            Rp = Tp[:3, :3]
            pp = Tp[:3, 3] + Rp @ pinch_loc
            uzp = Rp @ u_z_loc
            ep_pos = target_xyz - pp
            ep_ori = np.array([0.0, 0.0, 1.0]) - uzp
            ep_reg = np.array([0.0 - qp["waist_yaw_joint"], 0.45 - qp["waist_pitch_joint"]])
            resp = np.concatenate([10.0 * ep_pos, 3.0 * ep_ori, 0.2 * ep_reg])
            J[:, idx] = (resp - res) / eps
        dq = np.linalg.solve(J.T @ J + 0.15 * np.eye(len(ik_joints)), -J.T @ res)
        dq = np.clip(dq, -0.15, 0.15)
        for idx, jn in enumerate(ik_joints):
            lo, hi = kin.limits[jn]
            q[jn] = float(np.clip(q[jn] + dq[idx], lo, hi))
    return q

pregrasp_xyz = cube_pos + np.array([0.0, 0.0, 0.08])
q_pregrasp = solve_pose(q_open_ref, pregrasp_xyz, mid_o_loc)

# Verify predicted positions at pregrasp and check interpolation clearance
p_th_pre = kin.position(q_pregrasp, "right_thumb_DP")
p_in_pre = kin.position(q_pregrasp, "right_index_DP")
p_mid_pre = 0.5 * (p_th_pre + p_in_pre)
min_z_pre = min(kin.position(q_pregrasp, lnk)[2] for lnk in ["right_hand_C_MC", "right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"])
print("Predicted pregrasp mid:", np.round(p_mid_pre, 4), "min hand z:", round(float(min_z_pre), 4))

# Check if linear joint interpolation dips near the table (x > -0.25 and z < 1.08)
needs_lift = False
for alpha in np.linspace(0.1, 0.9, 9):
    qa = {k: (1 - alpha) * q0[k] + alpha * q_pregrasp[k] for k in q0}
    for lnk in ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]:
        pt = kin.position(qa, lnk)
        if pt[0] > -0.25 and pt[2] < 1.08:
            needs_lift = True

if needs_lift:
    print("Executing intermediate lift for table edge clearance...")
    q_lift = dict(q_open_ref)
    q_lift["right_shoulder_pitch_joint"] = -0.35
    q_lift["right_elbow_joint"] = -0.85
    robot.move_joints({k: q_lift[k] for k in q_lift if k != "sim_time"}, duration=1.0)

targets = {k: q_pregrasp[k] for k in ik_joints}
for finger in HAND_JOINTS["right"]:
    for j in HAND_JOINTS["right"][finger]:
        targets[j] = q_pregrasp[j]

obs_after = robot.move_joints(targets, duration=2.0)
th_now = np.array(obs_after["bodies"]["right_thumb_DP"])
in_now = np.array(obs_after["bodies"]["right_index_DP"])
mid_now = 0.5 * (th_now + in_now)
cube_now = np.array(obs_after["perceived_objects"]["orange_cube"]["position"])
print("After pregrasp move:")
print("  sim_time:", obs_after["sim_time"])
print("  cube_now:", np.round(cube_now, 4))
print("  mid_now:", np.round(mid_now, 4), "err:", np.round(mid_now - (cube_now + np.array([0, 0, 0.08])), 4))
print("  thumb_now:", np.round(th_now, 4), "index_now:", np.round(in_now, 4))
for lnk in ["right_hand_C_MC", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]:
    print(f"  {lnk}: {np.round(obs_after['bodies'][lnk], 4)}")
```
