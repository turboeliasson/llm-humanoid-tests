from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
print("Cube xyz:", cube_xyz)

# Let's see what simple ik_position gives for hover, grasp, lift
for label, dz in [("hover (+0.08)", 0.08), ("grasp (+0.00)", 0.00), ("lift (+0.14)", 0.14)]:
    target = cube_xyz + np.array([0.0, 0.0, dz])
    q_sol, err = kin.ik_position(q0, "right_hand_C_MC", target, ARM_JOINTS["right"], PALM_POINT["right"])
    q_full = dict(q0)
    q_full.update(q_sol)
    T = kin.fk(q_full, "right_hand_C_MC")
    print(f"\n=== {label} target={np.round(target, 4)} err={err:.6f} ===")
    for j in ARM_JOINTS["right"]:
        lo, hi = kin.limits[j]
        margin = min(q_sol[j] - lo, hi - q_sol[j])
        print(f"  {j}: {q_sol[j]:.4f} (margin={margin:.4f} to [{lo:.2f}, {hi:.2f}])")
    print("  R_hand:\n", np.round(T[:3, :3], 4))
    for b in ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP", "right_elbow_link", "right_wrist_yaw_link"]:
        print(f"  {b}: {np.round(kin.position(q_full, b), 4)}")
    print(f"  hand_point: {np.round(kin.position(q_full, 'right_hand_C_MC', PALM_POINT['right']), 4)}")

