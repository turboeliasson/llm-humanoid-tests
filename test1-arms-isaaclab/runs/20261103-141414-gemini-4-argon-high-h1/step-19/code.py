from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

# Let's check the 3D positions of thumb_DP (base & tip) and index_DP (base & tip) and all DP links (which obs["bodies"] reports!)
# for wr from -0.5 to +1.56 at wy = -0.75, wp = 0.1
for wr in [-0.5, 0.0, 0.5, 1.0, 1.3, 1.56]:
    q_s = dict(q0)
    q_s["right_wrist_roll_joint"] = wr
    q_s["right_wrist_pitch_joint"] = 0.1 if wr < 1.2 else 0.0
    q_s["right_wrist_yaw_joint"] = -0.6 if wr < 0.5 else -0.8
    for _ in range(3):
        sol, err = kin.ik_position(q_s, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
        q_s.update(sol)
    th_base = kin.position(q_s, "right_thumb_DP")
    th_tip  = kin.position(q_s, "right_thumb_DP", (0.025, 0, 0))
    in_base = kin.position(q_s, "right_index_DP")
    in_tip  = kin.position(q_s, "right_index_DP", (0.025, 0, 0))
    mid_dp  = kin.position(q_s, "right_middle_DP")
    ring_dp = kin.position(q_s, "right_ring_DP")
    pink_dp = kin.position(q_s, "right_pinky_DP")
    print(f"\n=== wr={wr:+.2f} (err={err*1000:.1f}mm) sp={q_s['right_shoulder_pitch_joint']:+.2f} sr={q_s['right_shoulder_roll_joint']:+.2f} sy={q_s['right_shoulder_yaw_joint']:+.2f} elb={q_s['right_elbow_joint']:+.2f} wp={q_s['right_wrist_pitch_joint']:+.2f} wy={q_s['right_wrist_yaw_joint']:+.2f} ===")
    print(f"  cube_xyz : {np.round(cube_xyz, 4)}")
    print(f"  thumb_DP : base={np.round(th_base, 4)} (rel={np.round(th_base-cube_xyz, 4)}), tip={np.round(th_tip, 4)} (rel={np.round(th_tip-cube_xyz, 4)})")
    print(f"  index_DP : base={np.round(in_base, 4)} (rel={np.round(in_base-cube_xyz, 4)}), tip={np.round(in_tip, 4)} (rel={np.round(in_tip-cube_xyz, 4)})")
    print(f"  other DPs: mid_z={mid_dp[2]:.4f}, ring_z={ring_dp[2]:.4f}, pinky_z={pink_dp[2]:.4f}")

