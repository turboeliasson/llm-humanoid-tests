from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

for wy in np.linspace(-1.0, 0.8, 10):
    q_s = dict(q0)
    q_s["right_wrist_roll_joint"] = 1.56
    q_s["right_wrist_pitch_joint"] = 0.0
    q_s["right_wrist_yaw_joint"] = wy
    for _ in range(3):
        sol, err = kin.ik_position(q_s, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
        q_s.update(sol)
    T = kin.fk(q_s, "right_hand_C_MC")
    print(f"wy={wy:+.2f} (err={err*1000:.1f}mm): R[2,:]={np.round(T[2,:3], 3)} | sp={q_s['right_shoulder_pitch_joint']:+.2f}, elb={q_s['right_elbow_joint']:+.2f} | C_MC_z={T[2,3]:.4f}, th_DP_z={kin.position(q_s,'right_thumb_DP')[2]:.4f}, in_DP_z={kin.position(q_s,'right_index_DP')[2]:.4f}, ring_DP_z={kin.position(q_s,'right_ring_DP')[2]:.4f}")

