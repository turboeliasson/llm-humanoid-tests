from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

knuckles = ["right_index_PP", "right_middle_PP", "right_ring_PP", "right_pinky_PP"]
for wr in [-0.75, -0.50, -0.25, 0.0, 0.50, 1.00, 1.30, 1.56]:
    for wy in [-1.05, -0.90, -0.75, -0.50, -0.25]:
        q_s = dict(q0)
        q_s["right_wrist_roll_joint"] = wr
        q_s["right_wrist_pitch_joint"] = 0.2 if wr < 0.5 else 0.0
        q_s["right_wrist_yaw_joint"] = wy
        for _ in range(3):
            sol, err = kin.ik_position(q_s, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
            q_s.update(sol)
        if err < 0.002:
            kz = [kin.position(q_s, k)[2] for k in knuckles]
            if min(kz) > 1.035 or wr >= 1.0:
                print(f"wr={wr:+.2f}, wy={wy:+.2f}: min_knuckle_z={min(kz):.4f} ({knuckles[np.argmin(kz)]}), all={np.round(kz, 4)}")

