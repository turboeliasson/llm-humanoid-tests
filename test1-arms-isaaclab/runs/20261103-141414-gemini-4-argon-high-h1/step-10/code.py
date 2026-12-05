from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

for link in ["torso_link", "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link", "right_hand_C_MC"]:
    print(f"{link:28s}: {np.round(kin.position(q0, link), 4)}")

# Let's check why kin.ik_position had err=2.8mm: is it iteration limit or reachability?
q_cur = dict(q0)
for i in range(5):
    q_sol, err = kin.ik_position(q_cur, "right_hand_C_MC", cube_xyz, ARM_JOINTS["right"], PALM_POINT["right"])
    q_cur.update(q_sol)
    print(f"iter {i}: err={err:.6f}")

