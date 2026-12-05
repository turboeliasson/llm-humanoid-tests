from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])

# Check arm reach as function of elbow_joint
for elb in np.linspace(-0.98, 2.0, 7):
    q_t = dict(q0)
    q_t["right_elbow_joint"] = elb
    p_sh = kin.position(q_t, "right_shoulder_roll_link")
    p_el = kin.position(q_t, "right_elbow_link")
    p_wr = kin.position(q_t, "right_wrist_yaw_link")
    p_hp = kin.position(q_t, "right_hand_C_MC", PALM_POINT["right"])
    print(f"elb={elb:+.2f}: |sh-el|={np.linalg.norm(p_el-p_sh):.4f}, |el-wr|={np.linalg.norm(p_wr-p_el):.4f}, |sh-wr|={np.linalg.norm(p_wr-p_sh):.4f}, |sh-hp|={np.linalg.norm(p_hp-p_sh):.4f}")

