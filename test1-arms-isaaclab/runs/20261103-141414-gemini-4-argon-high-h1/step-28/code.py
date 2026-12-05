from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
cube_xyz = np.array(obs["perceived_objects"]["orange_cube"]["position"])
free_4 = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"]

# Let's check for wr in [-1.0, -0.8, -0.6, -0.4] how the whole trajectory (hover +8cm, grasp 0cm, lift +14cm) looks!
for wr in [-1.0, -0.8, -0.6, -0.4]:
    wp = 0.0 if wr <= -0.8 else 0.20
    wy = -0.10 if wr <= -0.8 else -0.35
    q_g = dict(q0)
    q_g["right_wrist_roll_joint"] = wr
    q_g["right_wrist_pitch_joint"] = wp
    q_g["right_wrist_yaw_joint"] = wy
    for _ in range(5):
        sol, err_g = kin.ik_position(q_g, "right_hand_C_MC", cube_xyz, free_4, PALM_POINT["right"])
        q_g.update(sol)
    # Now solve hover (+0.08) and lift (+0.14) keeping (wr, wp, wy) fixed or nearly fixed!
    q_h = dict(q_g)
    for _ in range(5):
        sol, err_h = kin.ik_position(q_h, "right_hand_C_MC", cube_xyz + np.array([0,0,0.08]), free_4, PALM_POINT["right"])
        q_h.update(sol)
    q_l = dict(q_g)
    for _ in range(5):
        sol, err_l = kin.ik_position(q_l, "right_hand_C_MC", cube_xyz + np.array([0,0,0.14]), free_4, PALM_POINT["right"])
        q_l.update(sol)
    print(f"\n=== wr={wr:+.2f}, wp={wp:+.2f}, wy={wy:+.2f} ===")
    for name, q_stage, err_s in [("hover(+8cm)", q_h, err_h), ("grasp(+0cm)", q_g, err_g), ("lift(+14cm)", q_l, err_l)]:
        p_th = kin.position(q_stage, "right_thumb_DP", (0.015, 0, 0))
        p_in = kin.position(q_stage, "right_index_DP", (0.015, 0, 0))
        hp = kin.position(q_stage, "right_hand_C_MC", PALM_POINT["right"])
        margins = [min(q_stage[j] - kin.limits[j][0], kin.limits[j][1] - q_stage[j]) for j in ARM_JOINTS["right"]]
        print(f"  {name:12s}: err={err_s*1000:.2f}mm, min_margin={min(margins):.3f} | sp={q_stage['right_shoulder_pitch_joint']:+.3f}, sr={q_stage['right_shoulder_roll_joint']:+.3f}, sy={q_stage['right_shoulder_yaw_joint']:+.3f}, elb={q_stage['right_elbow_joint']:+.3f} | th_z-hp_z={p_th[2]-hp[2]:+.4f}, in_z-hp_z={p_in[2]-hp[2]:+.4f}")

