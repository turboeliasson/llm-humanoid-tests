from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
def reach(side, target, base):
    kin.set_base(base)
    q, err = kin.ik_position(q0, f"{side}_hand_C_MC", target, ARM_JOINTS[side], offset=PALM_POINT[side], margin=0.15)
    T = kin.fk(q, f"{side}_hand_C_MC")
    return err, T[:3,:3], q
for by in [-1.42, -1.32]:
    base = [0.23, by, 0.66, 0, 0, 0.70711, 0.70711]
    for side, px in [("right", 0.58), ("left", -0.13), ("right", 0.69), ("left",-0.24)]:
        for pz in [0.42, 0.47, 0.52, 0.57]:
            err, R, q = reach(side, (px, -1.10, pz), base)
            print(f"by {by} {side} x{px} z{pz}: err {err:.3f} fingers {np.round(R[:,2],2)} palm {np.round(R[:,0],2)}")
kin.set_base(obs["base_pose_xyzw"])

