from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import time
obs = robot.observe()
q0 = dict(obs["joint_pos"])
np.set_printoptions(precision=3, suppress=True)
AJ = ARM_JOINTS["right"]
mid_h = np.array([0.081,0.009,0.122])
cube = np.array(obs["perceived_objects"]["orange_cube"]["position"])
target = np.array([cube[0], cube[1], 1.06])
# position-only reach
qr, err = kin.ik_position(q0, "right_hand_C_MC", target, AJ, offset=tuple(mid_h))
print("pos-only arm err", err, np.round([qr[j] for j in AJ],2))
T = kin.fk(qr,"right_hand_C_MC"); print("R cols x,y,z\n", T[:3,:3])
# how far can pinch point reach along +x at this y,z
for x in [-0.25,-0.20,-0.15,-0.10]:
    qq, e = kin.ik_position(q0, "right_hand_C_MC", np.array([x,cube[1],1.06]), AJ, offset=tuple(mid_h))
    print("x",x,"err %.4f"%e)
# with waist
qw, errw = kin.ik_position(q0, "right_hand_C_MC", target, AJ+WAIST_JOINTS, offset=tuple(mid_h))
print("with waist err", errw, {j: round(qw[j],3) for j in WAIST_JOINTS})
# distances
sh = kin.position(q0,"right_shoulder_pitch_link",(0,0,0))
print("shoulder", sh, "dist shoulder->target", np.linalg.norm(target-sh))
# straight arm: wrist yaw link dist from shoulder at various elbow
for el in [-0.9,-0.5,0.0,0.5]:
    qq = dict(q0); qq["right_elbow_joint"]=el
    print("elbow",el,"sh->wristyaw", np.linalg.norm(kin.position(qq,"right_wrist_yaw_link",(0,0,0))-sh), "sh->elbow", np.linalg.norm(kin.position(qq,"right_elbow_link",(0,0,0))-sh))

