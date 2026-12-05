from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])

for k, v in kin.by_child.items():
    if v["name"] in ARM_JOINTS["right"]:
        p_world = kin.position(q0, k)
        print(f"Joint {v['name']:28s}: parent={v['parent']:22s} -> child={k:22s} | X_p={np.round(v['X_p'], 4)} | axis={v['axis']}")
for k, v in kin.by_child.items():
    if "right_hand" in k or "right_wrist" in k:
        print(f"Link {k:24s}: joint={v['name']:24s} parent={v['parent']:22s} X_p={np.round(v['X_p'], 4)}")

