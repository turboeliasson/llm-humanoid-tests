from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
T_hand = kin.fk(q0, "right_hand_C_MC")
T_hand_inv = np.linalg.inv(T_hand)

for link in ["right_thumb_DP", "right_index_DP", "right_middle_DP", "right_ring_DP", "right_pinky_DP"]:
    T_link = T_hand_inv @ kin.fk(q0, link)
    print(f"{link} in hand frame (q0):\n", np.round(T_link, 4))
    # Where is a point 2.5cm along the phalanx? Let's check the child joint offsets in kin.by_child
    info = kin.by_child.get(link)
    print("  by_child info:", info)

print("\nAll right hand links in kin.by_child:")
for k, v in kin.by_child.items():
    if "right_" in k and ("hand" in k or "thumb" in k or "index" in k or "middle" in k or "ring" in k or "pinky" in k):
        print(f"  {k}: {v}")

