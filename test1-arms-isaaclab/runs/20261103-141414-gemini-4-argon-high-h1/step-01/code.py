from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
print("sim_time:", obs["sim_time"])
print("perceived_objects:", obs["perceived_objects"])
print("bodies:", {k: [round(x, 4) for x in v] for k, v in obs["bodies"].items()})
print("hand_quat_xyzw:", obs["hand_quat_xyzw"])
print("PALM_POINT:", PALM_POINT)
print("ARM_JOINTS right:", ARM_JOINTS["right"])
print("WAIST_JOINTS:", WAIST_JOINTS)
print("HAND_JOINTS right:", HAND_JOINTS["right"])

q0 = obs["joint_pos"]
print("\nCurrent right arm joints & limits:")
for j in ARM_JOINTS["right"]:
    lo, hi = kin.limits[j]
    print(f"  {j}: {q0[j]:.4f}  (limits: [{lo:.4f}, {hi:.4f}])")

print("\nCurrent waist joints & limits:")
for j in WAIST_JOINTS:
    lo, hi = kin.limits[j]
    print(f"  {j}: {q0[j]:.4f}  (limits: [{lo:.4f}, {hi:.4f}])")

print("\nCurrent right hand joints:")
for finger, jlist in HAND_JOINTS["right"].items():
    print(f"  {finger}:", {j: round(q0[j], 4) for j in jlist})

hp = hand_point(obs, "right")
print("\nCurrent right hand_point:", hp)
fk_hand = kin.fk(q0, "right_hand_C_MC")
print("Current right_hand_C_MC fk:\n", np.round(fk_hand, 4))

