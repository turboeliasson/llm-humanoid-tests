from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
T_hand = kin.fk(q0, "right_hand_C_MC")
T_hand_inv = np.linalg.inv(T_hand)

def get_local(q, link):
    p = kin.position(q, link)
    return (T_hand_inv @ np.append(p, 1.0))[:3]

# Let's see how each thumb and index joint moves thumb_DP and index_DP in local hand frame!
print("PALM_POINT['right']:", np.round(PALM_POINT["right"], 4))
print("Base q0 thumb_DP:", np.round(get_local(q0, "right_thumb_DP"), 4))
print("Base q0 index_DP:", np.round(get_local(q0, "right_index_DP"), 4))

for j in HAND_JOINTS["right"]["thumb"]:
    lo, hi = kin.limits[j]
    q_lo = dict(q0); q_lo[j] = lo
    q_hi = dict(q0); q_hi[j] = hi
    print(f"Thumb {j} [{lo:.2f}, {hi:.2f}]:")
    print(f"  at lo: {np.round(get_local(q_lo, 'right_thumb_DP'), 4)}")
    print(f"  at hi: {np.round(get_local(q_hi, 'right_thumb_DP'), 4)}")

for j in HAND_JOINTS["right"]["index"]:
    lo, hi = kin.limits[j]
    q_lo = dict(q0); q_lo[j] = lo
    q_hi = dict(q0); q_hi[j] = hi
    print(f"Index {j} [{lo:.2f}, {hi:.2f}]:")
    print(f"  at lo: {np.round(get_local(q_lo, 'right_index_DP'), 4)}")
    print(f"  at hi: {np.round(get_local(q_hi, 'right_index_DP'), 4)}")

# Also check all links in kin! What link names exist in kin?
print("\nChecking attributes of kin:")
print([a for a in dir(kin) if not a.startswith("_")])

