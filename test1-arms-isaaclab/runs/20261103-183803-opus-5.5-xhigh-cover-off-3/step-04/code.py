from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
ans = jev.ask(obs, {
 "duvet_exposed": ("noul", "At the foot end of the bed, is part of the white duvet itself visible hanging down below the edge of the duvet cover's top layer (i.e., the duvet sticks out of the cover's opening)?"),
 "head_wall": ("noul", "Is there a wall, headboard or furniture directly at the head end (+y end) of the bed that would stop someone standing there?"),
 "side_space": ("noul", "Is there free floor space on both long sides of the bed where a person could stand and walk the full length?"),
})
print("JEV", ans)

# thumb geometry sensitivity
def tp(qq):
    return kin.position(qq, "right_thumb_DP", PAD_POINT["thumb"])
def ip(qq):
    return kin.position(qq, "right_index_DP", PAD_POINT["index"])
print("thumb pad", np.round(tp(q),3), "index pad", np.round(ip(q),3), "gap", np.round(np.linalg.norm(tp(q)-ip(q)),3))
for j in HAND_JOINTS["right"]["thumb"]:
    for d in (-0.3, 0.3):
        qq = dict(q); qq[j] = q[j]+d
        lo,hi = kin.limits[j]
        if not (lo <= qq[j] <= hi): 
            print(j, d, "out of limits"); continue
        print(j, d, "dthumb", np.round(tp(qq)-tp(q),3), "gap", np.round(np.linalg.norm(tp(qq)-ip(q)),3))
for j in HAND_JOINTS["right"]["index"]:
    for d in (-0.3, 0.3):
        qq = dict(q); qq[j] = q[j]+d
        lo,hi = kin.limits[j]
        if not (lo <= qq[j] <= hi):
            print(j, d, "out of limits"); continue
        print(j, d, "dindex", np.round(ip(qq)-ip(q),3), "gap", np.round(np.linalg.norm(tp(q)-ip(qq)),3))
# left hand
lq = {f: kin.position(q, f"left_{f}_DP", PAD_POINT[f]) for f in ["thumb","index"]}
print("left pads (offset as right)", {k: np.round(v,3) for k,v in lq.items()})
T = kin.fk(q, "left_index_DP"); print("left index DP R\n", np.round(T[:3,:3],3))
T = kin.fk(q, "right_index_DP"); print("right index DP R\n", np.round(T[:3,:3],3))
T = kin.fk(q, "right_thumb_DP"); print("right thumb DP R\n", np.round(T[:3,:3],3))
T = kin.fk(q, "left_thumb_DP"); print("left thumb DP R\n", np.round(T[:3,:3],3))
print("hand_point R", np.round(hand_point(obs,"right"),3), "L", np.round(hand_point(obs,"left"),3))
for f in HAND_JOINTS["left"]:
    print("left", f, [round(q[j],3) for j in HAND_JOINTS["left"][f]])

