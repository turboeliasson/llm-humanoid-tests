from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = obs["joint_pos"]
names = list(q.keys()) if isinstance(q, dict) else None
print(type(q), len(q))
for side in ["left","right"]:
    for j in ARM_JOINTS[side]:
        print(j, round(q[j],3), kin.limits[j])
for j in WAIST_JOINTS:
    print(j, round(q[j],3), kin.limits[j])
for f,js in HAND_JOINTS["right"].items():
    for j in js:
        print(j, round(q[j],3), kin.limits[j])
others = [n for n in q if n not in sum(ARM_JOINTS.values(),[]) and n not in WAIST_JOINTS and 'thumb' not in n and 'index' not in n and 'middle' not in n and 'ring' not in n and 'pinky' not in n]
for j in others:
    print("other", j, round(q[j],3), kin.limits.get(j))
pf = palm_frame(obs)
print("palm_frame", {k: np.round(v,3) for k,v in pf.items()})
print("pads", {k: np.round(v,3) for k,v in finger_pads(obs).items()})
for f in ["thumb","index","middle"]:
    print("pad_normal", f, np.round(pad_normal(obs,f),3))
print("PAD_POINT", PAD_POINT, "PALM_CENTER", PALM_CENTER, "PALM_POINT", PALM_POINT)
import inspect
try:
    print(inspect.signature(kin.ik_position))
    print(inspect.signature(robot.move_joints))
    print(inspect.signature(robot.walk_to))
    print(inspect.signature(hand_point))
    print(inspect.getdoc(hand_point))
    print(inspect.getdoc(kin.ik_position))
except Exception as e:
    print("insp err", e)

