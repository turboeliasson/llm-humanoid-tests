from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
ans = jev.ask(obs, {"caught": ("noul", "Is any part of the duvet cover or duvet hooked on, wrapped around, or resting on the robot's left hand or arm?"),
                    "caughtR": ("noul", "Is any cloth hooked on or resting on the robot's right hand or arm?")})
print("JEV", ans)
e = obs["perceived_objects"]["bedding_extent"]
print("cover", np.round(e["duvet_cover"]["bbox_min"],3), np.round(e["duvet_cover"]["bbox_max"],3), "duvet", np.round(e["duvet"]["bbox_min"],3), np.round(e["duvet"]["bbox_max"],3))
for s in ["left","right"]:
    print(s, {f: np.round(obs["bodies"][f"{s}_{f}_DP"],3).tolist() for f in ["thumb","index","middle"]})
if ans["caught"] < 0.35 and ans["caughtR"] < 0.35:
    L0 = obs["perceived_objects"]["bedding_landmarks"]
    o = robot.walk_to(1.08, 1.45, yaw=np.pi/2, duration=2.5)
    L1 = o["perceived_objects"]["bedding_landmarks"]
    mv = max(np.linalg.norm(np.array(L1[k])-np.array(L0[k])) for k in L0)
    print("walked", np.round(o["base_pose_xyzw"][:2],3), "max landmark move", round(mv,3))
    if mv < 0.05:
        o = robot.walk_to(1.08, -1.45, yaw=np.pi/2, duration=3.0)
        print("walked", np.round(o["base_pose_xyzw"][:2],3))
    e = o["perceived_objects"]["bedding_extent"]
    print("cover", np.round(e["duvet_cover"]["bbox_min"],3), np.round(e["duvet_cover"]["bbox_max"],3), "duvet", np.round(e["duvet"]["bbox_min"],3), np.round(e["duvet"]["bbox_max"],3))

