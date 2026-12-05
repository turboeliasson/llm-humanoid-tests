from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = obs["joint_pos"]
print("waist", [round(q[j],3) for j in WAIST_JOINTS])
print("left arm", [round(q[j],3) for j in ARM_JOINTS["left"]])
print("right arm", [round(q[j],3) for j in ARM_JOINTS["right"]])
for k,v in obs["bodies"].items():
    try:
        p = kin.fk(q,k)[:3,3]
        print(k, "body",np.round(v,3),"kin",np.round(p,3),"diff",np.round(np.array(v)-p,3))
    except Exception as e:
        print(k, "no kin", e)
print("base", obs["base_pose_xyzw"])
print("hand_quat", obs["hand_quat_xyzw"])
import inspect
for name in ["position","fk"]:
    try: print(inspect.getsource(getattr(kin,name))[:1500])
    except Exception as e: print(name, e)

