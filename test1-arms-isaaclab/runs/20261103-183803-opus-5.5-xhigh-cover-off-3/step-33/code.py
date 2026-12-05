from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
MARG=0.15
def clipq(name, v):
    lo,hi = kin.limits[name]; return float(np.clip(v, lo+MARG, hi-MARG))
op = {}
for s in ["left","right"]:
    op[f"{s}_thumb_CMC_AA"] = clipq(f"{s}_thumb_CMC_AA", -0.15); op[f"{s}_index_MCP_FE"] = 0.6; op[f"{s}_index_PIP"] = 0.4
o = robot.move_joints(op, 0.8, intent="open both hands to release any cloth", expect="nothing held; cloth unchanged")
init = {"left": [0.033,-0.129,0.33,-0.497,-1.387,0.33,0.842], "right": [0.091,-0.222,-0.04,-0.473,1.557,-0.018,-0.858]}
t = {}
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], init[s]): t[j] = clipq(j, v)
o = robot.move_joints(t, 1.5, intent="retract both arms to the carry pose away from the bedding", expect="hands clear the cloth; bedding stays on the bed")
e = o["perceived_objects"]["bedding_extent"]
print("final cover", e["duvet_cover"]); print("final duvet", e["duvet"])
print("TASK_FAILED: could not get a duvet-only grip. Pinching the duvet's thick, rounded foot edge where it hangs out of the opening held only once (7 cm) and slipped on every other try; at the head end the duvet's edge always got clamped together with the cover's seam, so both moved together. Neither the cover nor the duvet could be held still while the other was moved. The duvet is still inside the cover, lying on the bed.")

