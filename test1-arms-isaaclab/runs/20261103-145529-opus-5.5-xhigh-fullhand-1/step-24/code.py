from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

def cube_avg(n=4): return np.mean([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(n)],axis=0)
o=robot.observe(); t0=o["sim_time"]; c0=cube_avg(4)
print("t", t0, "cube", np.round(c0,4), "touch", {k:round(v,2) for k,v in o["right_hand_touch_N"].items()})
pinky={"right_pinky_CMC":0.15,"right_pinky_MCP_FE":0.62,"right_pinky_PIP":1.0,"right_pinky_DIP":0.25}
r=robot.move_joints(pinky, 2.5, intent="hold the lifted cube still for over 2 seconds while curling the pinky gently back onto the cube",
                    expect="arm stays still with the cube held about 14 cm above the table; pinky pad regains light contact; cube does not slip or drop")
print("wd", r.get("watchdog",{}).get("stopped"), r.get("watchdog",{}).get("reason_state"))
o=robot.observe(); c1=cube_avg(4)
print("t", o["sim_time"], "cube", np.round(c1,4), "touch", {k:round(v,2) for k,v in o["right_hand_touch_N"].items()})
held = (c0[2]-0.025-1.035)>0.10 and (c1[2]-0.025-1.035)>0.10 and (o["sim_time"]-t0)>=2.0
print("cube bottom above table: start %.1f mm, end %.1f mm, held %.2f s"%((c0[2]-0.025-1.035)*1000,(c1[2]-0.025-1.035)*1000,o["sim_time"]-t0))
if held:
    print("TASK_COMPLETE")

