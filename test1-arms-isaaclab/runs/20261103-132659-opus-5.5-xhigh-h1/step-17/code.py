from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import time
t0=time.time()
AJ = ARM_JOINTS["right"]
MID_H = np.array([0.08095,0.00941,0.12233]); D_H = np.array([0.4944,0.0898,-0.8646])
def pinch_q(q):
    T = kin.fk(q,"right_hand_C_MC"); return T[:3,3]+T[:3,:3]@MID_H, T[:3,:3]@D_H
def cube_avg(n=5):
    c=[np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(n)]; return np.mean(c,axis=0), np.std(c,axis=0)
def stopped(o, tag):
    if o.get("watchdog",{}).get("stopped"):
        print("STOPPED at", tag, o["watchdog"]["reason_state"]); return True
    return False
cube,_ = cube_avg(7); print("cube", np.round(cube,4))
o = robot.observe(); pm,_ = pinch_q(o["joint_pos"]); print("pinch", np.round(pm,4), "pinch-cube mm", np.round((pm-cube)*1000,1))
NOTE = " The hand blocks part of the camera view, so cube readings can jump by up to 10 mm (including apparently below the table); averaged cube position before this move is (%.3f, %.3f, %.3f)."%tuple(cube)
o = robot.move_joints({"right_index_MCP_FE":0.80, "right_index_PIP":0.58}, 1.0, intent="close the index finger toward the thumb to pinch the cube between the index pad (on the cube's far +x face) and the thumb pad (on its near -x face)", expect="index pad touches the cube's far face and pushes it ~5 mm back against the thumb pad, then stops, blocked by the cube; the cube must not tip, roll, rise or move sideways."+NOTE)
ok = not stopped(o,"close")
if not ok:
    o = robot.move_joints({"right_index_MCP_FE":0.80, "right_index_PIP":0.58}, 0.8, intent="continue closing the index finger to pinch the cube against the thumb", expect="index finishes closing and is blocked by the cube; cube slides at most ~5 mm toward the thumb, no tipping."+NOTE)
    ok = not stopped(o,"close2")
time.sleep(0.4); o = robot.observe(); jp = o["joint_pos"]
c2,s2 = cube_avg(5); pm,_ = pinch_q(jp)
print("after close: index MCP %.3f PIP %.3f thumb CMC_FE %.3f AA %.3f MCP_FE %.3f"%(jp["right_index_MCP_FE"],jp["right_index_PIP"],jp["right_thumb_CMC_FE"],jp["right_thumb_CMC_AA"],jp["right_thumb_MCP_FE"]))
print("cube", np.round(c2,4), "std", np.round(s2,4), "moved mm", np.round((c2-cube)*1000,1), "pinch-cube mm", np.round((pm-c2)*1000,1))
blocked = jp["right_index_MCP_FE"] < 0.74
if blocked and np.linalg.norm((c2-cube)[:2]) < 0.012 and abs(c2[2]-cube[2])<0.006:
    o = robot.move_joints({"right_index_MCP_FE":0.92, "right_index_PIP":0.62, "right_thumb_CMC_FE":1.86}, 0.8, intent="add a little extra squeeze on the pinched cube before lifting", expect="fingers press harder but barely move; the cube stays where it is, gripped between thumb and index, not rotating."+NOTE)
    if stopped(o,"squeeze"):
        o = robot.move_joints({"right_index_MCP_FE":0.92, "right_index_PIP":0.62, "right_thumb_CMC_FE":1.86}, 0.6, intent="finish the extra squeeze", expect="fingers barely move; cube stays gripped and still."+NOTE)
    time.sleep(0.4); o = robot.observe(); jp = o["joint_pos"]
    c3,s3 = cube_avg(5); pm,_ = pinch_q(jp)
    print("after squeeze: index MCP %.3f PIP %.3f thumb CMC_FE %.3f"%(jp["right_index_MCP_FE"],jp["right_index_PIP"],jp["right_thumb_CMC_FE"]), "cube", np.round(c3,4), "moved mm", np.round((c3-cube)*1000,1), "pinch-cube mm", np.round((pm-c3)*1000,1))
else:
    print("NOT squeezing: blocked", blocked)
for k in ["right_thumb_DP","right_index_DP"]: print(k, np.round(o["bodies"][k],4))
print("arm joints", [round(o["joint_pos"][j],4) for j in AJ], "time", round(time.time()-t0,1))

