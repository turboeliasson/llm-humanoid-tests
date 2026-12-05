from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

import time
t0=time.time()
AJ = ARM_JOINTS["right"]
MID_H = np.array([0.08095,0.00941,0.12233]); D_H = np.array([0.4944,0.0898,-0.8646])
o = robot.observe(); q0 = dict(o["joint_pos"])
def qof(x):
    qq=dict(q0)
    for k,j in enumerate(AJ): qq[j]=x[k]
    return qq
def pinch_q(q):
    T = kin.fk(q,"right_hand_C_MC"); return T[:3,3]+T[:3,:3]@MID_H, T[:3,:3]@D_H
def cube_avg(n=5):
    c=[np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(n)]; return np.mean(c,axis=0), np.std(c,axis=0)
def stopped(o, tag):
    if o.get("watchdog",{}).get("stopped"):
        print("STOPPED at", tag, o["watchdog"]["reason_state"]); return True
    return False
# small pose-IK step (position + keep orientation) from the commanded grasp solution
XG = np.array([-1.5473,-0.2335,-0.2266,1.4527,-1.6191,-0.0333,0.2304])
def pose_err(x, pt, Rt):
    T = kin.fk(qof(x),"right_hand_C_MC"); pm = T[:3,3]+T[:3,:3]@MID_H
    Rm = Rt@T[:3,:3].T; v = np.array([Rm[2,1]-Rm[1,2], Rm[0,2]-Rm[2,0], Rm[1,0]-Rm[0,1]])*0.5
    return np.concatenate([pt-pm, 0.1*v])
Rt = kin.fk(qof(XG),"right_hand_C_MC")[:3,:3]
cube,_ = cube_avg(7); print("cube", np.round(cube,4))
off = np.array([0.0029,0.0010,0.0060])
target_cmd = np.array([cube[0]-0.005, cube[1], 1.06]) + off
x = XG.copy()
for it in range(30):
    e = pose_err(x, target_cmd, Rt)
    J = np.zeros((6,7))
    for k in range(7):
        xx=x.copy(); xx[k]+=1e-4; J[:,k]=-(pose_err(xx,target_cmd,Rt)-e)/1e-4
    x = x + np.linalg.solve(J.T@J+1e-4*np.eye(7), J.T@e)
    if np.linalg.norm(e)<1e-5: break
print("cmd solve err mm", np.round(pose_err(x,target_cmd,Rt)[:3]*1000,2), "x", [round(v,4) for v in x], "delta from XG", np.round(x-XG,3))
NOTE = " The hand partly blocks the camera so cube readings can jump by up to 10 mm; the averaged cube position before this move is (%.3f, %.3f, %.3f)."%tuple(cube)
o = robot.move_joints({j:v for j,v in zip(AJ,x)}, 1.2, intent="finish lowering the open hand the last 8 mm so the pinch point is at the cube's centre height, shifting 3 mm toward the cube so the thumb pad is ~5 mm behind its near face", expect="small straight-down motion; fingers stay beside the cube without touching it; the cube stays still; fingertips stay >1 cm above the table."+NOTE)
ok = not stopped(o,"final descent")
time.sleep(0.3); o = robot.observe()
pm,dm = pinch_q(o["joint_pos"]); c1,_ = cube_avg(5)
print("after descent: pinch", np.round(pm,4), "pinch-cube mm", np.round((pm-c1)*1000,1), "cube moved mm", np.round((c1-cube)*1000,1), "d", np.round(dm,3))
J_IDX = ["right_index_MCP_FE","right_index_PIP"]
if ok:
    o = robot.move_joints({"right_index_MCP_FE":0.80, "right_index_PIP":0.58}, 1.0, intent="close the index finger toward the thumb to pinch the cube between the index pad (far +x face) and the thumb pad (near -x face)", expect="index pad touches the cube's far face and pushes it ~5 mm back against the thumb pad; the index then stops (blocked by the cube); the cube must not tip, roll, rise or move sideways."+NOTE)
    ok = not stopped(o,"close")
    time.sleep(0.4); o = robot.observe()
    c2,s2 = cube_avg(5); pm,_ = pinch_q(o["joint_pos"])
    jp = o["joint_pos"]
    print("after close: index MCP %.3f PIP %.3f thumb CMC_FE %.3f AA %.3f MCP_FE %.3f"%(jp["right_index_MCP_FE"],jp["right_index_PIP"],jp["right_thumb_CMC_FE"],jp["right_thumb_CMC_AA"],jp["right_thumb_MCP_FE"]))
    print("cube", np.round(c2,4), "std", np.round(s2,4), "moved mm", np.round((c2-cube)*1000,1), "pinch-cube mm", np.round((pm-c2)*1000,1))
    blocked = jp["right_index_MCP_FE"] < 0.72
    if ok and blocked and np.linalg.norm((c2-cube)[:2]) < 0.012 and abs(c2[2]-cube[2])<0.006:
        o = robot.move_joints({"right_index_MCP_FE":0.92, "right_index_PIP":0.62, "right_thumb_CMC_FE":1.86}, 0.8, intent="add a little extra squeeze on the pinched cube before lifting", expect="fingers press harder but barely move; the cube stays where it is, gripped between thumb and index, not rotating."+NOTE)
        stopped(o,"squeeze")
        time.sleep(0.4); o = robot.observe(); jp = o["joint_pos"]
        c3,s3 = cube_avg(5)
        print("after squeeze: index MCP %.3f PIP %.3f thumb CMC_FE %.3f"%(jp["right_index_MCP_FE"],jp["right_index_PIP"],jp["right_thumb_CMC_FE"]), "cube", np.round(c3,4), "moved mm", np.round((c3-cube)*1000,1))
    else:
        print("NOT squeezing: blocked", blocked)
for k in ["right_thumb_DP","right_index_DP"]: print(k, np.round(o["bodies"][k],4))
print("arm joints", [round(o["joint_pos"][j],4) for j in AJ], "time", round(time.time()-t0,1))

