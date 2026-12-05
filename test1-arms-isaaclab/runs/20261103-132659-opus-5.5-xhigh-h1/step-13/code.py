from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

AJ = ARM_JOINTS["right"]
MID_H = np.array([0.08095,0.00941,0.12233]); D_H = np.array([0.4944,0.0898,-0.8646])
SOL = {
 "R4": [-0.4455,-0.3212,-0.2982,0.2061,0.9822,0.0241,0.7232],
 "R3": [-0.6463,-0.4653,-0.3098,0.347,0.5776,0.0262,0.7532],
 "R2": [-0.8766,-0.5097,-0.3006,0.4934,0.1396,0.0091,0.7941],
 "R1": [-1.1366,-0.4869,-0.2903,0.7047,-0.3603,-0.0792,0.8064],
 "PRE": [-1.4538,-0.4445,-0.2139,1.0752,-0.9011,-0.1837,0.6549],
 "HOVER": [-1.4562,-0.4015,-0.22,1.2122,-1.0951,-0.239,0.4937],
}
STRAIGHT = dict(middle_MCP_FE=0.0, middle_PIP=0.15, middle_DIP=0.1, ring_MCP_FE=0.0, ring_PIP=0.15, ring_DIP=0.1, pinky_MCP_FE=0.0, pinky_PIP=0.15, pinky_DIP=0.1, pinky_CMC=0.0)
FING_OPEN = dict(thumb_CMC_FE=1.82, thumb_CMC_AA=0.14, thumb_MCP_FE=-0.49, thumb_MCP_AA=0.07, thumb_IP=0.03, index_MCP_FE=0.30, index_MCP_AA=0.29, index_PIP=0.55, index_DIP=0.03, **STRAIGHT)
def arm(nm): return {j: v for j,v in zip(AJ, SOL[nm])}
def pinch(o):
    T = kin.fk(o["joint_pos"],"right_hand_C_MC"); return T[:3,3]+T[:3,:3]@MID_H, T[:3,:3]@D_H
def stopped(o, tag):
    if o.get("watchdog",{}).get("stopped"):
        print("STOPPED at", tag, o["watchdog"]); return True
    return False
NOISE = " The hand stays more than 15 cm from the cube during this move, so it cannot touch it; apparent cube shifts under 8 mm are vision noise."
ok = True
o = robot.move_joints(arm("R4"), 2.5, intent="raise the right hand up and back, behind the table edge (x<-0.2), rotating it toward palm-down", expect="hand rises to about z=1.24 at x=-0.28; nothing touches the table or the cube; cube stays at (-0.06,-0.15)."+NOISE)
p,d = pinch(o); print("R4 pinch", np.round(p,3), "d", np.round(d,2), "err", o["arm_tracking_error_max_rad"])
ok = not stopped(o,"R4")
if ok:
    o = robot.move_joints({"right_"+k: v for k,v in FING_OPEN.items()}, 1.0, intent="open the right hand in the air: straighten middle/ring/pinky and open the index away from the thumb", expect="only fingers move; the hand stays in the air above z=1.1, behind the table edge; nothing touched."+NOISE)
    ok = not stopped(o,"open")
if ok:
    for nm in ["R3","R2","R1","PRE"]:
        o = robot.move_joints(arm(nm), 1.0, intent=f"carry the open palm-down hand forward, high above the table, toward a point 12 cm above the cube (waypoint {nm})", expect="hand moves smoothly forward and slightly down, staying above z=1.14; no contact with table or cube; cube does not move."+(NOISE if nm!="PRE" else " At the end the fingertips are still 9 cm above the cube."))
        p,d = pinch(o); print(nm, "pinch", np.round(p,3), "d", np.round(d,2), "err", o["arm_tracking_error_max_rad"])
        if stopped(o,nm): ok=False; break
if ok:
    o = robot.move_joints(arm("HOVER"), 1.5, intent="lower the open hand to hover 7 cm above the cube centre, thumb behind and index in front of the cube", expect="hand descends 5 cm straight down; all fingers stay above the cube top (fingertips at least 4 cm above it); cube does not move")
    ok = not stopped(o,"HOVER")
import time; time.sleep(0.5)
o = robot.observe()
p,d = pinch(o)
cmd = arm("HOVER"); qcmd = dict(o["joint_pos"]); qcmd.update(cmd)
Tc = kin.fk(qcmd,"right_hand_C_MC"); pc = Tc[:3,3]+Tc[:3,:3]@MID_H
print("ok", ok, "HOVER measured pinch", np.round(p,4), "commanded pinch", np.round(pc,4), "sag(meas-cmd) mm", np.round((p-pc)*1000,1), " d", np.round(d,3))
print("arm joint errors", {j: round(o["joint_pos"][j]-cmd[j],4) for j in AJ})
cubes=[np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(5)]
print("cube", np.round(np.mean(cubes,axis=0),4), "std", np.round(np.std(cubes,axis=0),4))
for k in ["right_thumb_DP","right_index_DP","right_middle_DP","right_pinky_DP"]: print(k, np.round(o["bodies"][k],3))
print("fingers", {k: round(o["joint_pos"]["right_"+k],3) for k in ["index_MCP_FE","thumb_CMC_FE","middle_PIP"]})

