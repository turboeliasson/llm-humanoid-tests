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
def cube_avg(n=5):
    c=[np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(n)]; return np.mean(c,axis=0), np.std(c,axis=0)
def stopped(o, tag):
    if o.get("watchdog",{}).get("stopped"):
        print("STOPPED at", tag, o["watchdog"]["reason_state"]); return True
    return False
c0,_ = cube_avg(); print("cube before", np.round(c0,4))
o = robot.move_joints(arm("R4"), 2.5, intent="raise the right hand up and back behind the table edge, rotating toward palm-down", expect="far from cube; nothing touched", watch=False)
p,d = pinch(o); print("R4 pinch", np.round(p,3), "d", np.round(d,2), "err", o["arm_tracking_error_max_rad"])
o = robot.move_joints({"right_"+k: v for k,v in FING_OPEN.items()}, 1.0, intent="open the right hand in the air", expect="only fingers move", watch=False)
c1,s1 = cube_avg(); print("cube after R4+open", np.round(c1,4), "std", np.round(s1,4), "moved mm", np.round((c1-c0)*1000,1))
pts = np.array([o["bodies"][k] for k in o["bodies"] if k.startswith("right_") and ("DP" in k or "hand" in k or "wrist" in k)])
print("right hand pts min z %.3f max x %.3f"%(pts[:,2].min(), pts[:,0].max()))
ok = np.linalg.norm((c1-c0)[:2]) < 0.008
if ok:
    for nm in ["R3","R2","R1","PRE"]:
        o = robot.move_joints(arm(nm), 1.0, intent=f"carry the open palm-down hand forward high above the table toward a point 12 cm above the cube (waypoint {nm})", expect="hand moves smoothly forward, staying above z=1.14 and at least 8 cm from the cube; no contact with table or cube; the cube stays put. The arm may partly block the camera's view, so apparent cube shifts under 10 mm are vision noise.")
        p,d = pinch(o); print(nm, "pinch", np.round(p,3), "d", np.round(d,2), "err", o["arm_tracking_error_max_rad"])
        if stopped(o,nm): ok=False; break
import time; time.sleep(0.3)
o = robot.observe(); p,d = pinch(o)
c2,s2 = cube_avg(); print("ok", ok, "final pinch", np.round(p,4), "d", np.round(d,3), "cube", np.round(c2,4), "std", np.round(s2,4))
print("joint pos", [round(o["joint_pos"][j],4) for j in AJ])

