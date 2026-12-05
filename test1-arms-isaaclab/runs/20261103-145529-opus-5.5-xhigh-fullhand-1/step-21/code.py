from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

import json
obs = robot.observe(); lim=kin.limits
AJ = ARM_JOINTS["right"]; TJ=HAND_JOINTS["right"]["thumb"]
def cube_avg(n=4): return np.mean([robot.observe()["perceived_objects"]["orange_cube"]["position"] for _ in range(n)],axis=0)
c0=cube_avg(5); print("cube start", np.round(c0,4))
fin_open={"right_index_MCP_FE":0.0,"right_index_MCP_AA":0.1,"right_index_PIP":0.3,"right_index_DIP":0.15,"right_middle_MCP_FE":0.0,"right_middle_MCP_AA":0.03,"right_middle_PIP":0.3,"right_middle_DIP":0.15,"right_ring_MCP_FE":0.0,"right_ring_MCP_AA":-0.03,"right_ring_PIP":0.3,"right_ring_DIP":0.15,"right_pinky_CMC":0.1,"right_pinky_MCP_FE":0.0,"right_pinky_MCP_AA":-0.1,"right_pinky_PIP":0.3,"right_pinky_DIP":0.15}
thumb_open={'right_thumb_CMC_FE': 1.629, 'right_thumb_CMC_AA': -0.199, 'right_thumb_MCP_FE': -0.119, 'right_thumb_MCP_AA': -0.199, 'right_thumb_IP': 1.23}
thumb_final={'right_thumb_CMC_FE':1.77,'right_thumb_CMC_AA':0.15,'right_thumb_MCP_FE':-0.37,'right_thumb_MCP_AA':-0.15,'right_thumb_IP':0.25}
def clipj(j,v,m=0.03): return float(np.clip(v, lim[j][0]+m, lim[j][1]-m))
def finger_targets(f,s):
    return {f"right_{f}_MCP_FE":clipj(f"right_{f}_MCP_FE",0.4*s), f"right_{f}_PIP":clipj(f"right_{f}_PIP",0.3+0.5*s), f"right_{f}_DIP":0.15+0.1*max(0,s-1)}
def thumb_targets(s):
    return {j:clipj(j, thumb_open[j]+(thumb_final[j]-thumb_open[j])*s) for j in TJ}
def all_targets(S):
    tg=dict(fin_open)
    for f in ["index","middle","ring","pinky"]: tg.update(finger_targets(f,S[f]))
    tg.update(thumb_targets(S["thumb"])); return tg
S={f:0.0 for f in FINGERS}; done={f:False for f in FINGERS}; contact_s={}
SMAX={"thumb":1.4,"index":1.6,"middle":1.6,"ring":1.6,"pinky":1.7}
for it in range(25):
    for f in FINGERS:
        if not done[f]: S[f]=min(SMAX[f], S[f]+0.08)
    r=robot.move_joints(all_targets(S), 0.3, intent="close the thumb and four fingers slowly around the cube, each stopping when its pad touches",
                        expect="finger pads approach the cube's far face and the thumb pad its near face; light pad contacts appear; cube stays on the table and moves at most a few mm")
    o=robot.observe(); tch=o["right_hand_touch_N"]; lag=o["right_finger_lag_rad"]
    for f in FINGERS:
        if not done[f] and (tch[f]>0.2 or lag[f]>0.05):
            done[f]=True; contact_s[f]=S[f]
        elif not done[f] and S[f]>=SMAX[f]:
            done[f]=True
    print(it, "S", {f:round(S[f],2) for f in FINGERS}, "touch", {k:round(v,2) for k,v in tch.items()}, "lag", {k:round(v,3) for k,v in lag.items()}, "stopped" if r.get("watchdog",{}).get("stopped") else "")
    if all(done.values()): break
print("contact_s", contact_s)
c1=cube_avg(4); print("cube after close", np.round(c1,4), "shift mm", np.round((c1-c0)*1000,1))
# squeeze: touched fingers +0.3 in s (~ +0.12 MCP, +0.15 PIP), thumb +0.2
for f in FINGERS:
    if f in contact_s: S[f]=min(SMAX[f]+0.2, S[f]+(0.2 if f=="thumb" else 0.3))
tg=all_targets(S)
r=robot.move_joints(tg, 0.8, intent="add a gentle squeeze with the fingers and thumb that are touching the cube",
                    expect="contact forces on the touching pads rise moderately; the cube is held between thumb and fingers and does not slide away")
o=robot.observe()
print("after squeeze touch", {k:round(v,2) for k,v in o["right_hand_touch_N"].items()}, "lag", {k:round(v,3) for k,v in o["right_finger_lag_rad"].items()}, "wd", r.get("watchdog",{}).get("stopped"))
c2=cube_avg(4); print("cube after squeeze", np.round(c2,4))
print("pads", {k:np.round(v,4).tolist() for k,v in finger_pads(o).items()})
print("FINAL_HAND", json.dumps(tg))
print("S", json.dumps(S))

