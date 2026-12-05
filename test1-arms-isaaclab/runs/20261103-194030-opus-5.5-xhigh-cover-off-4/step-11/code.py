from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
def local(q, side, link, off=(0,0,0)):
    T = kin.fk(q, f"{side}_hand_C_MC"); Ti = np.linalg.inv(T)
    p = np.array(kin.position(q, f"{side}_{link}", off)); return (Ti[:3,:3]@p + Ti[:3,3])
def localdir(q, side, link, axis=1):
    T = kin.fk(q, f"{side}_hand_C_MC"); D = kin.fk(q, f"{side}_{link}")
    return T[:3,:3].T @ D[:3,axis]
for side in ["right","left"]:
    print("=== ", side, "PALM_POINT local", PALM_POINT[side])
    q = dict(q0)
    # current
    for f in ["thumb","index","middle"]:
        off = PAD_POINT[f] if side=="right" else (PAD_POINT[f][0], -PAD_POINT[f][1], 0)
        print(f, "pad local", np.round(local(q, side, f+"_DP", off),3), "y-axis", np.round(localdir(q, side, f+"_DP",1),2), "x-axis", np.round(localdir(q, side, f+"_DP",0),2))
# vary thumb and index for right hand
side="right"
TH = HAND_JOINTS[side]["thumb"]; IX = HAND_JOINTS[side]["index"]
print(TH, IX)
for cmc in [1.0, 1.4, 1.8]:
  for mcp in [-0.4, 0.0, 0.4]:
    for imcp in [0.3, 0.6, 0.9]:
        q = dict(q0); q[TH[0]]=cmc; q[TH[1]]=0.0; q[TH[2]]=mcp; q[TH[3]]=0.0; q[TH[4]]=0.2
        q[IX[0]]=imcp; q[IX[1]]=0.0; q[IX[2]]=0.3; q[IX[3]]=0.15
        t = local(q, side, "thumb_DP", PAD_POINT["thumb"]); i = local(q, side, "index_DP", PAD_POINT["index"])
        tn = localdir(q, side, "thumb_DP"); inn = localdir(q, side, "index_DP")
        print(f"cmc {cmc} mcp {mcp} imcp {imcp} | gap {np.linalg.norm(t-i):.3f} mid {np.round((t+i)/2,3)} t-i dir {np.round((i-t)/max(1e-6,np.linalg.norm(i-t)),2)} tn {np.round(tn,2)} in {np.round(inn,2)} face {np.dot(tn,inn):.2f}")

