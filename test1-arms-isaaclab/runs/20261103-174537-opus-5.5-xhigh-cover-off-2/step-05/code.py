from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
T = kin.fk(q, "right_hand_C_MC"); R = T[:3,:3]; p = T[:3,3]
for f in ["thumb","index","middle"]:
    Tf = kin.fk(q, f"right_{f}_DP")
    n = pad_normal(obs, f)
    print(f, "DP axes dot pad_normal:", np.round(Tf[:3,:3].T @ n,3))
    pp = kin.position(q, f"right_{f}_DP", PAD_POINT[f])
    print(f, "pad in hand frame", np.round(R.T @ (pp-p),3), "normal in hand frame", np.round(R.T@n,3))
Tl = kin.fk(q, "left_hand_C_MC"); Rl=Tl[:3,:3]; pl=Tl[:3,3]
for f in ["thumb","index"]:
    Tf = kin.fk(q, f"left_{f}_DP")
    pp = kin.position(q, f"left_{f}_DP", PAD_POINT[f])
    print("L", f, "pad in hand frame", np.round(Rl.T@(pp-pl),3), "DP rot in hand frame\n", np.round(Rl.T@Tf[:3,:3],2))
# Thumb opening test: vary thumb joints
import itertools
for cmc,mcp,ip in [(1.82,-0.49,0.03),(1.2,-0.49,0.03),(0.8,0.0,0.0),(1.82,0.3,0.3),(1.5,-0.3,0.0)]:
    qq = dict(q); qq["right_thumb_CMC_FE"]=cmc; qq["right_thumb_MCP_FE"]=mcp; qq["right_thumb_IP"]=ip
    tp = kin.position(qq,"right_thumb_DP",PAD_POINT["thumb"]); ip_ = kin.position(qq,"right_index_DP",PAD_POINT["index"])
    print("thumb cfg",cmc,mcp,ip,"thumb pad hand-frame",np.round(R.T@(tp-p),3),"dist to index pad",round(np.linalg.norm(tp-ip_),3))
ans = jev.ask(obs, {
 "headboard": ("noul", "Is there a headboard, wall or other obstacle directly at the head end of the bed (beyond y = 1.0) that would stop cloth being pulled off the head end?"),
 "behind": ("noul", "Is there a wall or obstacle within 2.5 m behind the robot (toward -y from the robot)?"),
 "duvet_exposed": ("noul", "At the foot-end opening, is part of the white duvet visibly exposed (not covered by the cover's top layer), e.g. its foot edge hanging below the top layer's edge?"),
 "gap": ("noul", "At the foot-end opening, is the cover's top layer edge lifted off the duvet so there is a visible gap between them?"),
})
print(ans)

