from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
q = dict(obs["joint_pos"])
MARG=0.15
def clipq(name, v):
    lo,hi = kin.limits[name]; return float(np.clip(v, lo+MARG, hi-MARG))
def rotvec(R):
    c = np.clip((np.trace(R)-1)/2, -1, 1); th = np.arccos(c)
    if th < 1e-6: return np.zeros(3)
    w = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(2*np.sin(th))
    return w*th
def pads(qq, side):
    t = kin.position(qq, f"{side}_thumb_DP", PAD_POINT["thumb"]); i = kin.position(qq, f"{side}_index_DP", PAD_POINT["index"])
    return t, i
def ik(q0, side, target, Rt, link_rot, wrot=0.2, iters=250):
    js = ARM_JOINTS[side]; qq = dict(q0)
    def P(qx):
        t,i = pads(qx, side); return (t+i)/2
    for it in range(iters):
        T = kin.fk(qq, link_rot); p = P(qq)
        e = np.concatenate([np.array(target)-p, rotvec(Rt @ T[:3,:3].T)*wrot])
        if np.linalg.norm(e[:3]) < 1e-3: break
        J = np.zeros((6, len(js))); h=1e-4
        for k,j in enumerate(js):
            q2 = dict(qq); q2[j] += h
            T2 = kin.fk(q2, link_rot)
            J[:,k] = np.concatenate([(P(q2)-p)/h, rotvec(T2[:3,:3] @ T[:3,:3].T)/h*wrot])
        dq = J.T @ np.linalg.solve(J@J.T + 0.03**2*np.eye(6), e)
        for k,j in enumerate(js):
            qq[j] = clipq(j, qq[j] + float(np.clip(dq[k], -0.15, 0.15)))
    return qq
def arm_t(qq, sides=("left","right")):
    return {j: qq[j] for s in sides for j in ARM_JOINTS[s]}
def ex(o):
    e = o["perceived_objects"]["bedding_extent"]; return np.round(e["duvet_cover"]["bbox_max"],3), np.round(e["duvet"]["bbox_max"],3)
print("start", ex(obs), "left hand", np.round(obs["bodies"]["left_hand_C_MC"],3))
o = robot.move_joints({"left_thumb_CMC_FE": 1.2, "left_thumb_CMC_AA": clipq("left_thumb_CMC_AA", -0.15), "left_index_MCP_FE": 0.3, "left_index_PIP": 0.2,
                       "left_middle_MCP_FE": 0.3, "left_ring_MCP_FE": 0.3, "left_pinky_MCP_FE": 0.3}, 1.0, intent="open the left hand wide to let go of the cover", expect="left fingers open; cloth slides off")
qq = dict(o["joint_pos"]); tq = dict(qq)
# move left hand down-forward (toward the bed) slightly then out to +x and up
tq.update(arm_t(ik(qq, "left", (0.62, 0.98, 0.70), kin.fk(qq,"left_hand_C_MC")[:3,:3], "left_hand_C_MC"), ("left",)))
o = robot.move_joints(arm_t(tq, ("left",)), 1.0, intent="lower the open left hand slightly toward the bed so the snagged cover slides off it", expect="cover drops off the left hand onto the bed")
print("after lower", ex(o), "left hand", np.round(o["bodies"]["left_hand_C_MC"],3))
init = {"left": [0.033,-0.129,0.33,-0.497,-1.387,0.33,0.842], "right": [0.091,-0.222,-0.04,-0.473,1.557,-0.018,-0.858]}
t = {}
for s in ["left","right"]:
    for j,v in zip(ARM_JOINTS[s], init[s]): t[j] = clipq(j, v)
o = robot.move_joints(t, 1.5, intent="retract both arms to the carry pose, away from the cloth", expect="hands come away cleanly; cloth stays on the bed")
cm, dm = ex(o)
print("after retract", cm, dm, "left hand", np.round(o["bodies"]["left_hand_C_MC"],3))
print("left joints", {j: round(o["joint_pos"][j],3) for j in ["left_thumb_CMC_FE","left_thumb_CMC_AA","left_index_MCP_FE","left_index_PIP"]})
if cm[1] < 1.03 and cm[2] < 0.85:
    o = robot.walk_to(1.08, 1.45, yaw=np.pi/2, duration=2.5)
    print("walked", np.round(o["base_pose_xyzw"][:2],3), ex(o))
else:
    print("cloth may still be caught; not walking")

