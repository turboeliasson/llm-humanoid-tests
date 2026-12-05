from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
q0 = dict(obs["joint_pos"])
np.set_printoptions(precision=4, suppress=True)
PAD = np.array([0.013, 0.007, 0.0])
def hframe(q):
    T = kin.fk(q, "right_hand_C_MC"); return T[:3,:3], T[:3,3]
def pads_hand(q):
    R,p = hframe(q)
    out = {}
    for f in ["thumb","index"]:
        T = kin.fk(q, f"right_{f}_DP")
        pad = T[:3,:3]@PAD + T[:3,3]
        nrm = T[:3,:3]@np.array([0,1,0])
        out[f] = (R.T@(pad-p), R.T@nrm)
    return out
def setf(q, **kw):
    qq = dict(q)
    for k,v in kw.items(): qq["right_"+k] = v
    return qq
base = dict(thumb_CMC_FE=1.82, thumb_CMC_AA=0.14, thumb_MCP_FE=-0.49, thumb_MCP_AA=0.07, thumb_IP=0.03, index_MCP_FE=0.95, index_MCP_AA=0.29, index_PIP=0.55, index_DIP=0.03)
def report(tag, kw):
    c = dict(base); c.update(kw)
    pd = pads_hand(setf(q0, **c))
    t, tn = pd["thumb"]; i, inn = pd["index"]
    gap = np.linalg.norm(t-i); mid = (t+i)/2; d = (t-i)/gap
    print(tag, "gap %.4f"%gap, "mid", mid, "d(t-i)", d, "tn.d %.2f in.d %.2f"%(-tn@d, inn@d))
report("demo_open", {})
report("demo_closed", dict(thumb_CMC_FE=1.87, thumb_CMC_AA=0.27, thumb_MCP_AA=0.0))
for imcp in [0.3, 0.5, 0.7]:
    for ipip in [0.3, 0.55]:
        report(f"idx MCP{imcp} PIP{ipip}", dict(index_MCP_FE=imcp, index_PIP=ipip))
for tc in [1.0, 1.3, 1.6]:
    for tm in [-0.49, 0.0]:
        report(f"thumb CMC{tc} MCP{tm}", dict(thumb_CMC_FE=tc, thumb_MCP_FE=tm))
# other fingertips in hand frame (current curled config)
R,p = hframe(q0)
for f in ["middle","ring","pinky"]:
    T = kin.fk(q0, f"right_{f}_DP"); print(f, "DP origin hand", R.T@(T[:3,3]-p), "tip", R.T@(T[:3,:3]@np.array([0.022,0,0])+T[:3,3]-p))
for f in ["thumb","index"]:
    T = kin.fk(q0, f"right_{f}_DP"); print(f, "tip hand", R.T@(T[:3,:3]@np.array([0.022,0,0])+T[:3,3]-p))

