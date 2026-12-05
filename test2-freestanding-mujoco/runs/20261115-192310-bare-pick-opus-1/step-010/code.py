import sys, os, json, itertools, time
sys.path.insert(0, os.getcwd())
import fk, numpy as np
from robot_sdk import robot
inv = np.linalg.inv
q0 = {j:0.0 for j in robot.JOINTS}
X = fk.fk(q0)
H = X['rh_right_hand_C_MC']; Hi = inv(H)
def inhand(X, name):
    P = fk.point(X, name); return Hi @ P
print("hand frame axes in wrist_yaw frame:\n", (inv(X['right_wrist_yaw_link']) @ H)[:3,:3].round(3))
print("hand_c", inhand(X,'right_hand_c')[:3,3].round(4), "palm", inhand(X,'right_palm')[:3,3].round(4))
for f in ['thumb','index','middle','ring','pinky']:
    P = inhand(X, f'right_{f}_tip'); print(f, "tip", P[:3,3].round(4), "normal", P[:3,2].round(3))
for L in fk.LINKS:
    if L['name'].startswith('rh_right_thumb') or L['name'] in ('rh_right_index_MCP_VL','rh_right_middle_MCP_VL'):
        print(L['name'], (Hi@X[L['name']])[:3,3].round(4), "axis(hand)", ((Hi@X[L['name']])[:3,:3]@np.array(L['joint']['axis_in_link'])).round(3) if L.get('joint') else None)
# search
t0=time.time()
th = []
for a,b,c,d in itertools.product(np.linspace(0,1.9,9), [-0.3,0,0.3], np.linspace(-0.4,1.2,6), [0,0.4,0.8]):
    q = dict(q0); q.update({'rh_right_thumb_CMC_FE':a,'rh_right_thumb_CMC_AA':b,'rh_right_thumb_MCP_FE':c,'rh_right_thumb_IP':d})
    Xq = fk.fk(q); P = inhand(Xq,'right_thumb_tip')
    th.append(((a,b,c,d), P[:3,3], P[:3,2]))
ix = []
for a,b in itertools.product(np.linspace(0,1.5,11), np.linspace(0,1.5,7)):
    q = dict(q0); q.update({'rh_right_index_MCP_FE':a,'rh_right_index_PIP':b,'rh_right_index_DIP':0.7*b,'rh_right_middle_MCP_FE':a,'rh_right_middle_PIP':b,'rh_right_middle_DIP':0.7*b})
    Xq = fk.fk(q); P = inhand(Xq,'right_index_tip'); M = inhand(Xq,'right_middle_tip')
    ix.append(((a,b), P[:3,3], P[:3,2], M[:3,3], M[:3,2]))
print("fk time", time.time()-t0)
res = []
for tq, tp, tn in th:
    for iq, ip, inn, mp, mn in ix:
        cp = (ip+mp)/2; cn = (inn+mn)/2; cn/=np.linalg.norm(cn)
        dvec = cp - tp; sep = np.linalg.norm(dvec); u = dvec/sep
        score = abs(sep-0.05)*20 + (1+np.dot(tn,cn)) + (1-np.dot(tn,u)) + (1+np.dot(cn,u)) + 0.5*np.linalg.norm(ip-mp)
        res.append((score, tq, iq, sep, tp, cp, tn, cn))
res.sort(key=lambda r: r[0])
for r in res[:12]:
    print(f"score={r[0]:.3f} thumb(CMC_FE,AA,MCP_FE,IP)={np.round(r[1],2)} idx(MCP,PIP)={np.round(r[2],2)} sep={r[3]:.3f} tp={r[4].round(3)} cp={r[5].round(3)} tn={r[6].round(2)} cn={r[7].round(2)}")
json.dump([dict(score=r[0], thumb=list(r[1]), idx=list(r[2]), sep=r[3], tp=r[4].tolist(), cp=r[5].tolist(), tn=r[6].tolist(), cn=r[7].tolist()) for r in res[:40]], open('pinch_cands.json','w'))

