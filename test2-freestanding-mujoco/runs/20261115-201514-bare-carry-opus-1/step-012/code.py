import os, sys
sys.path.insert(0, os.getcwd())
import kin, numpy as np
from scipy.optimize import minimize
from robot_sdk import robot
# chain FK for hand within wrist_yaw frame
def path(end, root):
    p=[]; n=end
    while n!=root: p.append(n); n=kin.LINKS[n]['parent']
    return p[::-1]
def fkp(q, end, root='left_wrist_yaw_link'):
    R=np.eye(3); p=np.zeros(3)
    for n in path(end, root):
        pos,Rf=kin.FIXED[n]; p=p+R@pos; R=R@Rf
        j=kin.LINKS[n].get('joint')
        if j:
            Rj=kin.axang(j['axis_in_link'], q.get(j['name'],0.0)); R=R@Rj
    return R,p
def tip(q, f, side='left'):
    P=kin.POINTS[side+'_'+f+'_tip']; R,p=fkp(q,P['link'], side+'_wrist_yaw_link')
    return p+R@np.array(P['pos_in_link']), (R@kin.qmat(P['quat_wxyz_in_link']))[:,2]
pre='lh_left_'
TH=['thumb_CMC_FE','thumb_CMC_AA','thumb_MCP_FE','thumb_MCP_AA','thumb_IP']
FG=lambda f: [f+'_MCP_FE',f+'_PIP',f+'_DIP']
lims={j:robot.limits[pre+j] for j in TH+FG('index')+FG('middle')}
# optimize: thumb tip and (index+middle) tips separated by gap g along opposing pads
def build(x):
    q={}
    for j,v in zip(TH+FG('index')+FG('middle'), x): q[pre+j]=v
    return q
def cost(x, gap):
    q=build(x)
    pt,nt=tip(q,'thumb'); pi,ni=tip(q,'index'); pm,nm=tip(q,'middle')
    pf=(pi+pm)/2; nf=(ni+nm)/2; nf/=np.linalg.norm(nf)
    c = 0
    d = pt-pf
    c += 100*(np.linalg.norm(d)-gap)**2
    # pads face each other along d
    if gap>0:
        u=d/np.linalg.norm(d)
        c += 0.02*((1-nf@u)**2 + (1+nt@u)**2)
    else:
        c += 0.02*(1+nt@nf)**2
    c += 100*np.linalg.norm(pi-pm-(np.array([0,0,0.02])))**2*0.1
    return c
x0=np.array([0.8,0.0,0.3,0.0,0.3, 0.6,0.5,0.3, 0.6,0.5,0.3])
bounds=[lims[j] for j in TH+FG('index')+FG('middle')]
res={}
for gap in [0.075, 0.045]:
    r=minimize(cost, x0, args=(gap,), bounds=bounds, method='L-BFGS-B')
    q=build(r.x)
    pt,nt=tip(q,'thumb'); pi,ni=tip(q,'index'); pm,nm=tip(q,'middle')
    print('gap',gap,'cost',r.fun, dict(zip(TH+FG('index')+FG('middle'), np.round(r.x,3))))
    print('  thumb',pt.round(3),nt.round(2),' index',pi.round(3),ni.round(2),' middle',pm.round(3),nm.round(2), 'center', ((pt+(pi+pm)/2)/2).round(3))
    res[gap]=r.x
import json
json.dump({str(k):list(v) for k,v in res.items()}, open('grasp.json','w'))

