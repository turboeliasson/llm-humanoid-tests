import os, sys
sys.path.insert(0, os.getcwd())
code = r'''
import numpy as np, kin, ctl, plan, cam, json
from robot_sdk import robot
from scipy.optimize import minimize
TH=['thumb_CMC_FE','thumb_CMC_AA','thumb_MCP_FE','thumb_MCP_AA','thumb_IP']
FG=lambda f: [f+'_MCP_FE',f+'_PIP',f+'_DIP']
HN=TH+FG('index')+FG('middle')
PRE={'left':'lh_left_','right':'rh_right_'}
def _path(end, root):
    p=[]; n=end
    while n!=root: p.append(n); n=kin.LINKS[n]['parent']
    return p[::-1]
def _fkp(q, end, root):
    R=np.eye(3); p=np.zeros(3)
    for n in _path(end, root):
        pos,Rf=kin.FIXED[n]; p=p+R@pos; R=R@Rf
        j=kin.LINKS[n].get('joint')
        if j: R=R@kin.axang(j['axis_in_link'], q.get(j['name'],0.0))
    return R,p
def tip(q,f,side):
    P=kin.POINTS[side+'_'+f+'_tip']; R,p=_fkp(q,P['link'],side+'_wrist_yaw_link')
    return p+R@np.array(P['pos_in_link']), (R@kin.qmat(P['quat_wxyz_in_link']))[:,2]
def hand_cfg(side, gap, x0=None):
    pre=PRE[side]
    def build(x): return {pre+j:v for j,v in zip(HN,x)}
    def cost(x):
        q=build(x); pt,nt=tip(q,'thumb',side); pi,ni=tip(q,'index',side); pm,nm=tip(q,'middle',side)
        pf=(pi+pm)/2; nf=(ni+nm)/2; nf/=np.linalg.norm(nf); d=pt-pf; u=d/np.linalg.norm(d)
        return 100*(np.linalg.norm(d)-gap)**2+0.02*((1-nf@u)**2+(1+nt@u)**2)+10*np.linalg.norm(pi-pm-np.array([0,0,0.02]))**2
    if x0 is None: x0=np.array([0.8,0.0,0.3,0.0,0.3,0.6,0.5,0.3,0.6,0.5,0.3])
    if side=='right': pass
    r=minimize(cost,x0,bounds=[robot.limits[pre+j] for j in HN],method='L-BFGS-B')
    q=build(r.x)
    q[pre+'ring_MCP_FE']=-0.17; q[pre+'pinky_MCP_FE']=-0.17
    pt,_=tip(q,'thumb',side); pi,_=tip(q,'index',side); pm,_=tip(q,'middle',side)
    return q, (pt+(pi+pm)/2)/2, (pi+pm)/2-pt, r.fun
def make_hands():
    H={}
    for side in ['left','right']:
        H[side]={}
        for name,gap in [('open',0.095),('closed',0.045),('squeeze',0.025)]:
            q,c,u,f=hand_cfg(side,gap)
            H[side][name]={'q':q,'c':list(c),'u':list(u),'cost':f}
    json.dump(H,open('hands.json','w'))
    return H
def load_hands():
    H=json.load(open('hands.json'))
    for s in H:
        for k in H[s]: H[s][k]['c']=np.array(H[s][k]['c']); H[s][k]['u']=np.array(H[s][k]['u'])
    return H
def grasp_R(d, side, u):
    u=np.asarray(u,float); zc=np.array([0,0,1.0])
    e1=u/np.linalg.norm(u); e3=zc-(zc@e1)*e1; e3/=np.linalg.norm(e3); e2=np.cross(e3,e1)
    if side=='right': e2=-e2; e3=np.cross(e1,e2)
    d=np.asarray(d,float); d/=np.linalg.norm(d); up=np.array([0,0,1.0]); w3=np.cross(d,up)
    return np.column_stack([d,up,w3])@np.column_stack([e1,e2,e3]).T
def solve_hand(side, pinch, d, qseed, feet, H, comxy=(0.012,0.0), pelz=0.9815, wreg=0.02):
    q=dict(qseed)
    Rh=grasp_R(d, side, H[side]['closed']['u']); c=H[side]['closed']['c']
    target=np.asarray(pinch)-Rh@c
    w=side+'_wrist_yaw_link'
    tasks=[('lpos',w,target,1.0),('lrot',w,Rh,0.3),('jnt','waist_yaw_joint',0.0,wreg),('jnt','waist_pitch_joint',0.0,1.5*wreg),('jnt','waist_roll_joint',0.0,wreg)]
    free=plan.armj(side+'_')+['waist_yaw_joint','waist_pitch_joint']
    q,pel,err=plan.wb(q,feet,pelz,np.eye(3),comxy,tasks,free,iters=3)
    T=kin.fk(q,pel,np.eye(3))
    pe=np.linalg.norm(T[w][1]-target)
    return q,pel,pe
def pinch_actual(o, side, H):
    T,_=cam.world_T(o)
    Rw,pw=T[side+'_wrist_yaw_link']
    return pw+Rw@H[side]['closed']['c']
def detect_cube(show=True):
    c=robot.camera(); rgb=c['rgb']; dep=c['depth_m']
    o=robot.observe()
    if show: robot.show(rgb,'cube')
    r,g,b=[rgb[:,:,i].astype(int) for i in range(3)]
    mask=(r>120)&(r-g>50)&(g-b>10)&(r-b>90)
    if mask.sum()<20: return None, mask.sum()
    T,_=cam.world_T(o); Rc,pc=cam.cam_pose(T)
    vs,us=np.nonzero(mask)
    P=np.array([cam.pix2world(u,v,dep[v,u],Rc,pc) for u,v in zip(us,vs)])
    top=P[P[:,2]>P[:,2].max()-0.006]
    return {'top_mean':top.mean(0),'zmax':P[:,2].max(),'min':P.min(0),'max':P.max(0),'n':len(P)}, mask.sum()
'''
open('manip.py','w').write(code)
import manip, kin, ctl, plan, cam, numpy as np, json
from robot_sdk import robot
H=manip.make_hands()
for s in H:
    for k in H[s]: print(s,k,'cost',round(H[s][k]['cost'],6),'c',np.round(H[s][k]['c'],3),'u',np.round(H[s][k]['u'],3))
cube,n=manip.detect_cube(show=True)
print('cube', {k:(np.round(v,4) if hasattr(v,'__len__') else v) for k,v in cube.items()}, n)
o=robot.observe(); print('t',o['time'])

