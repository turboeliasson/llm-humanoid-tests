import os, sys
sys.path.insert(0, os.getcwd())
w=open('walk.py').read()
if 'LEGLINKS' not in w:
    w=w.replace("def leg_ff(o):", r'''LEGLINKS={s:[n for n in ctl.PATH[s][1:]] for s in ['left_','right_']}
def _leg_V(q,s,R):
    Rb=np.eye(3); p=np.zeros(3); V=0.0
    for n in ctl.PATH[s][1:]:
        pos,Rf=kin.FIXED[n]; p=p+Rb@pos; Rb=Rb@Rf
        j=kin.LINKS[n].get('joint')
        if j: Rb=Rb@kin.axang(j['axis_in_link'], q[j['name']])
        cw=R@(p+Rb@np.array(kin.LINKS[n]['com_in_link']))
        V+=kin.LINKS[n]['mass_kg']*9.81*cw[2]
    return V
def leg_ff(o):''')
    w=w.replace("        Fp=R.T@np.array([0,0,F])\n        t=-J.T@Fp\n",
                "        Fp=R.T@np.array([0,0,F])\n        t=-J.T@Fp\n        V0=_leg_V(q,s,R)\n        for i,j in enumerate(js):\n            qq[j]=q[j]+1e-5; t[i]+=(_leg_V(qq,s,R)-V0)/1e-5; qq[j]=q[j]\n")
    w=w.replace("            com = np.asarray(com_fn(i),float)\n            qp = self.P.solve(","            com = np.asarray(com_fn(i),float)\n            self.P.q.update(self.extra)\n            qp = self.P.solve(")
    open('walk.py','w').write(w)
code=r'''
import numpy as np, kin, ctl, plan, cam, walk, manip, json
from robot_sdk import robot
ARMS=[s+j for s in ['left_','right_'] for j in plan.ARM]
def save_feet(S):
    json.dump({'left_sole':list(map(float,S.feet['left_'])),'right_sole':list(map(float,S.feet['right_']))},open('feet.json','w'))
    json.dump({k:list(map(float,v)) for k,v in S.feet.items()},open('feet_walk.json','w'))
def load_session(o, pelz=0.96):
    f=json.load(open('feet_walk.json'))
    qn=walk.nominal(o)
    for k in robot.JOINTS:
        if k in ARMS or k.startswith(('lh_','rh_')) or k.startswith('waist') or k.startswith('head'): qn[k]=o['joint_pos'][k]
    S=walk.make_session(o,qn,pelz=pelz)
    S.feet={k:np.array(v) for k,v in f.items()}
    S._lastcom=walk.mid(S)
    S.P.pel=np.array([S._lastcom[0],S._lastcom[1],pelz])
    S.extra={k:o['joint_pos'][k] for k in robot.JOINTS if (k in ARMS or k.startswith(('lh_','rh_','waist','head')))}
    S.P.q.update(S.extra); S.P.solve(S.feet,S._lastcom,pelz,iters=6)
    return S
def upper(q): return {k:q[k] for k in q if (k in ARMS or k.startswith(('lh_','rh_','waist','head')))}
def move_upper(S, o, target, n, tag='', every=None):
    a=dict(S.extra); b=dict(a); b.update(target)
    ev=S.every; S.every=every if every is not None else max(1,n//2)
    def fn(i):
        s=ctl.smooth((i+1)/n); S.extra={k:a[k]+(b[k]-a[k])*s for k in b}
        return S._lastcom
    o,ok=S.run(o,n,fn,tag=tag,rlim=0.08); S.every=ev
    return o,ok
def feet_for_wb(S):
    return {s:(np.asarray(S.feet[s],float),np.eye(3)) for s in ['left_','right_']}
def kf(S, side, pinch, d, hand, H, seed, cfg='open'):
    """solve upper-body keyframe so that the 'cfg' pinch centre of `side` hand is at pinch with opposition along d"""
    uo=H[side]['open']['u']; co=H[side][cfg]['c'] if cfg else H[side]['open']['c']
    Rg=manip.grasp_R(d,side,uo)
    q=dict(seed); q.update(H[side][hand]['q'])
    wl=side+'_wrist_yaw_link'; target=np.asarray(pinch)-Rg@co
    tasks=[('lpos',wl,target,1.0),('lrot',wl,Rg,0.3),('jnt','waist_yaw_joint',0.0,0.02),('jnt','waist_pitch_joint',0.0,0.03)]
    free=plan.armj(side+'_')+['waist_yaw_joint','waist_pitch_joint']
    q,pel,err=plan.wb(q,feet_for_wb(S),S.pelz+0.0,np.eye(3),S._lastcom,tasks,free,iters=3)
    T=kin.fk(q,pel,np.eye(3)); pe=np.linalg.norm(T[wl][1]-target)
    return upper(q), pe
def pinch_actual(o, side, H, cfg='open'):
    T,_=cam.world_T(o); Rw,pw=T[side+'_wrist_yaw_link']; return pw+Rw@H[side][cfg]['c']
def detect(o):
    c=robot.camera(); rgb=c['rgb']; dep=c['depth_m']
    T,_=cam.world_T(o); Rc,pc=cam.cam_pose(T)
    r,g,b=[rgb[:,:,i].astype(int) for i in range(3)]
    mask=(r>120)&(r-g>50)&(g-b>10)&(r-b>90)
    if mask.sum()<30: return None, rgb
    vs,us=np.nonzero(mask)
    P=np.array([cam.pix2world(u,v,dep[v,u],Rc,pc) for u,v in zip(us,vs)])
    top=P[P[:,2]>P[:,2].max()-0.006]
    import cv2
    rect=cv2.minAreaRect((top[:,:2]*1000).astype(np.float32))
    ang=np.radians(rect[2]); ang=(ang+np.pi/4)%(np.pi/2)-np.pi/4
    return {'center':np.array([top[:,0].mean(),top[:,1].mean(),P[:,2].max()-0.025]),'yaw':ang,'rect':rect,'zmax':P[:,2].max(),'n':len(P)}, rgb
'''
open('task.py','w').write(code)
import task, walk, ctl, kin, cam, manip, plan, numpy as np, json
from robot_sdk import robot
o=robot.observe()
print('t',o['time'],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'roll',o['imu']['roll'])
H=manip.load_hands()
S=task.load_session(o,pelz=0.96)
task.save_feet(S)
print('feet',S.feet,'pel',S.P.pel.round(3))
S.every=50
o,ok=S.run(o,25,lambda i:S._lastcom,tag='hold')
# look at the table
o,ok=task.move_upper(S,o,{'head_pitch_joint':0.45,'head_yaw_joint':0.0},50,tag='head')
cube,rgb=task.detect(o); robot.show(rgb,'view')
print('cube',cube)
json.dump({'cube':list(cube['center']),'yaw':float(cube['yaw'])},open('cube.json','w'))
print('t',o['time'])

