import os, sys
sys.path.insert(0, os.getcwd())
import manip, kin, ctl, plan, cam, numpy as np, json, cv2
from robot_sdk import robot
H=manip.load_hands()
st=json.load(open('state_grasp.json')); delta2=np.array(st['delta2'])
o=robot.observe()
qcur={j:o['joint_pos'][j] for j in robot.JOINTS}
qL=st['qL']
qbase=dict(qL)
qbase.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25})
for k in ctl.legj('left_')+ctl.legj('right_'):
    if 'pitch' not in k and 'knee' not in k: qbase[k]=0.0
for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']: qbase[k]=0.0
rest_arm={'shoulder_pitch_joint':0.35,'shoulder_roll_joint':0.18,'shoulder_yaw_joint':0.0,'elbow_joint':0.87,'wrist_roll_joint':0.0,'wrist_pitch_joint':0.0,'wrist_yaw_joint':0.0}
for s,sg in [('left_',1),('right_',-1)]:
    for k,v in rest_arm.items(): qbase[s+k]= v*sg if 'roll' in k and 'wrist' not in k else v
feet={'left_':(np.array([0.0125,0.1044,0.0]),np.eye(3)),'right_':(np.array([0.0118,-0.1038,0.0]),np.eye(3))}
C=ctl.Ctl()
def go(o, qa, qb, n, tag, every=None):
    def pf(i):
        s=ctl.smooth((i+1)/n); return {k: qa[k]+(qb[k]-qa[k])*s for k in qa}, np.eye(3), 'both'
    return ctl.run(C,o,n,pf,every=every or max(1,n//2),tag=tag)
def mk(side, d):
    uo=H[side]['open']['u']; co=H[side]['open']['c']; Rg=manip.grasp_R(d,side,uo)
    def solve(p, seed, hand, comxy=(0.012,0.0)):
        q=dict(seed); q.update(H[side][hand]['q'])
        w=side+'_wrist_yaw_link'; target=np.asarray(p)-Rg@co
        tasks=[('lpos',w,target,1.0),('lrot',w,Rg,0.3),('jnt','waist_yaw_joint',0.0,0.02),('jnt','waist_pitch_joint',0.0,0.03)]
        free=plan.armj(side+'_')+['waist_yaw_joint','waist_pitch_joint']
        q,pel,err=plan.wb(q,feet,0.9815,np.eye(3),comxy,tasks,free,iters=3)
        T=kin.fk(q,pel,np.eye(3)); return q,np.linalg.norm(T[w][1]-target)
    def actual(o):
        T,_=cam.world_T(o); Rw,pw=T[side+'_wrist_yaw_link']; return pw+Rw@co
    return solve, actual
# ---- place with right hand
solveR,actR=mk('right',[1,0,0])
place=np.array([0.40,0.03,1.025])
q1,pe=solveR(place+[0,0,0.10]+delta2, qL, 'squeeze'); q1.update(H['right']['squeeze']['q']); print('q1 err',round(pe,4))
o=go(o,qcur,q1,120,'carry')
o=go(o,q1,q1,15,'hold1')
a=actR(o); print('actual',a.round(4),'want',(place+[0,0,0.10]).round(4)); d3=delta2+(place+[0,0,0.10]-a)
q2,pe=solveR(place+[0,0,0.015]+d3, q1, 'squeeze'); q2.update(H['right']['squeeze']['q'])
o=go(o,q1,q2,90,'lower')
o=go(o,q2,q2,10,'hold2')
print('touch at place', o['touch']['right'], 'actual', actR(o).round(4))
q3=dict(q2); q3.update(H['right']['open']['q'])
o=go(o,q2,q3,30,'release')
q4,pe=solveR(place+[0,0,0.13]+d3, q3, 'open')
o=go(o,q3,q4,75,'up')
q5=dict(qbase); q5.update({k:0.0 for k in robot.JOINTS if k.startswith('rh_')})
for k in robot.JOINTS:
    if k.startswith('lh_'): q5[k]=q4[k]
o=go(o,q4,q5,100,'retract')
o=go(o,q5,q5,25,'settle')
res,n=manip.detect_cube(show=True)
print('cube after place', res)
# yaw estimate
c=robot.camera(); rgb=c['rgb']; dep=c['depth_m']; T,_=cam.world_T(o); Rc,pc=cam.cam_pose(T)
r,g,b=[rgb[:,:,i].astype(int) for i in range(3)]; mask=(r>120)&(r-g>50)&(g-b>10)&(r-b>90)
vs,us=np.nonzero(mask); P=np.array([cam.pix2world(u,v,dep[v,u],Rc,pc) for u,v in zip(us,vs)])
top=P[P[:,2]>P[:,2].max()-0.006]
rect=cv2.minAreaRect((top[:,:2]*1000).astype(np.float32))
print('top rect', rect, 'top mean', top.mean(0).round(4), 'zmax', P[:,2].max().round(4))
json.dump({'q_after_place':{k:o['joint_pos'][k] for k in robot.JOINTS},'top_mean':list(top.mean(0)),'rect':[list(rect[0]),list(rect[1]),rect[2]],'zmax':float(P[:,2].max()),'d3':list(d3)}, open('state_place.json','w'))
print('t',o['time'])

