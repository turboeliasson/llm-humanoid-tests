import os, sys
sys.path.insert(0, os.getcwd())
import manip, kin, ctl, plan, cam, numpy as np, json
from robot_sdk import robot
H=manip.load_hands()
side='right'; pre='rh_right_'
fj=[j for j in robot.JOINTS if j.startswith(pre)]
robot.set_gains(kp={j:2*robot.default_kp[j] for j in fj}, kd={j:2*robot.default_kd[j] for j in fj})
o=robot.observe()
qcur={j:o['joint_pos'][j] for j in robot.JOINTS}
qbase=dict(qcur)
qbase.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25,'head_pitch_joint':0.45,'head_yaw_joint':0})
for k in ctl.legj('left_')+ctl.legj('right_'):
    if 'pitch' not in k and 'knee' not in k: qbase[k]=0.0
for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']: qbase[k]=0.0
for k in fj: qbase[k]=0.0
feet={'left_':(np.array([0.0125,0.1044,0.0]),np.eye(3)),'right_':(np.array([0.0118,-0.1038,0.0]),np.eye(3))}
uo=H[side]['open']['u']; co=H[side]['open']['c']
Rg=manip.grasp_R([1,0,0],side,uo)
def solve(p, seed, hand):
    q=dict(seed); q.update(H[side][hand]['q'])
    w=side+'_wrist_yaw_link'; target=np.asarray(p)-Rg@co
    tasks=[('lpos',w,target,1.0),('lrot',w,Rg,0.3),('jnt','waist_yaw_joint',0.0,0.02),('jnt','waist_pitch_joint',0.0,0.03)]
    free=plan.armj(side+'_')+['waist_yaw_joint','waist_pitch_joint']
    q,pel,err=plan.wb(q,feet,0.9815,np.eye(3),(0.012,0.0),tasks,free,iters=3)
    T=kin.fk(q,pel,np.eye(3)); pe=np.linalg.norm(T[w][1]-target)
    return q,pe
def actual_center(o):
    T,_=cam.world_T(o); Rw,pw=T[side+'_wrist_yaw_link']; return pw+Rw@co
cube=np.array([0.399,-0.168,1.025])
C=ctl.Ctl()
def go(o, qa, qb, n, tag):
    def pf(i):
        s=ctl.smooth((i+1)/n); return {k: qa[k]+(qb[k]-qa[k])*s for k in qa}, np.eye(3), 'both'
    return ctl.run(C,o,n,pf,every=max(1,n//2),tag=tag)
# 1: pre-grasp
qA,pe=solve(cube+[0,0,0.12], qbase, 'open'); print('qA err',round(pe,4))
o=go(o,qcur,qA,150,'toA')
o=go(o,qA,qA,25,'holdA')
act=actual_center(o); delta=(cube+[0,0,0.12])-act
print('actual open center',act.round(4),'delta',delta.round(4))
delta=np.clip(delta,-0.04,0.04)
qA2,pe=solve(cube+[0,0,0.12]+delta, qA, 'open')
o=go(o,qA,qA2,50,'toA2')
o=go(o,qA2,qA2,15,'holdA2')
act=actual_center(o); print('after corr actual',act.round(4),'err',((cube+[0,0,0.12])-act).round(4))
delta2=delta+((cube+[0,0,0.12])-act)
# descend
qprev=qA2
for k,dz in enumerate([0.08,0.04,0.015,0.003]):
    qk,pe=solve(cube+[0,0,dz]+delta2, qprev, 'open')
    o=go(o,qprev,qk,40,'down%.3f'%dz); qprev=qk
o=go(o,qprev,qprev,15,'holdB')
act=actual_center(o); print('at grasp actual',act.round(4),'err',(cube+[0,0,0.003]-act).round(4))
print('touch before close', o['touch']['right'])
# close
qC=dict(qprev); qC.update(H[side]['squeeze']['q'])
o=go(o,qprev,qC,50,'close')
o=go(o,qC,qC,20,'holdC')
print('touch after close', o['touch']['right'])
print('fingers', {k.replace(pre,''):round(o['joint_pos'][k],2) for k in fj if 'thumb' in k or 'index' in k or 'middle' in k})
# lift
qL,pe=solve(cube+[0,0,0.10]+delta2, qprev, 'open'); qL.update(H[side]['squeeze']['q'])
o=go(o,qC,qL,90,'lift')
o=go(o,qL,qL,20,'holdL')
print('touch after lift', o['touch']['right'])
res,n=manip.detect_cube(show=True)
print('cube after lift', res)
json.dump({'qL':qL,'delta2':list(delta2)}, open('state_grasp.json','w'))
print('t',o['time'])

