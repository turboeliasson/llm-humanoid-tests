import os, sys
sys.path.insert(0, os.getcwd())
s=open('kin.py').read()
if "'jnt'" not in s:
    s=s.replace("            elif kind=='com':", "            elif kind=='jnt': r.append(np.array([w*(tgt-qq[name])]))\n            elif kind=='com':")
    open('kin.py','w').write(s)
code = r'''
def pinch_frame_R(d, side='left', gapkey='0.045'):
    """world rotation of wrist_yaw link so that pinch opposition axis (thumb->fingers) = d (horizontal), dorsal side up"""
    import json
    u = PINCH[side]['u']; zc=np.array([0,0,1.0])
    e1=u/np.linalg.norm(u); e3=zc-(zc@e1)*e1; e3/=np.linalg.norm(e3); e2=np.cross(e3,e1)
    if side=='right': e2=-e2; e3=np.cross(e1,e2)
    d=np.asarray(d,float); d/=np.linalg.norm(d); up=np.array([0,0,1.0]); w3=np.cross(d,up)
    W=np.column_stack([d,up,w3]); E=np.column_stack([e1,e2,e3])
    return W@E.T
PINCH={}
def _init_pinch():
    import json
    g=json.load(open('grasp.json'))
    TH=['thumb_CMC_FE','thumb_CMC_AA','thumb_MCP_FE','thumb_MCP_AA','thumb_IP']
    FG=lambda f: [f+'_MCP_FE',f+'_PIP',f+'_DIP']
    names=TH+FG('index')+FG('middle')
    for side,pre in [('left','lh_left_'),('right','rh_right_')]:
        out={}
        for key in ['0.075','0.045']:
            q={j:0.0 for j in robot.JOINTS}
            for j,v in zip(names,g[key]): q[pre+j]=v
            T=kin.fk(q); Rw,pw=T[side+'_wrist_yaw_link']
            pt=Rw.T@(kin.point(T,side+'_thumb_tip')-pw); pf=Rw.T@((kin.point(T,side+'_index_tip')+kin.point(T,side+'_middle_tip'))/2-pw)
            out[key]={'q':{pre+j:v for j,v in zip(names,g[key])},'c':(pt+pf)/2,'u':pf-pt}
        PINCH[side]=dict(out['0.045']); PINCH[side]['open']=out['0.075']; PINCH[side]['closed']=out['0.045']
_init_pinch()
'''
open('plan.py','a').write(code)
import importlib, kin, plan, ctl, numpy as np, json
from robot_sdk import robot
for s in ['left','right']:
    print(s, 'c open', plan.PINCH[s]['open']['c'].round(3), 'u open', plan.PINCH[s]['open']['u'].round(3), 'c closed', plan.PINCH[s]['closed']['c'].round(3), 'u', plan.PINCH[s]['closed']['u'].round(3))
o=robot.observe()
q0={j:o['joint_pos'][j] for j in robot.JOINTS}
q0.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25,'head_pitch_joint':0.45})
for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint','head_yaw_joint']: q0[k]=0.0
feet={'left_':(np.array([0.0125,0.1044,0.0]),np.eye(3)),'right_':(np.array([0.0118,-0.1038,0.0]),np.eye(3))}
cube=np.array([0.40,-0.169,1.025])
for side in ['left','right']:
    q0.update(plan.PINCH[side]['open']['q'])
    for dname,d in [('x',[1,0,0]),('-y',[0,-1,0]),('y',[0,1,0])]:
        Rh=plan.pinch_frame_R(d, side)
        c=plan.PINCH[side]['open']['c']
        for dz in [0.0,0.10]:
            target=cube+np.array([0,0,dz+0.005])-Rh@c
            reg=[('jnt','waist_yaw_joint',0.0,0.05),('jnt','waist_pitch_joint',0.0,0.05),('jnt',side+'_elbow_joint',1.0,0.02)]
            tasks=[('lpos',side+'_wrist_yaw_link',target,1.0),('lrot',side+'_wrist_yaw_link',Rh,0.3)]+reg
            free=plan.armj(side+'_')+['waist_yaw_joint','waist_pitch_joint']
            q,pel,err=plan.wb(q0,feet,0.96+0.0215,np.eye(3),[-0.0,0.0],tasks,free)
            T=kin.fk(q,pel,np.eye(3)); pe=np.linalg.norm(T[side+'_wrist_yaw_link'][1]-target); re=np.linalg.norm(kin.rot_err(T[side+'_wrist_yaw_link'][0],Rh))
            print(side,dname,'dz',dz,'poserr',round(pe,4),'roterr',round(re,3),'pel',pel.round(3),{k.replace(side+'_',''):round(q[k],2) for k in free})

