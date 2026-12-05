import os, sys
sys.path.insert(0, os.getcwd())
import kin, plan, ctl, cam, numpy as np, json
from robot_sdk import robot
o=robot.observe()
qp={j:o['joint_pos'][j] for j in robot.JOINTS}
qp.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25,'head_pitch_joint':0.45})
for k in ctl.legj('left_')+ctl.legj('right_'):
    if 'pitch' not in k and 'knee' not in k: qp[k]=0.0
for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint','head_yaw_joint']: qp[k]=0.0
C=ctl.Ctl()
hy, hp = 1.2, 0.55
def plan1(i):
    s=ctl.smooth(i/50); q=dict(qp); q['head_yaw_joint']=hy*s; q['head_pitch_joint']=0.45+(hp-0.45)*s; return q,np.eye(3),'both'
o=ctl.run(C,o,70,plan1,every=35,tag='look')
c=robot.camera(); rgb=c['rgb']; dep=c['depth_m']
np.save('rgb_bin.npy',rgb); np.save('dep_bin.npy',dep)
robot.show(rgb,'bin')
r,g,b=[rgb[:,:,i].astype(int) for i in range(3)]
mask=(b>100)&(b-r>50)&(b-g>30)
print('blue px', mask.sum())
T,_=cam.world_T(o); Rc,pc=cam.cam_pose(T)
if mask.sum():
    vs,us=np.nonzero(mask)
    sel=np.arange(len(us))[::max(1,len(us)//4000)]
    P=np.array([cam.pix2world(us[i],vs[i],dep[vs[i],us[i]],Rc,pc) for i in sel])
    print('blue world min', P.min(0).round(3), 'max', P.max(0).round(3))
    for zlo in [0.78,0.85,0.9,0.95,1.0]:
        m=P[:,2]>zlo; print(' z>',zlo, m.sum(), P[m].min(0).round(3) if m.sum() else '', P[m].max(0).round(3) if m.sum() else '')
    np.save('bin_pts.npy',P)
# bring head back
def plan2(i):
    s=ctl.smooth(i/50); q=dict(qp); q['head_yaw_joint']=hy*(1-s); q['head_pitch_joint']=hp+(0.45-hp)*s; return q,np.eye(3),'both'
o=ctl.run(C,o,60,plan2,every=30,tag='back')
print('t',o['time'])

