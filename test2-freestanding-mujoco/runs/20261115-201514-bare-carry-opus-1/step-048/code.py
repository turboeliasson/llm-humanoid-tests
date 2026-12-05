import os, sys
sys.path.insert(0, os.getcwd())
import task, walk, ctl, kin, cam, manip, numpy as np, json
from robot_sdk import robot
o=robot.observe()
S=task.load_session(o,pelz=1.0); S.every=0; S.fyaw={'left_':0.0,'right_':0.0}; S.copservo=None; S.C.ref=None; S.plan_upper=None
# keep current commanded upper body (measured is fine for arms; set fingers relaxed)
S._lastcom=walk.mid(S)+np.array([0,0.03])
tc=json.load(open('throwcfg.json'))
o,ok=S.run(o,10,lambda k:S._lastcom,tag='',rlim=0.2)
# confirm cube in bin before moving head
c=robot.camera(); rgb=c['rgb']; dep=c['depth_m']
T,off=cam.world_T(o); Rc,pc=cam.cam_pose(T)
r,g,b=[rgb[:,:,k].astype(int) for k in range(3)]; mask=(r>120)&(r-g>50)&(g-b>10)&(r-b>90)
inbin=False
if mask.sum()>20:
    vs,us=np.nonzero(mask); P=np.array([cam.pix2world(u,v,dep[v,u],Rc,pc) for u,v in zip(us,vs)]); m=P.mean(0)
    inbin = (-0.2<m[0]<0.2) and (1.1<m[1]<1.5) and (0.78<m[2]<0.95)
    print('cube mean',m.round(3),'in bin',inbin)
# lower arm along side arc, then to rest, remove lean, centre COM
o,ok=task.move_upper(S,o,{'left_shoulder_roll_joint':0.45,'left_shoulder_pitch_joint':tc['p'],'left_elbow_joint':tc['e']},150,every=0)
rest={'left_shoulder_pitch_joint':0.35,'left_shoulder_roll_joint':0.18,'left_shoulder_yaw_joint':0.0,'left_elbow_joint':0.87,'left_wrist_roll_joint':0.0,'left_wrist_pitch_joint':0.0,'left_wrist_yaw_joint':0.0,
      'waist_roll_joint':0.0,'waist_yaw_joint':0.0,'waist_pitch_joint':0.0,'head_yaw_joint':0.0,'head_pitch_joint':0.0}
rest.update({k:0.0 for k in robot.JOINTS if k.startswith('lh_')})
o,ok=task.move_upper(S,o,rest,150,every=0)
o,ok=walk.shift_to(S,o,walk.mid(S),n=100,tag='centre',rlim=0.1)
o,ok=S.run(o,150,lambda k:S._lastcom,tag='',rlim=0.1)
standing = o['foot']['left']['force_N']>200 and o['foot']['right']['force_N']>200 and abs(o['imu']['roll'])<0.05 and abs(o['imu']['pitch'])<0.08
print('final F',o['foot']['left']['force_N'],o['foot']['right']['force_N'],'roll',round(o['imu']['roll'],4),'pitch',round(o['imu']['pitch'],4),'odom',o['odometry'],'standing',standing,'t',o['time'])
if standing and inbin:
    print('TASK_COMPLETE')

