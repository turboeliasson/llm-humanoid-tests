from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();print('STOP_REVIEW',{'cube_mean_m':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0).tolist(),'previous_single_frame_change_mm':7,'previous_hand_motion_mm':1,'waist_returned_forward_rad':.0078})
js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);R=kin.fk(o['joint_pos'],link)[:3,:3]
def rv(R):
 a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1));v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]);return v*.5 if a<1e-6 else v*a/(2*np.sin(a))
def solve(q,p,R):
 q=dict(q)
 for it in range(90):
  T=kin.fk(q,link);pos=T[:3,3]+T[:3,:3]@off;e=np.r_[p-pos,.20*rv(R@T[:3,:3].T)]
  if np.linalg.norm(e[:3])<.0003 and np.linalg.norm(e[3:])<.0005:break
  J=np.zeros((6,7))
  for k,j in enumerate(js):
   qq=dict(q);qq[j]+=1e-4;TT=kin.fk(qq,link);J[:3,k]=(TT[:3,3]+TT[:3,:3]@off-pos)/1e-4;J[3:,k]=.20*rv(TT[:3,:3]@T[:3,:3].T)/1e-4
  dq=J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6),e);dq*=min(1,.12/max(np.max(abs(dq)),1e-8));q.update(dict(zip(js,np.clip(np.array([q[j] for j in js])+dq,lo,hi))))
 T=kin.fk(q,link);return q,float(np.linalg.norm(p-(T[:3,3]+T[:3,:3]@off))),float(np.linalg.norm(rv(R@T[:3,:3].T)))

target=hand_point(o,'right')+np.array([0,0,.060]);q,ep,er=solve(o['joint_pos'],target,R);print('RETREAT_PLAN',target.tolist(),ep,er)
if ep<.002 and er<.02:
 s=robot.move_joints({j:float(q[j]) for j in js},1.5,intent='Raise the open pinch by six centimetres to release contact and return to free space',expect='The smooth start may show little hand motion as the deflected torso settles; fingers then move upward and release the cube; cube remains table-supported within measured vision noise, with no sustained lateral push',watch=True)
 print('RETREAT',s)
 print('PINCH',hand_point(s,'right').tolist())

