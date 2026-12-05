from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();print('CONTACT_STATE',{'cube_mean':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0).tolist(),'pinch':hand_point(o,'right').tolist(),'fingers':{j:o['joint_pos'][j] for f in ['thumb','index','middle','ring','pinky'] for j in HAND_JOINTS['right'][f]}})
hold={j:float(o['joint_pos'][j]) for f in ['thumb','index','middle','ring','pinky'] for j in HAND_JOINTS['right'][f]};hold.update({j:float(o['joint_pos'][j]) for j in ARM_JOINTS['right']})
s=robot.move_joints(hold,.6,intent='Remove finger and arm preload by matching targets to the measured position',expect='Finger forces relax without a deliberate sweep; cube may settle slightly on the table; no large displacement',watch=True)
print('UNLOAD',{'watch':s.get('watchdog',{}),'pinch':hand_point(s,'right').tolist(),'cube':s['perceived_objects']})
if not s.get('watchdog',{}).get('stopped',False):
 js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);R=kin.fk(s['joint_pos'],link)[:3,:3]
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

if not s.get('watchdog',{}).get('stopped',False):
 q,ep,er=solve(s['joint_pos'],hand_point(s,'right')+[0,0,.08],R);print('CLEARANCE_LIFT_PLAN',ep,er,[float(q[j]) for j in js])
 if ep<.003 and er<.02:
  s=robot.move_joints({j:float(q[j]) for j in js},1.5,intent='Lift the unloaded hand vertically away from the table and cube',expect='Fingers hold their unloaded positions; the hand rises clear and the cube remains on the table; stop for renewed dragging or abnormal resistance',watch=True)
  print('CLEARANCE_LIFT',{'watch':s.get('watchdog',{}),'pinch':hand_point(s,'right').tolist(),'cube_mean':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0).tolist(),'tracking':s['arm_tracking_error_max_rad']})

