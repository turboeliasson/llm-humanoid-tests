from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);R=np.array([[.3619387987,-.4870342454,.7948573139],[-.8205154871,.2382513831,.5196064356],[-.4424418577,-.8402583404,-.3133865964]])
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

baseline=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);q=dict(o['joint_pos']);path=[];ok=True
for z in [1.126,1.106,1.086,1.066]:
 q,ep,er=solve(q,np.array([-.042,-.152,z]),R);path.append(dict(q));ok=ok and ep<.002 and er<.02
print('SIDE_DESCENT_PLAN_VALID',bool(ok),'BASELINE_CUBE',baseline.tolist())
if ok:
 for i,qq in enumerate(path):
  s=robot.move_joints({j:float(qq[j]) for j in js},.8,intent='Descend with the thumb and index widely separated on opposite horizontal sides of the cube',expect='The cube remains table-supported near (-0.038,-0.152,1.060) m; fingers pass beside it with no sustained pushing or contact with the table; small isolated vision differences are normal',watch=True)
  avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0)
  print('SIDE_DESCENT',i,'pinch',hand_point(s,'right').tolist(),'cube_mean',avg.tolist(),'watch',s.get('watchdog',{}),'tracking',s['arm_tracking_error_max_rad'])
  if s.get('watchdog',{}).get('stopped',False) or np.linalg.norm(avg[:2]-baseline[:2])>.008:print('STOP_FOR_RECHECK');break
 print('LAST_COMMAND',[float(qq[j]) for j in js])
 print('FINGER_POSITIONS',{f:s['bodies']['right_'+f+'_DP'] for f in ['thumb','index']})
 print('FINGER_JOINTS',{j:s['joint_pos'][j] for f in ['thumb','index'] for j in HAND_JOINTS['right'][f]})
 print('PINCH_ERROR_M',(hand_point(s,'right')-avg).tolist())

