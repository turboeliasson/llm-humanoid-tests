from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();cube=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);print('HOVER_STOP_REVIEW',{'cube_mean':cube.tolist(),'prior_rest_position':[-.049,-.1955,1.06],'reported_shift_mm':6,'lowest_fingertip_clearance_mm':125})
hover=dict(zip(ARM_JOINTS['right'],[-1.9558162266,-.2981357322,-2.2725529085,.4878342313,1.9512341177,-.4159999156,-.3709655732]));hover['waist_yaw_joint']=.30
s=robot.move_joints(hover,2.0,intent='Complete the checked free-space move to the vertical grasp hover',expect='The hand stays at least 7 cm clear of the cube during the sweep; cube is resting and noisy measurements of a few millimetres are expected; waist turns smoothly to 0.30 radians and stops',watch=True)
print('HOVER',{'watch':s.get('watchdog',{}),'pinch':hand_point(s,'right').tolist()})
opening={'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':-.20,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03,'right_index_MCP_FE':.65,'right_index_MCP_AA':.29,'right_index_PIP':.35,'right_index_DIP':.03}
if not s.get('watchdog',{}).get('stopped',False):
 s=robot.move_joints(opening,1.0,intent='Open the thumb-index pads above the cube for vertical descent',expect='Only the fingers open in free space; no contact with the cube or tabletop',watch=True)
 print('OPEN',s.get('watchdog',{}))
js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);R=np.array([[-0.3721619880216387,-0.1973911135889241,0.9069357357655524],[-0.5708871609175192,0.8191175834295986,-0.05598629719002049],[-0.7318356785983725,-0.5385938066927811,-0.4175323484458286]])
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
 q=dict(s['joint_pos']);path=[];ok=True
 for z in [1.126,1.106,1.086,1.066]:
  q,ep,er=solve(q,np.array([-.051,-.1953,z]),R);path.append(dict(q));ok=ok and ep<.003 and er<.02
 print('DESCENT_VALID',bool(ok))
 if ok:
  for i,q in enumerate(path):
   s=robot.move_joints({j:float(q[j]) for j in js},.75,intent='Lower the widely open pads vertically beside the cube to its centre height',expect='The cube stays table-supported; wide pads pass outside its front and back faces; tucked fingers stay above it; stop for pushing, tilting, or table contact',watch=True)
   avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0);print('DOWN',i,'PINCH',hand_point(s,'right').tolist(),'CUBE',avg.tolist(),'WATCH',s.get('watchdog',{}),'TRACKING',s['arm_tracking_error_max_rad'])
   if s.get('watchdog',{}).get('stopped',False) or np.linalg.norm(avg[:2]-np.array([-.051,-.1953]))>.010:break
  print('LAST_ARM_COMMAND',[float(q[j]) for j in js])
  print('FINGER_JOINTS',{j:s['joint_pos'][j] for f in ['thumb','index'] for j in HAND_JOINTS['right'][f]})

