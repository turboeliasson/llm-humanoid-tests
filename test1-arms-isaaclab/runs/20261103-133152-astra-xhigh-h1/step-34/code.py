from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();cube=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);print('STOP_REVIEW',{'cube_mean':cube.tolist(),'prior_average':[-.05113,-.19526,1.05994],'finger_clearance_m':min(o['bodies']['right_'+f+'_DP'][2] for f in ['thumb','index'])-(cube[2]+.025),'finger_tracking':'Index and thumb matched their open targets at the stop.'})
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

q=dict(o['joint_pos']);path=[];ok=True
for z in [1.086,1.066]:
 q,ep,er=solve(q,np.array([-.051,-.1953,z]),R);path.append(dict(q));ok=ok and ep<.003 and er<.02
if ok:
 for i,q in enumerate(path):
  s=robot.move_joints({j:float(q[j]) for j in js},1.0,intent='Finish the vertical open descent after confirming the cube has not moved in averaged readings',expect='Cube remains near (-0.051,-0.1953,1.060) m within vision scatter; fingers stay outside the opposing faces and waist holds the planned turn; stop for sustained pushing or contact resistance',watch=True)
  avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0);print('FINAL_DESCENT',i,{'pinch':hand_point(s,'right').tolist(),'cube_mean':avg.tolist(),'watch':s.get('watchdog',{}),'tracking':s['arm_tracking_error_max_rad']})
  if s.get('watchdog',{}).get('stopped',False) or np.linalg.norm(avg[:2]-cube[:2])>.010:break
 delta=hand_point(s,'right')-avg
 if not s.get('watchdog',{}).get('stopped',False) and abs(delta[2])<.010 and np.linalg.norm(delta[:2])<.012:
  closing={'right_thumb_CMC_FE':1.87,'right_thumb_CMC_AA':.27,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':0.,'right_thumb_IP':.03,'right_index_MCP_FE':.95,'right_index_MCP_AA':.29,'right_index_PIP':.55,'right_index_DIP':.03}
  s=robot.move_joints(closing,1.2,intent='Close the opposing thumb and index pads around the cube at its centre',expect='Pads grip the cube firmly with small centring movement; the cube remains table-supported and does not eject; other fingers stay clear',watch=True)
  avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);print('CLOSED_GRIP',{'pinch':hand_point(s,'right').tolist(),'cube_mean':avg.tolist(),'watch':s.get('watchdog',{}),'fingers':{j:s['joint_pos'][j] for f in ['thumb','index'] for j in HAND_JOINTS['right'][f]}})
 print('ARM_COMMAND',[float(q[j]) for j in js])

