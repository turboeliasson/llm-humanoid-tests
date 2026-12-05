from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();cube=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);print('STOP_REVIEW',{'cube_mean_m':cube.tolist(),'pinch_m':hand_point(o,'right').tolist(),'cause':'Cube moved during index opening, so re-centre before closing.'})
js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);R=np.array([[.3619387987,-.4870342454,.7948573139],[-.8205154871,.2382513831,.5196064356],[-.4424418577,-.8402583404,-.3133865964]])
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

desired=np.array([cube[0]-.005,cube[1],cube[2]+.003]);comp=np.array([.002,0,.005]);q=dict(o['joint_pos']);path=[];ok=True
for tag,p in [('grasp',desired+comp),('test',desired+comp+[0,0,.020]),('lift',np.array([desired[0],desired[1],1.201])+comp)]:
 q,ep,er=solve(q,p,R);path.append(dict(q));ok=ok and ep<.003 and er<.02;print('RECENTRE_PLAN',tag,'target',p.tolist(),'ep',ep,'er',er)
if ok:
 s=robot.move_joints({j:float(path[0][j]) for j in js},1.2,intent='Re-centre the open horizontal pinch within five millimetres of the displaced cube centre',expect='Only a small alignment change occurs; the cube stays table-supported and is not pushed farther away; stop for sustained motion of the cube or abnormal resistance',watch=True)
 avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0);print('ALIGNED',{'pinch':hand_point(s,'right').tolist(),'cube_mean':avg.tolist(),'watch':s.get('watchdog',{}),'tracking':s['arm_tracking_error_max_rad']})
 if not s.get('watchdog',{}).get('stopped',False) and np.linalg.norm(hand_point(s,'right')-avg)<.013:
  close={'right_thumb_CMC_FE':1.87,'right_thumb_CMC_AA':.27,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':0.,'right_thumb_IP':.03,'right_index_MCP_FE':.95,'right_index_MCP_AA':.29,'right_index_PIP':.55,'right_index_DIP':.03}
  s=robot.move_joints(close,1.2,intent='Close thumb and index pads firmly around the cube at its middle',expect='The cube is captured between the opposing pads, with only small settling between them; cube stays on the table and the tucked fingers remain clear',watch=True)
  avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0);print('GRASP_RESULT',{'pinch':hand_point(s,'right').tolist(),'cube_mean':avg.tolist(),'watch':s.get('watchdog',{}),'tracking':s['arm_tracking_error_max_rad'],'fingers':{j:s['joint_pos'][j] for f in ['thumb','index'] for j in HAND_JOINTS['right'][f]}})
 print('ARM_COMMAND',[float(path[0][j]) for j in js])
else:print('NO_MOTION_REACH_CHECK_FAILED')

