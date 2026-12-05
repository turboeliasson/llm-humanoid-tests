from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();base=dict(o['joint_pos']);js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);cube=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);cube[2]=1.060;print('CUBE',cube.tolist(),'INDEX_ACTUAL',{j:base[j] for j in HAND_JOINTS['right']['index']})
openq=dict(base);openq.update({'right_index_MCP_FE':.95,'right_index_MCP_AA':.29,'right_index_PIP':.55,'right_index_DIP':.03,'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':.14,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03});Rcur=kin.fk(openq,link)[:3,:3];d=Rcur.T@(kin.position(openq,'right_thumb_DP',[0,0,0])-kin.position(openq,'right_index_DP',[0,0,0]));d/=np.linalg.norm(d)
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

def feature(q):
 T=kin.fk(q,link);u=T[:3,:3]@off;return np.r_[T[:3,3]+u,.1*(T[:3,:3]@d)[2],u[2]]
q=dict(openq);q['waist_yaw_joint']=.30;target=np.r_[cube+[0,0,.006],0,-.115]
for it in range(160):
 f=feature(q);e=target-f
 if np.linalg.norm(e)<.0005:break
 J=np.zeros((5,7))
 for k,j in enumerate(js):
  qq=dict(q);qq[j]+=1e-4;J[:,k]=(feature(qq)-f)/1e-4
 dq=J.T@np.linalg.solve(J@J.T+.00004*np.eye(5),e);dq*=min(1,.10/max(np.max(abs(dq)),1e-8));q.update(dict(zip(js,np.clip(np.array([q[j] for j in js])+dq,lo,hi))))
R=kin.fk(q,link)[:3,:3];print('VERTICAL_FEATURE_ERROR',(target-feature(q)).tolist(),'R',R.tolist());path=[];ok=True
for tag,z in [('hover',1.146),('grasp',1.066),('test',1.086),('lift',1.201)]:
 q,ep,er=solve(q,np.array([cube[0],cube[1],z]),R);path.append(dict(q));ok=ok and ep<.003 and er<.02;print('VERTICAL_PLAN',tag,'q',[float(q[j]) for j in js],'ep',ep,'er',er)
print('NEW_PLAN_VALID',bool(ok))
hover=dict(zip(js,[-1.6932306235,.1420360707,-1.6340048971,.6869671640,1.8860795294,-.4159999156,-.9383507643]))
s=robot.move_joints(hover,1.0,intent='Complete the upward retreat after checking that the prior five-millimetre report was within vision scatter',expect='Cube remains on the tabletop; initial smooth motion and torso settling may produce little measured hand motion, then hand clears upward; stop for actual contact or sustained cube displacement',watch=True)
print('RETREAT_RESULT',{'pinch':hand_point(s,'right').tolist(),'watch':s.get('watchdog',{}),'cube_mean':np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(7)],axis=0).tolist()})

