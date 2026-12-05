from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();base=dict(o['joint_pos']);js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);R=np.array([[.3619387987,-.4870342454,.7948573139],[-.8205154871,.2382513831,.5196064356],[-.4424418577,-.8402583404,-.3133865964]])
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

cube=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);print('STOP_RECHECK_CUBE',cube.tolist())
q=dict(base);q.update(dict(zip(js,[-1.6858707706,.14237215,-1.61226770,.68616734,1.90433732,-.416,-.93561664])));path=[];ok=True
for tag,z in [('hover',1.146),('grasp',1.066),('test',1.086),('lift',1.201)]:
 q,ep,er=solve(q,np.array([-.042,-.152,z]),R);path.append(dict(q));ok=ok and ep<.003 and er<.02
 print('SIDE_PLAN',tag,'q',[float(q[j]) for j in js],'ep',ep,'er',er)
g=dict(path[1]);g.update({'right_index_MCP_FE':.95,'right_index_MCP_AA':.29,'right_index_PIP':.55,'right_index_DIP':.03,'right_thumb_CMC_AA':-.3})
for aa in [.29,.15,0.,-.15]:
 qq=dict(g);qq['right_index_MCP_AA']=aa
 print('INDEX_OPEN_GEOMETRY',aa,kin.position(qq,'right_index_DP',[0,0,0]).tolist())
minclear=10.;mincube=10.
for t in np.linspace(0,1,51):
 qq=dict(base);qq.update({j:float(base[j]+t*(path[0][j]-base[j])) for j in js})
 for f in ['thumb','index','middle','ring','pinky']:
  p=kin.position(qq,'right_'+f+'_DP',[0,0,0])
  if -.22<=p[0]<=.30 and -.44<=p[1]<=.44:minclear=min(minclear,float(p[2]-1.035))
  mincube=min(mincube,float(np.linalg.norm(np.maximum(np.abs(p-cube)-.025,0))))
print('REORIENT_CLEARANCE_M',minclear,'CUBE_DISTANCE_M',mincube,'VALID',bool(ok))
if ok and minclear>.045 and mincube>.025:
 s=robot.move_joints({j:float(path[0][j]) for j in js},2.8,intent='Reorient the curled right hand to the planned sideways pinch hover',expect='The thumb and tucked fingers stay above the cube and table throughout the checked sweep; cube stays on table; waist is unchanged',watch=True)
 print('SIDE_HOVER',s)
 print('PINCH',hand_point(s,'right').tolist())
else:print('NO_MOTION_CLEARANCE_OR_PLAN_CHECK_FAILED')

