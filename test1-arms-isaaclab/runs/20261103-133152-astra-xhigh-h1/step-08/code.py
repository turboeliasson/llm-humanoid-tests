from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();base=dict(o['joint_pos']);js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);R0=kin.fk(base,link)[:3,:3];lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);cube=np.array([-.060,-.150,1.060])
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
openhand={'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':.14,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03,'right_index_MCP_FE':.95,'right_index_MCP_AA':.29,'right_index_PIP':.55,'right_index_DIP':.03,'right_middle_MCP_FE':1.4,'right_ring_MCP_FE':1.4,'right_pinky_MCP_FE':1.4}
q=dict(base);q.update(openhand);path=[];ok=True
stages=[('hover',1.135,0.)]+[('down'+str(i),float(z),0.) for i,z in enumerate(np.linspace(1.135,1.060,5)[1:])]+[('test',1.080,0.)]+[('lift'+str(i),float(z),float(a)) for i,(z,a) in enumerate(zip(np.linspace(1.080,1.195,5)[1:],np.linspace(0.,-.20,5)[1:]))]
for tag,z,a in stages:
 c=np.cos(a);s=np.sin(a);R=np.array([[c,0,s],[0,1,0],[-s,0,c]])@R0;q,ep,er=solve(q,np.array([-.060,-.150,z]),R);path.append(dict(q));ok=ok and ep<.002 and er<.02
 print('PLAN',tag,'q',[float(q[j]) for j in js],'ep',ep,'er',er,'min_margin',float(min(min(q[j]-kin.limits[j][0],kin.limits[j][1]-q[j]) for j in js)))
minclear=10.
for t in np.linspace(0,1,31):
 qq=dict(base);qq.update(openhand);qq.update({j:float(base[j]+t*(path[0][j]-base[j])) for j in js})
 for f in ['thumb','index','middle','ring','pinky']:
  p=kin.position(qq,'right_'+f+'_DP',[0,0,0])
  if -.22<=p[0]<=.30 and -.44<=p[1]<=.44:minclear=min(minclear,float(p[2]-1.035))
print('APPROACH_MIN_FINGERTIP_CLEARANCE_M',minclear,'PLAN_VALID',bool(ok))
print('GRASP_TIPS',{f:kin.position(path[4],'right_'+f+'_DP',[0,0,0]).tolist() for f in ['thumb','index','middle','ring','pinky']})
if ok and minclear>.025:
 s=robot.move_joints(openhand,1.0,intent='Open the thumb-index pinch and tuck the other three fingers while away from the table',expect='Only right fingers move; the cube and arm remain still',watch=True)
 print('FINGER_PREP',s)
 if not s.get('watchdog',{}).get('stopped',False):
  s=robot.move_joints({j:float(path[0][j]) for j in js},2.8,intent='Move the open right pinch to 7.5 cm above the cube along the checked clear approach',expect='The cube stays still; all fingers stay clear of the table and cube; waist and legs stay still',watch=True)
  print('HOVER_OBSERVATION',s)
else:print('NO_MOVEMENT_PLAN_NOT_VALID')
