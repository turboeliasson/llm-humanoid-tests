from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();base=dict(o['joint_pos']);js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);R=kin.fk(base,link)[:3,:3];lo=np.array([kin.limits[j][0]+.155 for j in js]);hi=np.array([kin.limits[j][1]-.155 for j in js]);cube=np.array([-.060,-.150,1.060])
def rv(R):
 a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1));v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]);return v*.5 if a<1e-6 else v*a/(2*np.sin(a))
def solve(q,p):
 q=dict(q)
 for it in range(90):
  T=kin.fk(q,link);pos=T[:3,3]+T[:3,:3]@off;e=np.r_[p-pos,.20*rv(R@T[:3,:3].T)]
  if np.linalg.norm(e[:3])<.0003 and np.linalg.norm(e[3:])<.0005:break
  J=np.zeros((6,7))
  for k,j in enumerate(js):
   qq=dict(q);qq[j]+=1e-4;TT=kin.fk(qq,link);J[:3,k]=(TT[:3,3]+TT[:3,:3]@off-pos)/1e-4;J[3:,k]=.20*rv(TT[:3,:3]@T[:3,:3].T)/1e-4
  dq=J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6),e);dq*=min(1,.12/max(np.max(abs(dq)),1e-8));q.update(dict(zip(js,np.clip(np.array([q[j] for j in js])+dq,lo,hi))))
 T=kin.fk(q,link);return q,np.linalg.norm(p-(T[:3,3]+T[:3,:3]@off)),np.linalg.norm(rv(R@T[:3,:3].T))
q=dict(base);path=[]
for tag,p in [('hover',cube+[0,0,.075]),('grasp',cube),('test',cube+[0,0,.02]),('lift',cube+[0,0,.13])]:
 q,ep,er=solve(q,p);path.append(dict(q));print('PLAN',tag,'Q',[q[j] for j in js],'ERRORS',float(ep),float(er),'MARGIN',float(min(min(q[j]-kin.limits[j][0],kin.limits[j][1]-q[j]) for j in js)))
print('R',R.tolist())
grasp=path[1]
for f in ['middle','ring','pinky']:
 print('FINGER_LIMITS',f,{j:kin.limits[j] for j in HAND_JOINTS['right'][f]})
 for flex in [base['right_'+f+'_MCP_FE'],1.,1.5,2.]:
  qq=dict(grasp);j='right_'+f+'_MCP_FE';qq[j]=min(kin.limits[j][1]-.05,flex)
  print('FINGER_GEOMETRY',f,float(qq[j]),kin.position(qq,'right_'+f+'_DP',[0,0,0]).tolist())
print('GRASP_TIPS',{f:kin.position(grasp,'right_'+f+'_DP',[0,0,0]).tolist() for f in ['thumb','index','middle','ring','pinky']})
print('ASSESSMENT',jev.ask({'observation':o,'planned_grasp_pinch_m':cube.tolist(),'planned_grasp_joint_pos':grasp,'planned_grasp_fingertips_m':{f:kin.position(grasp,'right_'+f+'_DP',[0,0,0]).tolist() for f in ['thumb','index','middle','ring','pinky']},'table_top_z_m':1.035}, [('choice','Which issue must be fixed before descending with this grasp geometry?',{'table':'The non-pinching fingers risk hitting the table','pinch':'The thumb-index orientation prevents the grasp','neither':'The grasp geometry appears viable','both':'Both finger-table clearance and thumb-index orientation are problematic'})]))
