from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe(); base=dict(o['joint_pos']);js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.155 for j in js]);hi=np.array([kin.limits[j][1]-.155 for j in js]);cube=np.array([-.060,-.150,1.060]);R0=kin.fk(base,link)[:3,:3]
def rv(R):
 a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1));v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]);return v*.5 if a<1e-6 else v*a/(2*np.sin(a))
def solve(q,p,R):
 q=dict(q)
 for it in range(70):
  T=kin.fk(q,link);pos=T[:3,3]+T[:3,:3]@off;e=np.r_[p-pos,.20*rv(R@T[:3,:3].T)]
  if np.linalg.norm(e[:3])<.0005 and np.linalg.norm(e[3:])<.0006:break
  J=np.zeros((6,7))
  for k,j in enumerate(js):
   qq=dict(q);qq[j]+=1e-4;TT=kin.fk(qq,link);J[:3,k]=(TT[:3,3]+TT[:3,:3]@off-pos)/1e-4;J[3:,k]=.20*rv(TT[:3,:3]@T[:3,:3].T)/1e-4
  dq=J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6),e);dq*=min(1,.12/max(np.max(abs(dq)),1e-8));q.update(dict(zip(js,np.clip(np.array([q[j] for j in js])+dq,lo,hi))))
 T=kin.fk(q,link);return q,float(np.linalg.norm(p-(T[:3,3]+T[:3,:3]@off))),float(np.linalg.norm(rv(R@T[:3,:3].T)))
valid=[]
for waist in [base['waist_pitch_joint'],.45,.55]:
 for label,R in [('initial',R0),('downward',np.diag([1.,-1.,-1.]))]:
  q=dict(base);q['waist_pitch_joint']=waist;path=[];ok=True
  for tag,p in [('start',np.array([-.30,-.20,1.155])),('hover',cube+[0,0,.075]),('grasp',cube),('test',cube+[0,0,.020]),('lift',np.array([-.060,-.150,1.190]))]:
   q,ep,er=solve(q,p,R);v=np.array([q[j] for j in js]);path.append({'stage':tag,'q':v.tolist(),'ep':ep,'er':er,'elbow_z':float(kin.position(q,'right_elbow_link',[0,0,0])[2])});ok=ok and ep<.002 and er<.02
  print('CHECK',waist,label,bool(ok),[(x['stage'],round(x['ep'],4),round(x['er'],3)) for x in path])
  if ok:
   item={'waist':waist,'label':label,'R':R.tolist(),'path':path};valid.append(item);print('VALID_PLAN',item)
print('VALID_COUNT',len(valid))
