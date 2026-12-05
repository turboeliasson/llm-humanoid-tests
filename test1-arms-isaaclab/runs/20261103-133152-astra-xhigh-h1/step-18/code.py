from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();base=dict(o['joint_pos']);js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js])
cube=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);cube[2]=1.060;print('CUBE_MEAN',cube.tolist())
openq=dict(base);openq.update({'right_index_MCP_FE':.95,'right_index_MCP_AA':.29,'right_index_PIP':.55,'right_index_DIP':.03,'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':.14,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03})
Rcur=kin.fk(openq,link)[:3,:3];d=Rcur.T@(kin.position(openq,'right_thumb_DP',[0,0,0])-kin.position(openq,'right_index_DP',[0,0,0]));d/=np.linalg.norm(d)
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
 T=kin.fk(q,link);u=T[:3,:3]@off;return np.r_[T[:3,3]+u,.10*(T[:3,:3]@d)[2],u[2]]
pref=np.array([-1.2,-.15,0,1.0,1.45,0,-.5]);valid=[]
for wr in [.3,1.4,2.3]:
 for hz in [-.025,-.060]:
  q=dict(openq);v=pref.copy();v[4]=wr;q.update(dict(zip(js,v)));target=np.r_[cube+[0,0,.006],0,hz]
  for it in range(130):
   f=feature(q);e=target-f
   if np.linalg.norm(e)<.0007:break
   J=np.zeros((5,7))
   for k,j in enumerate(js):
    qq=dict(q);qq[j]+=1e-4;J[:,k]=(feature(qq)-f)/1e-4
   pinv=J.T@np.linalg.inv(J@J.T+0.00004*np.eye(5));v=np.array([q[j] for j in js]);dq=pinv@e+.015*(np.eye(7)-pinv@J)@(pref-v);dq*=min(1,.12/max(np.max(abs(dq)),1e-8));q.update(dict(zip(js,np.clip(v+dq,lo,hi))))
  error=np.linalg.norm(target-feature(q));R=kin.fk(q,link)[:3,:3]
  print('PARTIAL',wr,hz,'error',float(error),'q',[float(q[j]) for j in js],'pinch_axis',(R@d).tolist())
  if error>.002:continue
  path=[];ok=True
  for tag,z in [('hover',1.145),('grasp',1.066),('test',1.086),('lift',1.201)]:
   qq,ep,er=solve(q,np.array([cube[0],cube[1],z]),R);path.append({'stage':tag,'q':[float(qq[j]) for j in js],'ep':ep,'er':er});q=qq;ok=ok and ep<.002 and er<.02
  print('FULL_POSE_CHECK',bool(ok),[(x['stage'],round(x['ep'],4),round(x['er'],3)) for x in path])
  if ok:
   score=sum((x['q'][4]-1.5582)**2+2*(x['q'][1]**2+x['q'][2]**2) for x in path)
   item={'score':score,'R':R.tolist(),'path':path};valid.append(item);print('VALID_PLAN',item)
print('BEST',min(valid,key=lambda a:a['score']) if valid else 'NONE')

