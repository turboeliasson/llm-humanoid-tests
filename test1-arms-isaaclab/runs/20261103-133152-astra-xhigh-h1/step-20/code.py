from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();base=dict(o['joint_pos']);js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.15 for j in js]);hi=np.array([kin.limits[j][1]-.15 for j in js]);targetp=np.array([-.042,-.152,1.066]);openq=dict(base);openq.update({'right_index_MCP_FE':.95,'right_index_MCP_AA':.29,'right_index_PIP':.55,'right_index_DIP':.03,'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':.14,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03});Rcur=kin.fk(openq,link)[:3,:3];d=Rcur.T@(kin.position(openq,'right_thumb_DP',[0,0,0])-kin.position(openq,'right_index_DP',[0,0,0]));d/=np.linalg.norm(d)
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
pref=np.array([-1.3,-.15,0,1.2,1.45,0,-.5]);valid=[]
for wr in [.3,2.3]:
 q=dict(openq);v=pref.copy();v[4]=wr;q.update(dict(zip(js,v)));target=np.r_[targetp,0,-.08]
 for it in range(150):
  f=feature(q);e=target-f
  if np.linalg.norm(e)<.0005:break
  J=np.zeros((5,7))
  for k,j in enumerate(js):
   qq=dict(q);qq[j]+=1e-4;J[:,k]=(feature(qq)-f)/1e-4
  pinv=J.T@np.linalg.inv(J@J.T+0.00004*np.eye(5));v=np.array([q[j] for j in js]);dq=pinv@e+.003*(np.eye(7)-pinv@J)@(pref-v);dq*=min(1,.1/max(np.max(abs(dq)),1e-8));q.update(dict(zip(js,np.clip(v+dq,lo,hi))))
 R=kin.fk(q,link)[:3,:3];graspseed=dict(q);path=[];ok=True
 for tag,z in [('hover',1.146),('grasp',1.066),('test',1.086),('lift',1.201)]:
  q,ep,er=solve(q,np.array([-.042,-.152,z]),R);path.append({'stage':tag,'q':[float(q[j]) for j in js],'ep':ep,'er':er,'elbow':kin.position(q,'right_elbow_link',[0,0,0]).tolist()});ok=ok and ep<.0035 and er<.02
 print('CANDIDATE',wr,'OK',bool(ok),'R',R.tolist(),'PATH',path)
 if ok:
  g=dict(openq);g.update(dict(zip(js,path[1]['q'])))
  for aa in [.14,0.,-.15,-.30]:
   qq=dict(g);qq['right_thumb_CMC_AA']=aa
   thumb=kin.position(qq,'right_thumb_DP',[0,0,0]);index=kin.position(qq,'right_index_DP',[0,0,0])
   print('OPEN_GEOMETRY',wr,aa,'thumb',thumb.tolist(),'index',index.tolist(),'gap',float(np.linalg.norm(thumb-index)))
  print('GRASP_OTHER_TIPS',{f:kin.position(g,'right_'+f+'_DP',[0,0,0]).tolist() for f in ['middle','ring','pinky']})

