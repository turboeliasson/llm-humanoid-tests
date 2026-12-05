from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe(); base=dict(o['joint_pos']); js=ARM_JOINTS['right']; link='right_hand_C_MC'; off=np.array(PALM_POINT['right']); qref=np.array([base[j] for j in js]); lo=np.array([kin.limits[j][0]+0.16 for j in js]); hi=np.array([kin.limits[j][1]-0.16 for j in js]); cube=np.array([-0.060,-0.150,1.060])
def rv(R):
 a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1));v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]);return v*.5 if a<1e-6 else v*a/(2*np.sin(a))
def err(q,p,R):
 T=kin.fk(q,link);return np.r_[p-(T[:3,3]+T[:3,:3]@off),.20*rv(R@T[:3,:3].T)]
def solve(q,p,R):
 q=dict(q)
 for it in range(100):
  T=kin.fk(q,link);pos=T[:3,3]+T[:3,:3]@off;e=err(q,p,R)
  if np.linalg.norm(e[:3])<.0007 and np.linalg.norm(e[3:])<.001:break
  J=np.zeros((6,7))
  for k,j in enumerate(js):
   qq=dict(q);qq[j]+=1e-4;TT=kin.fk(qq,link);J[:3,k]=(TT[:3,3]+TT[:3,:3]@off-pos)/1e-4;J[3:,k]=.20*rv(TT[:3,:3]@T[:3,:3].T)/1e-4
  pinv=J.T@np.linalg.inv(J@J.T+1e-4*np.eye(6));v=np.array([q[j] for j in js]);pref=qref.copy();pref[0]=-1.2;pref[3]=.9;pref[6]=0
  dq=pinv@e+.025*(np.eye(7)-pinv@J)@(pref-v);dq*=min(1,.16/max(np.max(abs(dq)),1e-8))
  best=q;bn=np.linalg.norm(e)
  for alpha in [1.,.5,.25,.1]:
   qq=dict(q);qq.update(dict(zip(js,np.clip(v+alpha*dq,lo,hi))));n=np.linalg.norm(err(qq,p,R))
   if n<bn:best=qq;bn=n;break
  if best is q:break
  q=best
 e=err(q,p,R);return q,float(np.linalg.norm(e[:3])),float(np.linalg.norm(e[3:])/.20)
Ri=kin.fk(base,link)[:3,:3];d=Ri.T@(np.array(o['bodies']['right_thumb_DP'])-np.array(o['bodies']['right_index_DP']));d/=np.linalg.norm(d);h=off-d*np.dot(off,d);h/=np.linalg.norm(h);B=np.column_stack([d,h,np.cross(d,h)])
valid=[]
for psi in [0.,-.7,-1.4,.7,1.4,3.14159]:
 dw=np.array([np.cos(psi),np.sin(psi),0]);hw=np.array([0.,0.,-1.]);R=np.column_stack([dw,hw,np.cross(dw,hw)])@B.T
 q=dict(base);q.update(dict(zip(js,[-1.2,-.18,0,.9,1.55,0,0])));path=[];ok=True
 for tag,p in [('hover',cube+[0,0,.075]),('grasp',cube),('test',cube+[0,0,.02]),('lift',cube+[0,0,.14])]:
  q,ep,er=solve(q,p,R);v=np.array([q[j] for j in js]);path.append({'stage':tag,'q':v.tolist(),'ep':ep,'er':er,'elbow':kin.position(q,'right_elbow_link',[0,0,0]).tolist()});ok=ok and ep<.002 and er<.025
 score=sum(np.linalg.norm(np.array(s['q'])-qref)**2+4*(s['q'][4]-qref[4])**2+2*(s['q'][1]**2+s['q'][2]**2) for s in path)
 item={'psi':psi,'ok':bool(ok),'score':float(score),'R':R.tolist(),'path':path};print(item)
 if ok:valid.append(item)
print('BEST',min(valid,key=lambda a:a['score']) if valid else 'NONE')
