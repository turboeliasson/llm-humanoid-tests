from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js])
R0=np.array([[.7424686715,.0210277668,.6695507291],[.1730803493,-.9715905547,-.1614160730],[.6471349321,.2357324390,-.7250150545]])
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

cube=np.array([-.0604,-.1505,1.060]);bias=np.array([.00205664,.00018099,.00522008]);start=hand_point(o,'right');q=dict(o['joint_pos']);path=[];ok=True
for t in np.linspace(0,1,5)[1:]:
 p=(1-t)*start+t*cube;q,ep,er=solve(q,p+bias,R0);path.append(dict(q));ok=ok and ep<.002 and er<.02
print('DESCENT_CHECK',bool(ok))
if ok:
 for i,qq in enumerate(path):
  s=robot.move_joints({j:float(qq[j]) for j in js},.75,intent='Lower the open pinch vertically to the middle of the cube after checking the previous stop',expect='Cube remains at x=-0.0604 m, y=-0.1505 m within noisy vision readings; isolated differences near 6-8 mm can be noise; stop for sustained displacement above 10 mm, table contact, or unexpected resistance; non-pinching fingers stay tucked',watch=True)
  samples=[robot.observe() for _ in range(5)];seen=np.mean([v['perceived_objects']['orange_cube']['position'] for v in samples],axis=0)
  print('DESCENT',i,'pinch',hand_point(s,'right').tolist(),'cube_mean',seen.tolist(),'tracking',s['arm_tracking_error_max_rad'],'watchdog',s.get('watchdog',{}))
  if s.get('watchdog',{}).get('stopped',False) or np.linalg.norm(seen[:2]-cube[:2])>.008:print('DESCENT_STOPPED');break
 print('LAST_COMMAND',[float(qq[j]) for j in js])
 print('FINAL_TIPS',{f:s['bodies']['right_'+f+'_DP'] for f in ['thumb','index','middle','ring','pinky']})
 print('FINAL_PINCH_MINUS_CUBE_M',(hand_point(s,'right')-seen).tolist())

