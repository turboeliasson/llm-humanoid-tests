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

cube=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(5)],axis=0);cube[2]=1.060
cmd=dict(o['joint_pos']);cmd.update(dict(zip(js,[-1.0977549414,-.0967079544,-.0356364776,.6592844548,1.420618749,-.1519316649,-.9229374932])))
bias=kin.position(cmd,link,off)-hand_point(o,'right')
print('CUBE_MEAN',cube.tolist(),'MEASURED_ARM_BIAS_M',bias.tolist(),'CURRENT_PINCH',hand_point(o,'right').tolist())
q=dict(o['joint_pos']);path=[];ok=True
start=hand_point(o,'right')
for i,t in enumerate(np.linspace(0,1,5)[1:]):
 desired=(1-t)*start+t*cube;q,ep,er=solve(q,desired+bias,R0);path.append(dict(q));ok=ok and ep<.002 and er<.02
 print('DESCENT_PLAN',i,'desired',desired.tolist(),'ep',ep,'er',er)
for i,(z,a) in enumerate([(1.080,0.),(1.10875,-.05),(1.1375,-.10),(1.16625,-.15),(1.195,-.20)]):
 c=np.cos(a);s=np.sin(a);R=np.array([[c,0,s],[0,1,0],[-s,0,c]])@R0;q,ep,er=solve(q,np.array([cube[0],cube[1],z])+bias,R);ok=ok and ep<.002 and er<.02
 print('LIFT_PLAN',i,'ep',ep,'er',er,'margin',float(min(min(q[j]-kin.limits[j][0],kin.limits[j][1]-q[j]) for j in js)))
print('FULL_PLAN_OK',bool(ok))
if ok:
 for i,qq in enumerate(path):
  s=robot.move_joints({j:float(qq[j]) for j in js},.7,intent='Descend the open thumb-index pinch straight down to the cube centre, with measured sag compensation',expect='The cube stays in place; tucked fingers and fingertips do not hit the table; stop if contact pushes the cube',watch=True)
  print('DESCENT',i,'pinch',hand_point(s,'right').tolist(),'cube',s['perceived_objects'].get('orange_cube'),'tracking',s['arm_tracking_error_max_rad'],'watchdog',s.get('watchdog',{}))
  if s.get('watchdog',{}).get('stopped',False):break
  seen=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(3)],axis=0)
  if np.linalg.norm(seen[:2]-cube[:2])>.008:print('STOP_CUBE_DISPLACEMENT',seen.tolist());break
 print('FINAL_ARM_Q',[float(s['joint_pos'][j]) for j in js])
 print('LAST_COMMAND',[float(qq[j]) for j in js])
 print('FINAL_TIPS',{f:s['bodies']['right_'+f+'_DP'] for f in ['thumb','index','middle','ring','pinky']})
else:print('NO_DESCENT_INVALID_PLAN')

