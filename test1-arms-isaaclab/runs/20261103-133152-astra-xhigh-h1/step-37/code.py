from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);R=np.array([[-0.3721619880216387,-0.1973911135889241,0.9069357357655524],[-0.5708871609175192,0.8191175834295986,-0.05598629719002049],[-0.7318356785983725,-0.5385938066927811,-0.4175323484458286]])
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

cube0=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);hp0=hand_point(o,'right')
cmd=dict(o['joint_pos']);cmd.update(dict(zip(js,[-1.7826617347,-.3032766899,-2.3160676291,.6599566621,2.0377130697,-.3018039578,-.3634311584])));bias=kin.position(cmd,link,off)-hp0
print('LOAD_COMPENSATION',{'cube':cube0.tolist(),'hand':hp0.tolist(),'command_minus_measured_m':bias.tolist()})
q=dict(o['joint_pos']);path=[];ok=cube0[2]>1.071 and np.linalg.norm(cube0-hp0)<.035
for z in np.linspace(hp0[2],1.205,5)[1:]:
 q,ep,er=solve(q,np.array([hp0[0],hp0[1],z])+bias,R);path.append(dict(q));ok=ok and ep<.003 and er<.02
print('FULL_LIFT_PLAN_VALID',bool(ok))
success=False
if ok:
 priorcube=cube0;priorhand=hp0
 for i,q in enumerate(path):
  s=robot.move_joints({j:float(q[j]) for j in js},.8,intent='Lift the securely pinched cube to more than ten centimetres of bottom clearance above the tabletop',expect='Cube rises with the right hand without slipping or rotating out; grip and waist turn stay fixed; fingers remain clear of the table',watch=True)
  avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);hp=hand_point(s,'right');slip=(avg-priorcube)-(hp-priorhand)
  print('LIFT',i,{'cube_mean':avg.tolist(),'hand':hp.tolist(),'cube_bottom_clearance_m':float(avg[2]-.025-1.035),'relative_slip_m':slip.tolist(),'watch':s.get('watchdog',{}),'tracking':s['arm_tracking_error_max_rad']})
  if s.get('watchdog',{}).get('stopped',False) or slip[2]<-.012 or np.linalg.norm(avg-hp)>.040:print('LIFT_STOP_FOR_REVIEW');break
  priorcube=avg;priorhand=hp
  if i==len(path)-1:success=True
 if success and avg[2]-.025-1.035>.115:
  hold_start=float(s['sim_time']);hold_cube=avg.copy()
  s=robot.move_joints({j:float(q[j]) for j in js},2.2,intent='Hold the cube stationary above the table for at least two seconds',expect='Cube remains securely pinched at this height for the full hold, with only millimetre-scale sensor noise; no lowering, slip, or drop',watch=True)
  endcube=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(11)],axis=0);elapsed=float(s['sim_time'])-hold_start
  print('HOLD_VERIFICATION',{'elapsed_s':elapsed,'cube_start_m':hold_cube.tolist(),'cube_end_m':endcube.tolist(),'bottom_clearance_m':float(endcube[2]-.025-1.035),'drift_m':(endcube-hold_cube).tolist(),'watch':s.get('watchdog',{})})
  if not s.get('watchdog',{}).get('stopped',False) and elapsed>=2.0 and min(hold_cube[2],endcube[2])-.025-1.035>.100 and np.linalg.norm(endcube-hold_cube)<.010:print('TASK_COMPLETE')
  else:print('HOLD_NOT_YET_VERIFIED')
 print('LAST_ARM_COMMAND',[float(q[j]) for j in js])

