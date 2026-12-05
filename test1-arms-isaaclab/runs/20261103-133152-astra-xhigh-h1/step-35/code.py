from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();avg=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);print('CLOSURE_STOP_REVIEW',{'cube_mean':avg.tolist(),'pinch':hand_point(o,'right').tolist(),'prior_cube_mean':[-.05761,-.19591,1.06021],'interpretation':'The cube is table-supported and has centred a few millimetres under the partially closing pads.'})
closing={'right_thumb_CMC_FE':1.90,'right_thumb_CMC_AA':.30,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':0.,'right_thumb_IP':.03,'right_index_MCP_FE':1.00,'right_index_MCP_AA':.29,'right_index_PIP':.60,'right_index_DIP':.03}
s=robot.move_joints(closing,1.3,intent='Finish closing the pinch with a small extra squeeze to secure the cube',expect='Opposed pads press on the cube at centre height; small centring motion up to about a centimetre is allowed; cube remains between the fingers without ejection or large rotation',watch=True)
before=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);hp0=hand_point(s,'right');print('SQUEEZED',{'cube_mean':before.tolist(),'pinch':hp0.tolist(),'watch':s.get('watchdog',{}),'tracking':s['arm_tracking_error_max_rad'],'fingers':{j:s['joint_pos'][j] for f in ['thumb','index'] for j in HAND_JOINTS['right'][f]}})
js=ARM_JOINTS['right'];link='right_hand_C_MC';off=np.array(PALM_POINT['right']);lo=np.array([kin.limits[j][0]+.16 for j in js]);hi=np.array([kin.limits[j][1]-.16 for j in js]);R=np.array([[-0.3721619880216387,-0.1973911135889241,0.9069357357655524],[-0.5708871609175192,0.8191175834295986,-0.05598629719002049],[-0.7318356785983725,-0.5385938066927811,-0.4175323484458286]])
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

if not s.get('watchdog',{}).get('stopped',False):
 cmd=dict(s['joint_pos']);cmd.update(dict(zip(js,[-1.7160012745,-.3142674086,-2.3298787267,.7494026556,2.0663848004,-.2538395698,-.3475823430])))
 bias=kin.position(cmd,link,off)-hp0;print('LOADED_ARM_OFFSET_M',bias.tolist())
 qt,ep,er=solve(s['joint_pos'],hp0+np.array([0,0,.020])+bias,R);qf,ef,rf=solve(qt,np.array([hp0[0],hp0[1],1.200])+bias,R);print('TEST_AND_FINAL_REACH',ep,er,ef,rf)
 if ep<.003 and er<.02 and ef<.003 and rf<.02:
  s=robot.move_joints({j:float(qt[j]) for j in js},1.5,intent='Perform a two-centimetre proof lift while maintaining the firm pinch',expect='Cube rises with the hand by about two centimetres and remains between the pads; stop if the cube stays behind, slides, drops, or rotates unexpectedly',watch=True)
  after=np.mean([robot.observe()['perceived_objects']['orange_cube']['position'] for _ in range(9)],axis=0);hp1=hand_point(s,'right')
  print('GRIP_TEST',{'cube_before':before.tolist(),'cube_after':after.tolist(),'hand_before':hp0.tolist(),'hand_after':hp1.tolist(),'cube_rise_m':float(after[2]-before[2]),'hand_rise_m':float(hp1[2]-hp0[2]),'relative_slip_m':((after-before)-(hp1-hp0)).tolist(),'watch':s.get('watchdog',{})})
  print('TEST_ARM_COMMAND',[float(qt[j]) for j in js]);print('FINAL_ARM_PLAN',[float(qf[j]) for j in js])

