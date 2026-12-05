from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();base=dict(o['joint_pos']);js=ARM_JOINTS['right'];hover=dict(zip(js,[-1.0977549413674548,-.09670795442575261,-.035636477577378964,.6592844548217788,1.4206187489904685,-.15193166485320111,-.9229374931576662]))
openh={'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':.14,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03,'right_index_MCP_FE':.95,'right_index_MCP_AA':.29,'right_index_PIP':.55,'right_index_DIP':.03,'right_middle_MCP_FE':1.4,'right_ring_MCP_FE':1.4,'right_pinky_MCP_FE':1.4}
qstart=dict(base);qstart.update(openh);qhover=dict(qstart);qhover.update(hover);chosen=None
for sp in [-.3,-.45,-.6]:
 qr=dict(qstart);qr['right_shoulder_pitch_joint']=sp;minclear=10.
 for qa,qb in [(qstart,qr),(qr,qhover)]:
  for t in np.linspace(0,1,41):
   qq=dict(qa);qq.update({j:float(qa[j]+t*(qb[j]-qa[j])) for j in js})
   for f in ['thumb','index','middle','ring','pinky']:
    p=kin.position(qq,'right_'+f+'_DP',[0,0,0])
    if -.22<=p[0]<=.30 and -.44<=p[1]<=.44:minclear=min(minclear,float(p[2]-1.035))
 print('RAISED_APPROACH',sp,'PINCH',kin.position(qr,'right_hand_C_MC',PALM_POINT['right']).tolist(),'MIN_CLEARANCE_M',minclear)
 if chosen is None and minclear>.035:chosen=qr
if chosen is None:print('NO_MOVEMENT_CLEARANCE_INSUFFICIENT')
else:
 s=robot.move_joints(openh,1.0,intent='Open the right thumb-index pinch and tuck the other fingers before approaching',expect='Only the right fingers move, away from the table; cube stays still',watch=True)
 print('PREP_STOP',s.get('watchdog',{}))
 if not s.get('watchdog',{}).get('stopped',False):
  s=robot.move_joints({j:chosen[j] for j in js},1.8,intent='Raise the open right hand before crossing the table edge',expect='The fingers remain clear of the table and cube; torso and legs stay still',watch=True)
  print('RAISE',s)
  if not s.get('watchdog',{}).get('stopped',False):
   s=robot.move_joints(hover,2.5,intent='Reach to the planned hover 7.5 cm above the orange cube',expect='The open pinch approaches from above without touching cube or table; other fingers remain tucked',watch=True)
   print('HOVER',s)
   print('HOVER_PINCH',hand_point(s,'right').tolist())
