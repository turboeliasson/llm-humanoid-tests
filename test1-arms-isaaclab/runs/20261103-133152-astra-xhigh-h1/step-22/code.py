from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe();js=ARM_JOINTS['right'];qg=dict(o['joint_pos']);qg.update(dict(zip(js,[-1.4939544134,-.1188806000,-1.6650491585,1.3273819677,1.9792901254,-.1073816680,-.6567977073])));qg.update({'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':-.30,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03,'right_index_MCP_AA':.29,'right_index_DIP':.03});choices=[]
for fe in [.95,.8,.65,.5]:
 for pip in [.55,.35,.15]:
  q=dict(qg);q['right_index_MCP_FE']=fe;q['right_index_PIP']=pip;p=kin.position(q,'right_index_DP',[0,0,0]);print('INDEX_OPTION',fe,pip,p.tolist())
  if p[1]>-.120 and p[2]>1.055 and p[2]<1.090:choices.append(((fe-.95)**2+(pip-.55)**2,fe,pip,p.tolist()))
print('ELIGIBLE',choices)
if choices:
 _,fe,pip,_=min(choices);opening={'right_thumb_CMC_FE':1.82,'right_thumb_CMC_AA':-.30,'right_thumb_MCP_FE':-.49,'right_thumb_MCP_AA':.07,'right_thumb_IP':.03,'right_index_MCP_FE':fe,'right_index_MCP_AA':.29,'right_index_PIP':pip,'right_index_DIP':.03}
 s=robot.move_joints(opening,1.0,intent='Open a wide horizontal thumb-index gap above the cube',expect='Only thumb and index move in free space; both pads will clear the cube sides during descent; cube and arm remain stationary',watch=True)
 print('OPENING_COMMAND',opening,'RESULT',s)
else:print('NO_OPENING_SELECTED')
