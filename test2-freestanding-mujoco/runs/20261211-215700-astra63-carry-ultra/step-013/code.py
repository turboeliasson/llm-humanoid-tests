from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
print(body.status())
for side in ['left','right']:
    print(side,kin.point(side+'_hand_c'),kin.point(side+'_middle_tip'))
s=eyes.snap()
rgb=np.array(s['rgb'],float)
p=s['points'][(rgb[:,:,2]>1.65*rgb[:,:,0])&(rgb[:,:,2]>1.18*rgb[:,:,1])&(rgb[:,:,0]<90)]
print('blue extents',np.nanpercentile(p,[1,99],axis=0) if len(p) else None)
print('pelvis',kin.pelvis_pose())
