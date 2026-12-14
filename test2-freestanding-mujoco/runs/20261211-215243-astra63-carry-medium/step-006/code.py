from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
body.rest_arms()
body.settle()
eyes.look_at([-.1,1.2,.82])
s=eyes.snap()
robot.show(s['rgb'],'bin after release')
a=s['rgb']
p=s['points'][(a[:,:,0]>165)&(a[:,:,1]<180)&(a[:,:,2]<65)]
st=body.status()
print(st,len(p))
if len(p)>20:
 q=np.percentile(p,[5,50,95],axis=0)
 print(q)
 f=dict(status=st,orange_xyz_percentiles_m=q.tolist(),orange_pixels=len(p),bin_bounds_m=[[-.2,1.1,.8],[.2,1.5,.9]],cube_side_m=.05)
 prob=jev.yes(f,'Is the orange cube inside the bin and the robot still standing with empty hands?')
 print(prob)
 if prob>.8 and st['upright'] and not st['holding'] and np.all(q[1]>[-.2,1.1,.79]) and np.all(q[1]<[.2,1.5,.90]):print('TASK_COMPLETE')
