from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
eyes.look_at([0.,1.3,.85])
s=eyes.snap()
robot.show(s['rgb'],'Bin after turn')
r,g,b=s['rgb'].astype(float).transpose(2,0,1)[:3]
pts=s['points'][(b>1.45*g)&(g>r*1.15)&(b>40)]
print('blue',len(pts),np.nanpercentile(pts,[5,50,95],axis=0) if len(pts) else None)
print('state',body.status())
