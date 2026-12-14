from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
s=eyes.snap()
r,g,b=s['rgb'].astype(float).transpose(2,0,1)[:3]
blue=(b>1.45*g)&(g>r*1.15)&(b>40)
pts=s['points'][blue]
print('blue world extent',len(pts),np.nanpercentile(pts,[0,5,50,95,100],axis=0) if len(pts) else None)
print('hand tips', [kin.point('right_'+f+'_tip') for f in ('thumb','index','middle','ring','pinky')])
print('status',body.status())
