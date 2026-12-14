from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
a=body.status()["odometry"]
yaw=np.arctan2(1.235-a['y'],-.075-a['x'])-a['yaw']
print("Requested head yaw",yaw)
eyes.look(yaw=float(yaw),pitch=1.02)
body.wait(.65)
s=eyes.snap()
robot.show(s["rgb"],"View down into bin")
print("Cube",eyes.find_cube(s))
rgb=np.array(s['rgb']).astype(float)
xyz=np.array(s["points"])
for name,mask in [('orange',(rgb[:,:,0]>135)&(rgb[:,:,1]<175)&(rgb[:,:,1]>30)&(rgb[:,:,2]<75)&(rgb[:,:,0]>rgb[:,:,1]*1.4)),('blue',(rgb[:,:,2]>1.5*rgb[:,:,1])&(rgb[:,:,2]>1.9*rgb[:,:,0])&(rgb[:,:,2]>65))]:
    q=xyz[mask]
    print(name,len(q))
    if len(q):print(np.nanpercentile(q,[0,10,50,90,100],axis=0))
print("Stance",body.status())
