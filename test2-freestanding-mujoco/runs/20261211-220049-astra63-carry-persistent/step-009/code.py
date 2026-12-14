from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
print("Current",body.status(),kin.pelvis_pose())
print("Facts",body.facts())
print("Arms",kin.point("left_hand_c"),kin.point("right_hand_c"))
print("Head/waist", {k:v for k,v in body.obs["joint_pos"].items() if "head" in k or "waist" in k})
for y in (0,-1.1,1.1):
    if not body.status()["upright"]: break
    eyes.look(yaw=y,pitch=0.76)
    s=eyes.snap()
    robot.show(s["rgb"],f"Surroundings at head yaw {y}")
    print("Odom",body.status()["odometry"])
    p=s['points']
    print("Center point",p[p.shape[0]//2,p.shape[1]//2])
    for z in [1.0,0.90,0.80,0]:
        q=p[np.abs(p[:,:,2]-z)<0.008]
        if len(q)>20: print(z,len(q),np.round(np.percentile(q,[2,98],axis=0),3))
