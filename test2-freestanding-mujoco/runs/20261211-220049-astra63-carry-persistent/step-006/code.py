from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
def check(show=False):
    if not body.status()['upright']:
        print("Not standing",body.status())
        return
    body.settle()
    eyes.look_at([0.397,-0.171,1.025])
    s=eyes.snap()
    st=body.status()
    o=st['odometry']
    a=o['yaw']
    c=eyes.find_cube(s)
    v=c["center"][:2] if c else np.array([0.397,-0.171])
    f,l=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@(v-[o["x"],o["y"]])
    print("Stance",st["odometry"],"tilt",st["tilt_deg"],"speed",st.get("speed_m_per_s"),"cube",c and c["center"],"relative forward and left",round(f,3),round(l,3),"table edge distance",round(0.30-o["x"],3))
    if show: robot.show(s["rgb"],"View from stance")
    return f,l,c,st
print("Resume",body.status(),"pose",kin.pelvis_pose())
eyes.look(yaw=0.0,pitch=0.43)
s=eyes.snap()
robot.show(s['rgb'],"Route toward table")
print("Before walking",body.status(),eyes.find_cube(s))
if body.status()['upright'] and body.status()['odometry']['x']<-0.45 and abs(body.status()['odometry']['yaw'])<0.4:
    print("Approach",body.walk_to(-0.103,0.050,-0.12))
    check(True)
