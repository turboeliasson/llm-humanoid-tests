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
eyes.look(yaw=-0.53,pitch=0.48)
print("Walk along table",body.walk_to(-0.135,-0.178,-0.08))
check(True)
