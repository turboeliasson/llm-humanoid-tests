from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
def pose(view=False):
    st=body.status()
    if not st['upright']:
        print("Not upright",st)
        return
    o=st['odometry']
    x,y,a=o['x'],o['y'],o['yaw']
    print("Stance",o,"tilt",st['tilt_deg'],"speed",st.get("speed_m_per_s"),"dTable, dBin",np.round([np.hypot(max(0,0.30-x,x-.90),max(0,abs(y)-.45)),np.hypot(max(0,abs(x)-.20),max(0,abs(y-1.3)-.2))],3))
    if st['holding']: print("Grip",st["holding"],st["touch"])
    if view:
        s=eyes.snap()
        robot.show(s['rgb'],"View from stance")
    return x,y,a
def turn(a,view=False):
    print("Turn to",a,body.turn_to(a))
    if body.status()['upright']: body.settle()
    return pose(view)
def walk(x,y,a=None,view=False):
    print("Walk to",x,y,a,body.walk_to(x,y,a))
    if body.status()['upright']: body.settle()
    return pose(view)
pose()
print("Hand locations",kin.point("left_hand_c"),kin.point("right_hand_c"))
body.rest_arms()
eyes.look(yaw=0.37,pitch=0.31)
turn(2.18,True)
