from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
for i in range(3):
    st=body.status()
    p=st['odometry']
    a=p['yaw']
    d=np.array([.398-p['x'],-.168-p['y']])
    b=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@d
    print("pose and relative cube",p,b)
    if not st['upright'] or p['x']>-.055 or (0.34<b[0]<.54 and -.38<b[1]<-.095 and abs(a)<.55): break
    goal_y=min(.085,max(-.075,p['y']*.4))
    goal_yaw=np.arctan2(-.168-goal_y,.488)+.435
    r=body.walk_to(-.09,goal_y,float(goal_yaw))
    print(r)
    if r.get('stopped_by'): break
    body.settle()
print(body.status())
print(eyes.find_cube(eyes.snap()))
