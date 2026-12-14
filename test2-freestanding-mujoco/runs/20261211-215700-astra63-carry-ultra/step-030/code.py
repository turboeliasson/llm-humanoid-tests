from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
p=body.status()['odometry']
a=p['yaw']
h=hand['right']
def to_body_point(f,l,z):
    return [p['x']+f*np.cos(a)-l*np.sin(a),p['y']+f*np.sin(a)+l*np.cos(a),z]
body.watch('return hand to body','Slowly retract and lower the empty right hand in free space, keeping the hand fully clear of the table and bin.')
try:
    for f,l in [(.335,-.18),(.42,-.23)]:
        r=h.reach(to_body_point(f,l,1.195),a,.075,1.45)
        print(r)
        h.free()
        if r.get('ok') or 'why' not in r: break
    print("after",body.status(),kin.point('right_hand_c'))
    print([kin.point("right_"+f+"_tip") for f in ('thumb','index','middle','ring','pinky')])
finally: body.unwatch()
robot.show(eyes.snap()['rgb'],'Hand during retraction')
