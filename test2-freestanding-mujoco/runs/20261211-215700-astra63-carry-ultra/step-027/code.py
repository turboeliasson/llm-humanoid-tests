from h2 import body, hand, eyes, kin, robot, jev
body.start()
def lean(pitch,roll,hy,hp):
    body.watch("adjust lean","Standing and looking at the cube, tilt gently forward and to the right to line up the right shoulder. Arms hanging free without contact.")
    try:
        body.move({'head_yaw_joint':hy,'head_pitch_joint':hp,'waist_roll_joint':roll,'waist_pitch_joint':pitch},1.45)
    finally: body.unwatch()
    print("hand",kin.point("right_hand_c"),"pose",body.status()["odometry"])
lean(.11,-.19,-.78,.50)
for _ in range(3):
    body.wait(.65)
    print(body.status()['odometry'])
lean(.30,.10,-.68,.32)
import numpy as np
s=eyes.snap()
c=eyes.find_cube(s)
h=hand['right']
p=body.status()
print("start",p,c)
if c is not None and abs(c['surface_z']-1)<.007 and p['upright'] and p['odometry']['x']<=-.05:
    target=np.array(c['center'])
    target[2]=c['top_z']-.024
    res=h.pick(target,yaw=0.,width=.05,lift=.135,surface_z=1.)
    print('pick',res)
    print('after pick',body.status(),'centre',kin.point("right_hand_c"))
    if res.get("ok"):
        print("carry",h.carry())
        print("carrying",body.status(),kin.point('right_hand_c'))
print({k:v for k,v in body.target.items() if 'waist' in k or 'head' in k})
for f in ['thumb','index','middle','ring','pinky']: print(f,kin.point('right_'+f+'_tip'))
robot.show(eyes.snap()['rgb'],'Right hand and cube')
