from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand['right']
h.free()
print(body.status())
body.watch('withdraw toward chest','Bring the open right hand up and back from above the table while straightening, with the fingers clear of the surface and cube.')
try:
    print(h.reach([.148,.205,1.205],.30,.085,1.25))
    h.free()
    print("withdrawn",body.status(),kin.point('right_index_tip'))
    if body.status()['upright']:
        body.move({'waist_pitch_joint':.0,'waist_roll_joint':.0,'head_yaw_joint':-.6,'head_pitch_joint':.5},1.55)
        if max(kin.point('right_'+f+'_tip')[0] for f in ['thumb','index','middle','ring','pinky'])<.275:
            body.rest_arms()
finally: body.unwatch()
print('end',body.status(),kin.point('right_hand_c'))
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Table and right hand')
