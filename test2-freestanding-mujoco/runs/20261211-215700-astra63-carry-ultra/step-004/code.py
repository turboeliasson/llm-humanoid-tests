from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand['right']
h.free()
body.watch("withdraw open hand", "Raise the open right hand and bring it back from above the table, with no fingertip contact. The left arm is relaxed.")
try:
    print(h.reach([0.235,-0.195,1.235],0.,0.085,1.25))
    print("position",kin.point('right_hand_c'),kin.point('right_thumb_tip'),kin.point('right_middle_tip'),body.status())
    h.free()
    if max(kin.point('right_'+f+'_tip')[0] for f in ['thumb','index','middle','ring','pinky'])<0.29:
        body.rest_arms()
finally:
    body.unwatch()
print('end',body.status(),kin.point('right_hand_c'))
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Table after withdrawing')
