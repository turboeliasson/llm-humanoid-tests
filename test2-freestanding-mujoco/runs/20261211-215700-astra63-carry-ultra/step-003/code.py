from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.status())
for f in ['hand_c','palm','thumb_tip','index_tip','middle_tip','ring_tip','pinky_tip']:
    print(f,kin.point('right_'+f))
print('cube',eyes.find_cube(eyes.snap()))
