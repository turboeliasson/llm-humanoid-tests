from h2 import body,hand,eyes,kin,robot,jev
body.start()
print(kin.point('right_hand_c'))
eyes.look_at(kin.point('right_hand_c'))
s=eyes.snap()
robot.show(s['rgb'],'grip')
print(eyes.find_cube(s),body.status())
