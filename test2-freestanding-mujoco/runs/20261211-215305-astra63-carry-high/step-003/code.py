from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(eyes.find_cube())
h=hand['right']
print(h.carry())
print(body.status())
print('hand',kin.point('right_hand_c'))
s=eyes.snap()
robot.show(s['rgb'],'Carry pose')
print(eyes.find_cube(s))
