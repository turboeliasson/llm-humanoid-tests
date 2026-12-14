from h2 import body, hand, eyes, kin, robot, jev
body.start()
print("Standing",body.status())
eyes.look_at([0.52,0,1.02])
s=eyes.snap()
robot.show(s['rgb'],'Initial table view')
print('Orange cube',eyes.find_cube(s))
print('Pelvis and hands',body.status(),kin.point('right_hand_c'),kin.point('left_hand_c'))
