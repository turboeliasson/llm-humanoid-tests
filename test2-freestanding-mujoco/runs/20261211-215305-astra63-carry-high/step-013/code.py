from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(hand['right'].place_in_box([0.,1.30],half=.13,top_z=.90))
print(body.status())
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Placement result')
