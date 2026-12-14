from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(hand['right'].place_in_box([0,1.3],half=.13,top_z=.90))
print(body.status())
robot.show(eyes.snap()['rgb'],'placement')
