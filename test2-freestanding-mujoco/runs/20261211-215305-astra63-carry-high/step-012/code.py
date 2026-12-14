from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.turn_to(-1.18))
print(body.status())
robot.show(eyes.snap()['rgb'],'Alignment with opening')
