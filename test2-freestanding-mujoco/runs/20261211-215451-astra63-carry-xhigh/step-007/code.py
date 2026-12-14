from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=0.,pitch=.35)
print('turn',body.turn_to(.48))
print('state',body.status())
print('hand',kin.point('right_hand_c'))
