from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.walk(.51,0.,0.))
print(body.status())
print(kin.point('left_hand_c'),kin.point('right_hand_c'))
