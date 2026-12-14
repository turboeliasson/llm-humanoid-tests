from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.obs['joint_pos'])
print('hand centers',kin.point('right_hand_c'),kin.point('left_hand_c'))
eyes.look(yaw=0.,pitch=.48)
print(body.turn_to(-.91))
print(body.status())
robot.show(eyes.snap()['rgb'],'View ahead after turn')
