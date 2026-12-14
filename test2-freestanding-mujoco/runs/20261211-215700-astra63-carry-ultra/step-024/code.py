from h2 import body, hand, eyes, kin, robot, jev
body.start()
body.watch("look and lean","Look to the right at the cube and incline the upper body a little toward it, with hands clear of the table and both arms relaxed.")
try:
    body.move({'head_yaw_joint':-.62,'head_pitch_joint':.56,'waist_roll_joint':-.16,'waist_pitch_joint':.125},1.4)
finally: body.unwatch()
print(body.status())
print(kin.point('right_hand_c'))
print({k:v for k,v in body.target.items() if 'waist' in k or 'head' in k})
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Looking toward cube on right')
