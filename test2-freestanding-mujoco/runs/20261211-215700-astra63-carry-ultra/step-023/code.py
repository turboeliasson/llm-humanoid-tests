from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.status())
print({k:round(float(v),3) for k,v in body.target.items() if not any(f in k for f in ['thumb','index','middle','ring','pinky'])})
print('hand',kin.point('right_hand_c'))
s=eyes.snap()
robot.show(s['rgb'],'Current head view')
print(eyes.find_cube(s))
