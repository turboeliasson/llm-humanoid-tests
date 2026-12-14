from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=0.0,pitch=0.41)
r=body.walk_to(-0.20,0.68,yaw=1.57)
print(r)
print(body.status())
if body.status()['upright'] and 'stopped_by' not in r:
    eyes.look_at([0.,1.30,0.86])
    print(body.status())
    s=eyes.snap()
    robot.show(s['rgb'],'Approach to the bin')
    print(eyes.find_cube(s))
