from h2 import body, hand, eyes, kin, robot, jev
body.start()
eyes.look(yaw=0.,pitch=.38)
r=body.walk_to(-.66,1.43,yaw=.08)
print(r)
if 'stopped_by' not in r and body.status()['upright']:
    eyes.look_at([0.,1.3,.87])
    s=eyes.snap()
    print(eyes.find_cube(s))
    robot.show(s['rgb'],'Side approach')
print(body.status())
