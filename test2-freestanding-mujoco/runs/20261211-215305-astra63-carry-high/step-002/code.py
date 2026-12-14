from h2 import body, hand, eyes, kin, robot, jev
body.start()
body.settle()
c=eyes.find_cube()
print(body.status(),c)
if c is not None and body.status()['upright']:
    h=hand['right']
    p=c['center'].copy()
    p[2]=c['top_z']-0.024
    result=h.pick(p,yaw=0.,width=0.05,lift=0.13,surface_z=c['surface_z'])
    print(result)
    print(body.status())
    print(kin.point('right_hand_c'))
    robot.show(eyes.snap()['rgb'],'Right hand and cube after reach')
