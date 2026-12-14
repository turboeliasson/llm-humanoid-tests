from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand['right']
c=eyes.find_cube()
if c is not None:
 p=h.pick([*c['center'][:2],c['top_z']-.024],yaw=0,width=.05,lift=.12,surface_z=c['surface_z'])
 print(p)
 if p['ok']: print(h.carry())
print(body.status())
robot.show(eyes.snap()['rgb'],'grasp')
