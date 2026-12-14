from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand['right']
print(h.place_in_box([0.,1.30],half=0.13,top_z=0.90))
print(body.status())
s=eyes.snap()
print(eyes.find_cube(s))
robot.show(s['rgb'],'Reach and grip at bin')
