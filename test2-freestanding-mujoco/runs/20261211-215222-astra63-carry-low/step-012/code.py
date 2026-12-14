from h2 import body,hand,eyes,kin,robot,jev
body.start()
eyes.look_at([0,1.3,.85])
print(hand['right'].place_in_box([0,1.3],half=.14,top_z=.9))
print(body.status())
robot.show(eyes.snap()['rgb'],'release')
