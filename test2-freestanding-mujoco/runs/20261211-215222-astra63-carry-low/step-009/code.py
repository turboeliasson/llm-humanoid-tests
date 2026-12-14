from h2 import body,hand,eyes,kin,robot,jev
body.start()
eyes.look(yaw=0,pitch=.3)
print(body.walk_to(-.555,1.45,0))
print(body.status())
