from h2 import body,hand,eyes,kin,robot,jev
body.start()
h=hand['right']
p=h.pick([.396,-.175,1.026],yaw=0,width=.05,lift=.14,surface_z=1.001)
print(p)
if p['ok']: print(h.carry())
print(body.status())
