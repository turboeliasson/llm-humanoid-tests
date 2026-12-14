from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
def check_pick():
    st=body.status()
    p=st['odometry']
    a=p['yaw']
    s=eyes.snap()
    c=eyes.find_cube(s)
    if not st['upright'] or p['x']>-.05: 
        print('check stance',st)
        return True
    if not c or abs(c['surface_z']-1.)>.007 or c['pixels']<300:
        eyes.look_at([.398,-.168,1.025])
        c=eyes.find_cube(eyes.snap())
        if not c or abs(c['surface_z']-1.)>.007 or c['pixels']<300:
            print("check view",c)
            return True
        p=body.status()['odometry']
        a=p['yaw']
    target=np.array(c['center'])
    target[2]=c['top_z']-.024
    f,l=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@(target[:2]-[p['x'],p['y']])
    print('pose',p,'cube',target,'relative',f,l)
    if p['x']>-.05: return True
    if .28<f<.559 and -.43<l<-.045 and np.hypot(f,l+.205)<.572 and abs(a)<.60:
        h=hand['right']
        res=h.pick(target,yaw=0.,width=.05,lift=.135,surface_z=1.0)
        print('pick',res)
        print('stance',body.status(),'centre',kin.point("right_hand_c"))
        if res.get("ok"):
            print("carry",h.carry())
            print("carrying",body.status(),kin.point('right_hand_c'))
        return True
    return False
for x,y,yaw in [(-.067,-.038,.205),(-.08,.015,.12)]:
    print("walk",body.walk_to(x,y,yaw))
    body.settle()
    if check_pick(): break
print(body.status())
robot.show(eyes.snap()['rgb'],'Right hand and table')
