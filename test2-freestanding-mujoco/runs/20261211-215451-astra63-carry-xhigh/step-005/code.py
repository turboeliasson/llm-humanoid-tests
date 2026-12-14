from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand['right']
st=body.status()
if st['upright'] and st['holding'].get('right') and st['touch']['right']['thumb']>.4:
    drop=h.place_in_box([0.,1.30],half=.115,top_z=.90)
    print('place',drop)
    print('after',body.status(),kin.point('right_hand_c'))
    if drop.get('ok'):
        body.wait(.85)
    s=eyes.snap()
    robot.show(s['rgb'],'View over the opening')
    print('orange',eyes.find_cube(s))
