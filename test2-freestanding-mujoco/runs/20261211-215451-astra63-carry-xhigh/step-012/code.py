from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand['right']
st=body.status()
if st['upright'] and st['holding'].get('right') and st['touch']['right']['thumb']>.4 and st['speed_m_per_s']<.12:
    drop=h.place_in_box([0.,1.30],half=.10,top_z=.90)
    print('place',drop)
    print('right hand',kin.point('right_hand_c'))
    print('state after placement',body.status())
    if drop.get('ok') or drop.get('released'):
        body.wait(1.)
        print('settled hand',h.touch())
    s=eyes.snap()
    robot.show(s['rgb'],'View of bin after placement')
    print('cube',eyes.find_cube(s))
    print(body.status())
