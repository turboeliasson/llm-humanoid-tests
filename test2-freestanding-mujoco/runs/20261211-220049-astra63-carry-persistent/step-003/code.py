from h2 import body, hand, eyes, kin, robot, jev
body.start()
h=hand["right"]
tips=['thumb','index','middle','ring','pinky']
print("Before",body.status(),[kin.point('right_'+t+'_tip') for t in tips])
if body.status()['upright'] and not body.status()['holding'] and max(h.touch().values())<0.1:
    print("Retract",h.reach([0.145,-0.19,1.225],yaw=0.0,width=0.078,duration=1.6))
    print("Withdrawn",kin.point("right_hand_c"),[kin.point('right_'+t+'_tip') for t in tips])
    if max(kin.point('right_'+t+'_tip')[0] for t in tips)<0.278:
        h.free()
        body.rest_arms()
        body.settle()
        eyes.look_at([0.396,-0.17,1.025])
    s=eyes.snap()
    print("Stance now",body.status())
    print("Cube now",eyes.find_cube(s))
    robot.show(s['rgb'],"Cube after withdrawing")
