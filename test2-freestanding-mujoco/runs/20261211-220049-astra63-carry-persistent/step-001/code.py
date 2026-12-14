from h2 import body, hand, eyes, kin, robot, jev
body.start()
print("Initial status", body.status())
eyes.look_at([0.50,0,1.025])
s = eyes.snap()
robot.show(s['rgb'], "Table and starting view")
print("Cube", eyes.find_cube(s))
print("Settled stance", body.status())
print("Hands", kin.point("left_hand_c"), kin.point("right_hand_c"))
