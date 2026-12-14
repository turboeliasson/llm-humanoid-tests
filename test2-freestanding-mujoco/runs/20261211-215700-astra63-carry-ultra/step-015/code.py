from h2 import body, hand, eyes, kin, robot, jev
body.start()
body.watch("clear rim","Lift the left hand a few centimetres clear of the nearby bin while looking right toward the open walking route. No contact expected.")
try:
    body.move({"left_shoulder_pitch_joint":0.06,"head_yaw_joint":-0.43},.9)
finally: body.unwatch()
print("clearance",kin.point('left_middle_tip'),body.status())
if kin.point('left_middle_tip')[2]>0.95 and body.status()['upright']:
    print("turn",body.turn_to(-1.48))
    print("after",body.status(),kin.point('left_middle_tip'),kin.point("right_middle_tip"))
robot.show(eyes.snap()['rgb'],'View down the walking route')
