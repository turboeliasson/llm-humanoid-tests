from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.status(),kin.point('left_middle_tip'))
body.watch('clear furniture','Tuck the right hand slightly and lift the left fingertips above the nearby bin while turning the head toward the clear aisle. No fingertip contact.')
try:
    body.move({'left_shoulder_pitch_joint':.04,'head_yaw_joint':-.8,'head_pitch_joint':.34},1.0)
finally: body.unwatch()
print('before turn',body.status(),kin.point('left_middle_tip'),kin.point("right_middle_tip"))
if body.status()['upright']:
    print('turn',body.turn_to(-1.71))
    print("after",body.status(),kin.point("right_hand_c"),kin.point("left_hand_c"))
robot.show(eyes.snap()['rgb'],'Aisle next to the table')
