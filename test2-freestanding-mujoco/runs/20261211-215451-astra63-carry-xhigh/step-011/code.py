from h2 import body, hand, eyes, kin, robot, jev
body.start()
print(body.status())
print(body.facts())
print(jev.ask({'pelvis_clearance_m':.246,'desired_min_clearance_m':.35,'robot_yaw_rad':-.282,'bin_bearing_world_rad':-.422,'hand_above_rim_m':.364,'hand_holding_cube':True,'previous_large_turn_translation_m':1.24,'walking_error_last_m':.368,'walking_backward_would_require_turning_around':True}, {'adjust':('choice','Which movement is safest to restore space to the rim while protecting the robot and the box?',{'small':'A slight in-place turn to face the bin more directly, followed by a clearance check','walk':'Command a short walk away requiring a large turn','hold':'Avoid moving feet while holding the cube, release from above the opening before further locomotion'})}))
