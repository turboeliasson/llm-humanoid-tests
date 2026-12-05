from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

obs = robot.observe()
print(obs)
print('RIGHT_ARM', ARM_JOINTS['right'])
print('RIGHT_HAND', HAND_JOINTS['right'])
print('PINCH_POINT', hand_point(obs, 'right'))
print('PALM_OFFSET', PALM_POINT['right'])
print('RIGHT_ARM_LIMITS', {j: kin.limits[j] for j in ARM_JOINTS['right']})
print('RIGHT_FK', kin.fk(obs['joint_pos'], 'right_hand_C_MC'))
