from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

AJ = ARM_JOINTS["right"]
MID_H = np.array([0.08095,0.00941,0.12233])
XL = [-1.525,-0.24,-0.26,0.8,-1.583,-0.073,0.866]
def pinch_q(q):
    T = kin.fk(q,"right_hand_C_MC"); return T[:3,3]+T[:3,:3]@MID_H
o = robot.observe(); t_start = o["sim_time"]
hold_targets = {j:v for j,v in zip(AJ,XL)}
for j in HAND_JOINTS["right"]["thumb"]+HAND_JOINTS["right"]["index"]:
    pass  # fingers keep their current targets
c_start = np.array(o["perceived_objects"]["orange_cube"]["position"])
print("start sim_time %.2f cube %s pinch %s"%(t_start, np.round(c_start,4), np.round(pinch_q(o["joint_pos"]),4)))
samples=[]
for attempt in range(4):
    remaining = 2.3 - (robot.observe()["sim_time"] - t_start)
    if remaining <= 0: break
    o = robot.move_joints(hold_targets, max(remaining,0.6), intent="hold the lifted cube still in the air for 2 seconds", expect="nothing moves: the hand stays still at about z=1.20 and the cube stays pinched between thumb and index, about 14 cm above the table. The hand partly blocks the camera, so single cube readings can jump by up to 10 mm.")
    ob = robot.observe(); c = np.array(ob["perceived_objects"]["orange_cube"]["position"])
    samples.append((ob["sim_time"], c[2])); print("  t %.2f cube %s stopped %s"%(ob["sim_time"], np.round(c,4), o.get("watchdog",{}).get("stopped")))
cs = [np.array(robot.observe()["perceived_objects"]["orange_cube"]["position"]) for _ in range(5)]
c_end = np.mean(cs,axis=0); ob = robot.observe()
elapsed = ob["sim_time"] - t_start
print("held for %.2f s sim time; cube end %s; cube bottom above table %.1f mm; pinch-cube mm %s"%(elapsed, np.round(c_end,4), (c_end[2]-0.025-1.035)*1000, np.round((pinch_q(ob['joint_pos'])-c_end)*1000,1)))
held = elapsed >= 2.0 and c_end[2]-0.025-1.035 >= 0.10 and all(z-0.025-1.035 >= 0.095 for _,z in samples)
if held:
    print("TASK_COMPLETE")
else:
    print("not yet complete: held", held)

