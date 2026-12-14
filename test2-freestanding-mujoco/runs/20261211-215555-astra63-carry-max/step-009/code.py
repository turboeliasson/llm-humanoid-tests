from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
first=eyes.find_cube(eyes.snap())
body.wait(0.5)
s=eyes.snap()
robot.show(s["rgb"],"Final check of the cube inside the blue bin")
cube=eyes.find_cube(s)
state=body.status()
rgb=np.asarray(s["rgb"],dtype=float)
blue=(rgb[:,:,2]>1.5*rgb[:,:,1]) & (rgb[:,:,2]>1.9*rgb[:,:,0]) & (rgb[:,:,2]>65)
b=np.asarray(s["points"])[blue]
if cube is not None and first is not None and len(b)>500:
    lo,hi=np.nanpercentile(b,[.1,99.9],axis=0)
    floor=float(np.nanmedian(b[:,2]))
    c=np.array(cube["center"])
    shift=float(np.linalg.norm(c-np.array(first["center"])))
    margin=float(min(np.min(c[:2]-lo[:2]),np.min(hi[:2]-c[:2]))-.036)
    facts={"initial_cube_center_m":[.398,-.169,1.025],"observed_in_right_hand_near_bin_m":[-.157,1.106,1.186],
           "blue_bin_measured_xyz_min_m":lo.round(4).tolist(),"blue_bin_measured_xyz_max_m":hi.round(4).tolist(),
           "blue_floor_z_m":round(floor,4),"cube_side_m":.05,"orange_top_pixels":int(cube["pixels"]),
           "orange_center_m":c.round(4).tolist(),"orange_bottom_m":round(float(c[2]-.025),4),"orange_top_m":round(float(cube["top_z"]),4),
           "cube_movement_over_half_second_m":round(shift,4),"robot_status":state}
    print(facts)
    prob=body.verify("The robot picked up the orange cube, carried it to the blue bin, and released it. The cube is now resting inside the blue bin below the rim, the hands are empty and the robot is standing upright.",facts)
    print("Jev verification probability",prob)
    if prob>=.8 and state["upright"] and not any(state["holding"].values()) and margin>.01 and abs(c[2]-.025-.80)<.009 and abs(floor-.8)<.01 and cube["top_z"]<hi[2] and shift<.01:
        print("TASK_COMPLETE")
else:
    print("Need another view",cube,state)
