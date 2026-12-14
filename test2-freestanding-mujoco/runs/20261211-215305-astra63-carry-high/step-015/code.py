from h2 import body, hand, eyes, kin, robot, jev
body.start()
s=eyes.snap()
c=eyes.find_cube(s)
st=body.status()
robot.show(s['rgb'],'Final orange cube location')
print(c,st)
if c is not None:
    facts={'robot':st,'orange_cube_center_m':c['center'].tolist(),'cube_top_z_m':float(c['top_z']),'cube_bottom_z_m':float(c['surface_z']),'top_min_xyz_m':c['extent_min'].tolist(),'top_max_xyz_m':c['extent_max'].tolist(),'blue_bin_x_limits_m':[-.2,.2],'blue_bin_y_limits_m':[1.1,1.5],'bin_floor_z_m':.8,'rim_z_m':.9,'previous_cube_center_m':[-.08123,1.44871,.8254],'observed_lifted_cube_z_m':1.1444,'observed_right_hand_release_xyz_m':[0.,1.436,1.016]}
    p=jev.yes(facts,'Is the released orange cube resting inside the blue bin, with the robot still standing and both hands empty?')
    print('Jev probability',p)
    x,y,z=c['center']
    if p>=.9 and st['upright'] and not st['holding'] and abs(x)<.175 and abs(y-1.3)<.175 and abs(z-.825)<.01:
        print('TASK_COMPLETE')
