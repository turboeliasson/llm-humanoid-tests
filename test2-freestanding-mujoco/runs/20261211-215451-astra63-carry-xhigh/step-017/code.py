from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np, math
st=body.status()
print('precheck',st)
if st['speed_m_per_s']>.1:
    body.wait(.65)
s=eyes.snap()
robot.show(s['rgb'],'Final depth-aligned view of orange cube in bin')
c=eyes.find_cube(s)
st=body.status()
o=st['odometry']
clear=math.hypot(max(0,abs(o['x'])-.2),max(0,abs(o['y']-1.3)-.2))
r,g,b=s['rgb'].astype(float).transpose(2,0,1)[:3]
blue=s['points'][(b>1.45*g)&(g>r*1.15)&(b>40)]
blue=blue[np.isfinite(blue).all(axis=1)]
print('cube',c)
if c and len(blue)>100:
    facts={'blue_bin_bounds_xyz_m':[[-.2,1.1,.8],[.2,1.5,.90]],'blue_pixels_world_xyz_m_percentiles_1_99':np.percentile(blue,[1,99],axis=0).round(4).tolist(),'orange_cube_center_xyz_m':c['center'].tolist(),'cube_top_m':float(c['top_z']),'cube_base_m':float(c['top_z']-.05),'cube_side_m':.05,'cube_pixels':int(c['pixels']),'prior_cube_center_m':[-.086,1.294,.825],'pelvis_to_nearest_bin_edge_m':clear,'robot_status':st,'foot_loads_N':body.facts()['feet_force_N']}
    print(facts)
    verdict=body.verify('The orange cube is resting inside the blue bin below the rim, both hands are empty, and the robot is standing upright on its feet.',facts)
    print('Jev',verdict)
    x,y,z=c['center']
    if verdict>=.9 and abs(x)<.16 and abs(y-1.30)<.16 and abs(z-.825)<.015 and abs(c['top_z']-.85)<.015 and st['upright'] and not st['holding'] and clear>=.35 and st['speed_m_per_s']<=.12:
        print('TASK_COMPLETE')
