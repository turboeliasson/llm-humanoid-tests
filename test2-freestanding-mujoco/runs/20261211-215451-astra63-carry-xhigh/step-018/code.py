from h2 import body, hand, eyes, kin, robot, jev
body.start()
import math, numpy as np
s0=eyes.snap()
c0=eyes.find_cube(s0)
body.wait(.8)
s=eyes.snap()
c=eyes.find_cube(s)
st=body.status()
o=st['odometry']
d=math.hypot(max(0,abs(o['x'])-.2),max(0,abs(o['y']-1.3)-.2))
robot.show(s['rgb'],'Final confirmation after waiting')
if c and c0:
    X,Y,Z=s['points'].transpose(2,0,1)
    R,G,B=s['rgb'].astype(float).transpose(2,0,1)[:3]
    blue=(B>1.45*G)&(G>R*1.15)&(B>40)
    floor=float(np.median(Z[blue&(abs(X)<.16)&(abs(Y-1.3)<.16)&(abs(Z-.80)<.025)]))
    rim=float(np.median(Z[blue&(abs(Z-.9)<.007)]))
    x,y,z=map(float,c['center'])
    change=float(np.linalg.norm(c['center']-c0['center']))
    top=float(c['top_z'])
    feet=body.facts()['feet_force_N']
    forces=max(max(v.values()) for v in st['touch'].values())
    facts={'orange_cube_xyz_m':[x,y,z],'blue_bin_center_xy_m':[0.,1.3],'opening_side_m':.4,'cube_side_m':.05,'depth_measured_bin_floor_m':floor,'depth_measured_rim_m':rim,'cube_top_m':top,'cube_bottom_minus_bin_floor_mm':round((top-.05-floor)*1000,2),'cube_top_below_rim_mm':round((rim-top)*1000,2),'cube_displacement_in_0.8s_mm':round(change*1000,2),'robot':st,'max_finger_contact_N':forces,'feet_force_N':feet,'bin_clearance_m':d}
    print(facts)
    a=jev.yes(facts,'Is the orange cube lying inside the blue bin on its floor, clear of both hands?')
    b=jev.yes(facts,'Is the robot standing upright on its feet?')
    print('Jev: cube inside, standing',a,b)
    if a>.5 and b>.5 and st['upright'] and min(feet)>0 and not st['holding'] and forces<.1 and d>=.35 and abs(x)<.16 and abs(y-1.3)<.16 and abs(top-.05-floor)<.01 and top<rim and change<.02:
        print('TASK_COMPLETE')
