from h2 import body,hand,eyes,kin,robot,jev
body.start()
body.rest_arms()
body.settle()
eyes.look_at([0,1.3,.82])
s=eyes.snap()
robot.show(s['rgb'],'final')
c=eyes.find_cube(s)
b=body.status()
print(c,b)
if c:
 x,y,z=c['center']
 p=jev.yes(dict(robot=b,orange_cube_center_m=c['center'].tolist(),blue_bin_center_xy_m=[0,1.3],side_m=.4,floor_m=.8,rim_m=.9,cube_side_m=.05),'Is the orange cube inside the blue bin with the robot standing and hands empty?')
 print(p)
 if p>.8 and b['upright'] and not b['holding'] and abs(x)<.18 and abs(y-1.3)<.18 and .79<z<.88: print('TASK_COMPLETE')
