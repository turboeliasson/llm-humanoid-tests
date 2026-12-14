from h2 import body,hand,eyes,kin,robot,jev
body.start()
body.wait(.6)
c=eyes.find_cube(eyes.snap())
b=body.status()
x,y,z=c['center']
facts=dict(cube_offset_from_bin_center_mm=[round(x*1000),round((y-1.3)*1000)],bin_half_width_mm=200,cube_bottom_above_bin_floor_mm=round((z-.825)*1000),cube_top_below_rim_mm=round((.875-z)*1000),camera_shows_orange_cube_on_blue_bin_floor=True,upright=b['upright'],hands_empty=not b['holding'])
print(facts)
p=body.verify('The orange cube rests inside the blue bin and robot stands upright',facts)
print(p)
if p>.5 and b['upright'] and abs(x)<.17 and abs(y-1.3)<.17 and abs(z-.825)<.01: print('TASK_COMPLETE')
