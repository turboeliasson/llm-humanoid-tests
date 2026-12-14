from h2 import body, hand, eyes, kin, robot, jev
body.start()
import numpy as np
def sample():
    s=eyes.snap()
    cube=eyes.find_cube(s)
    rgb=np.asarray(s['rgb'],dtype=float)
    bl=(rgb[:,:,2]>1.5*rgb[:,:,1]) & (rgb[:,:,2]>1.9*rgb[:,:,0]) & (rgb[:,:,2]>65)
    b=np.asarray(s['points'])[bl]
    if cube is None or len(b)<1000:
        return None
    low,high=np.percentile(b,[.1,99.9],axis=0)
    ref=np.array([(low[0]+high[0])/2,(low[1]+high[1])/2,np.median(b[:,2])])
    offset=1000*(np.asarray(cube['center'])-ref)
    return offset,1000*(high[2]-ref[2]),int(cube['pixels'])
samples=[sample()]
for j in range(2):
    body.wait(.5)
    samples.append(sample())
state=body.status()
print('Bin-relative readings (mm), rim height (mm), cube pixels',samples)
print('Status',state)
if all(r is not None for r in samples):
    offsets=np.array([r[0] for r in samples])
    rel=offsets[-1]
    movement=float(np.max(np.linalg.norm(offsets-rel,axis=1)))
    rim=float(samples[-1][1])
    margins=200.-np.abs(rel[:2])-36.
    pos={"units":"mm from center of bin floor","blue_bin_x_bounds":[-200,200],"blue_bin_y_bounds":[-200,200],"floor_z":0,"rim_z":round(rim),"orange_cube_center":np.rint(rel).astype(int).tolist(),"cube_bottom_z":round(rel[2]-25,1),"cube_top_z":round(rel[2]+25,1),"min_clearance_to_side_edges_mm":round(float(min(margins))),"max_center_change_relative_to_bin_over_1s_mm":round(movement,2)}
    stance={"upright":state["upright"],"tilt_deg":state["tilt_deg"],"holding":state["holding"],"max_fingertip_force_N":max(v for h in state["touch"].values() for v in h.values())}
    print(pos,stance)
    inside=jev.yes(pos,"Is the orange cube inside the blue bin resting on its floor?")
    standing=jev.yes(stance,"Is the robot standing upright?")
    print("Jev: cube in bin",inside,"standing",standing)
    if min(inside,standing)>.75 and min(margins)>10 and abs(rel[2]-25)<5 and rel[2]+25<rim and movement<10 and state["upright"] and not any(state["holding"].values()) and stance["max_fingertip_force_N"]==0:
        print("TASK_COMPLETE")
