from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
import numpy as np

o=robot.observe(); base=dict(o['joint_pos']); js=ARM_JOINTS['right']; link='right_hand_C_MC'; off=np.array(PALM_POINT['right'])
qref=np.array([base[j] for j in js]); lo=np.array([kin.limits[j][0]+0.155 for j in js]); hi=np.array([kin.limits[j][1]-0.155 for j in js]); cube=np.array([-0.060,-0.150,1.060])
def rv(R):
    a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1)); v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
    return v*0.5 if a<1e-6 else v*a/(2*np.sin(a))
def solve(q,p,R):
    q=dict(q)
    for it in range(65):
        T=kin.fk(q,link); pos=T[:3,3]+T[:3,:3]@off
        e=np.r_[p-pos,0.22*rv(R@T[:3,:3].T)]
        if np.linalg.norm(e[:3])<0.0005 and np.linalg.norm(e[3:])<0.0007: break
        J=np.zeros((6,len(js)))
        for k,j in enumerate(js):
            qq=dict(q); qq[j]+=1e-4; TT=kin.fk(qq,link)
            J[:3,k]=(TT[:3,3]+TT[:3,:3]@off-pos)/1e-4
            J[3:,k]=0.22*rv(TT[:3,:3]@T[:3,:3].T)/1e-4
        dq=J.T@np.linalg.solve(J@J.T+0.000025*np.eye(6),e)
        dq*=min(1,0.16/max(np.max(np.abs(dq)),1e-8))
        vals=np.clip(np.array([q[j] for j in js])+dq,lo,hi)
        q.update(dict(zip(js,vals)))
    T=kin.fk(q,link); ep=np.linalg.norm(p-(T[:3,3]+T[:3,:3]@off)); er=np.linalg.norm(rv(R@T[:3,:3].T))
    return q,ep,er
T=kin.fk(base,link); Ri=T[:3,:3]
d=Ri.T@(np.array(o['bodies']['right_thumb_DP'])-np.array(o['bodies']['right_index_DP']));d/=np.linalg.norm(d)
h=off-d*np.dot(off,d);h/=np.linalg.norm(h);B=np.column_stack([d,h,np.cross(d,h)])
results=[]
for axis in ['front','right','left']:
    for tilt in ([0] if axis=='front' else [0.0,0.4]):
        if axis=='front': dw=np.array([-1.,0,0]); hw=np.array([0.,0,-1.])
        else: dw=np.array([0.,-1. if axis=='right' else 1.,0]);hw=np.array([np.cos(tilt),0,-np.sin(tilt)])
        R=np.column_stack([dw,hw,np.cross(dw,hw)])@B.T
        q=dict(base); path=[]; valid=True
        for tag,p in [('hover',cube+[0,0,0.075]),('grasp',cube),('test',cube+[0,0,0.020]),('lift',cube+[0,0,0.14])]:
            q,ep,er=solve(q,p,R); vals=np.array([q[j] for j in js]); elbow=kin.position(q,'right_elbow_link',[0,0,0]); margin=min(np.minimum(vals-(lo-0.155),(hi+0.155)-vals))
            path.append({'stage':tag,'q':vals.tolist(),'position_error_m':float(ep),'rotation_error_rad':float(er),'margin_rad':float(margin),'elbow_z':float(elbow[2])})
            valid=valid and ep<0.003 and er<0.03 and margin>=0.15
        score=sum(np.linalg.norm(np.array(s['q'])-qref)**2+4*(s['q'][4]-qref[4])**2+2*(s['q'][1]**2+s['q'][2]**2) for s in path)
        item={'axis':axis,'tilt':tilt,'valid':bool(valid),'score':float(score),'R':R.tolist(),'path':path};results.append(item)
        print(item)
valid=[r for r in results if r['valid']]
print('BEST',min(valid,key=lambda r:r['score']) if valid else 'NONE')
