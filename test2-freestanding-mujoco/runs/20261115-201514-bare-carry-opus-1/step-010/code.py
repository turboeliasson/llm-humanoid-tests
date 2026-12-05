import os, sys
sys.path.insert(0, os.getcwd())
code = r'''
import numpy as np, kin, json
from robot_sdk import robot
CAM = kin.M['camera']
F = (CAM['image_size'][1]/2)/np.tan(np.radians(CAM['fovy_deg']/2))
FEET = {'left_sole': np.array([0.0125, 0.1044, 0.0]), 'right_sole': np.array([0.0118, -0.1038, 0.0])}
def load_feet():
    try:
        d = json.load(open('feet.json')); return {k: np.array(v) for k,v in d.items()}
    except Exception: return dict(FEET)
def save_feet(f): json.dump({k: list(map(float,v)) for k,v in f.items()}, open('feet.json','w'))
def world_T(o, sup='both'):
    q=o['joint_pos']; R=kin.qmat(o['imu']['quat_wxyz'])
    T=kin.fk(q,(0,0,0),R)
    feet=load_feet()
    names = ['left_sole','right_sole'] if sup=='both' else [sup+'_sole']
    off = np.mean([feet[n]-kin.point(T,n) for n in names],axis=0)
    return kin.fk(q, off, R), off
def cam_pose(T):
    R,p=T[CAM['link']]
    return R@kin.qmat(CAM['quat_wxyz_in_link']), p+R@np.array(CAM['pos_in_link'])
def pix2world(u,v,d,Rc,pc):
    return pc + Rc@np.array([(u-320)/F*d, -(v-240)/F*d, -d])
def world2pix(P,Rc,pc):
    x=Rc.T@(np.asarray(P)-pc); d=-x[2]
    return 320+x[0]/d*F, 240-x[1]/d*F, d
'''
open('cam.py','w').write(code)
code2 = r'''
def run(C, o, n, planfn, every=0, tag=''):
    for i in range(n):
        qp, Rp, sup = planfn(i)
        cmd = C.tick(o, qp, Rp, sup)
        robot.command(q=cmd)
        o = robot.step(1)
        if every and i%every==0:
            print(tag, round(o['time'],2), 'F', o['foot']['left']['force_N'], o['foot']['right']['force_N'], 'p', round(o['imu']['pitch'],3),'r', round(o['imu']['roll'],3), 'e', np.round(C.e,4))
    return o
def smooth(s): 
    s=min(max(s,0.0),1.0); return s*s*(3-2*s)
'''
open('ctl.py','a').write(code2)
import ctl, cam, kin
from robot_sdk import robot
import numpy as np
o = robot.observe()
qp = {j: o['joint_pos'][j] for j in robot.JOINTS}
qp.update({'left_hip_pitch_joint':-0.25,'right_hip_pitch_joint':-0.25,'left_knee_joint':0.5,'right_knee_joint':0.5,'left_ankle_pitch_joint':-0.25,'right_ankle_pitch_joint':-0.25})
for k in ctl.legj('left_')+ctl.legj('right_'):
    if 'pitch' not in k and 'knee' not in k: qp[k]=0.0
for k in ['waist_yaw_joint','waist_roll_joint','waist_pitch_joint','head_yaw_joint','head_pitch_joint']: qp[k]=0.0
C = ctl.Ctl()
T,_ = cam.world_T(o)
Rc,pc = cam.cam_pose(T)
print('cam pos', pc.round(3), 'axis', (-Rc[:,2]).round(3), 'right', Rc[:,0].round(3))
# find head pitch that looks at (0.55,0,1.0)
best=None
for hp in np.linspace(-0.6,0.9,31):
    qq=dict(o['joint_pos']); qq['head_pitch_joint']=hp
    Tq,_=cam.world_T({'joint_pos':qq,'imu':o['imu']})
    Rc,pc=cam.cam_pose(Tq)
    u,v,d=cam.world2pix([0.55,0,1.0],Rc,pc)
    if best is None or abs(v-240)<best[1]: best=(hp,abs(v-240),u,v)
print('best head pitch', best)
hp=best[0]
q1=dict(qp); q1['head_pitch_joint']=hp
def plan(i):
    s=ctl.smooth(i/40); q=dict(qp); q['head_pitch_joint']=hp*s; return q, np.eye(3), 'both'
o = ctl.run(C, o, 60, plan, every=20, tag='head')
c = robot.camera()
rgb=c['rgb']; dep=c['depth_m']
np.save('rgb1.npy', rgb); np.save('dep1.npy', dep)
robot.show(rgb,'table')
r,g,b=[rgb[:,:,i].astype(int) for i in range(3)]
mask=(r>120)&(r-g>50)&(g-b>10)&(r-b>90)
print('orange px', mask.sum())
T,_ = cam.world_T(o)
Rc,pc = cam.cam_pose(T)
if mask.sum()>0:
    vs,us=np.nonzero(mask)
    P=np.array([cam.pix2world(u,v,dep[v,u],Rc,pc) for u,v in zip(us,vs)])
    print('cube px center', us.mean(), vs.mean(), 'world mean', P.mean(0).round(4), 'min', P.min(0).round(4), 'max', P.max(0).round(4))
    np.save('cube_pts.npy', P)
# table check: pixel at center
print('center px world', cam.pix2world(320,240,dep[240,320],Rc,pc).round(3))
print('time', o['time'], 'final e', C.e)

