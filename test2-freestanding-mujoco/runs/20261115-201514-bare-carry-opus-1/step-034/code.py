import os, sys
sys.path.insert(0, os.getcwd())
c=open('ctl.py').read()
if 'def imu_R' not in c:
    c=c.replace("def _path(end):", r'''import os as _os
def _load_yaw():
    try: return json.load(open('yaw0.json'))['yaw0']
    except Exception: return 0.0
YAW0=_load_yaw()
def set_yaw0(y):
    global YAW0
    YAW0=float(y); json.dump({'yaw0':YAW0},open('yaw0.json','w'))
def imu_R(o):
    return kin.axang([0,0,1],-YAW0)@kin.qmat(o['imu']['quat_wxyz'])
def _path(end):''')
    c=c.replace("q=o['joint_pos']; Ra=kin.qmat(o['imu']['quat_wxyz'])","q=o['joint_pos']; Ra=imu_R(o)")
    open('ctl.py','w').write(c)
w=open('walk.py').read()
w=w.replace("kin.qmat(o['imu']['quat_wxyz'])","ctl.imu_R(o)")
open('walk.py','w').write(w)
cm=open('cam.py').read()
cm=cm.replace("q=o['joint_pos']; R=kin.qmat(o['imu']['quat_wxyz'])","import ctl\n    q=o['joint_pos']; R=ctl.imu_R(o)")
open('cam.py','w').write(cm)
import ctl, walk, task, kin, numpy as np, json
from robot_sdk import robot
o=robot.observe()
Rimu=kin.qmat(o['imu']['quat_wxyz'])
T=kin.fk(o['joint_pos'],(0,0,0),Rimu)
yl=np.arctan2(kin.point_R(T,'left_sole')[1,0],kin.point_R(T,'left_sole')[0,0]); yr=np.arctan2(kin.point_R(T,'right_sole')[1,0],kin.point_R(T,'right_sole')[0,0])
print('foot yaws in imu frame',yl,yr,'imu roll',o['imu']['roll'],'F',o['foot']['left']['force_N'],o['foot']['right']['force_N'])
ctl.set_yaw0((yl+yr)/2)
rel,yl2,yr2=walk.rel_feet(o); print('rel in corrected frame',rel.round(4),yl2,yr2)
feet={'right_':np.array([0.012,-0.104,0.0])}; feet['left_']=feet['right_']+np.array([rel[0],rel[1],0.0])
json.dump({k:list(map(float,v)) for k,v in feet.items()},open('feet_walk.json','w'))
json.dump({'left_sole':list(map(float,feet['left_'])),'right_sole':list(map(float,feet['right_']))},open('feet.json','w'))
S=task.load_session(o,pelz=0.96); S.every=10
carry=json.load(open('carry.json'))['carry_upper']
for k,v in carry.items():
    if k.startswith('lh_'): S.extra[k]=v
# current COM estimate relative to feet -> start target
Ra=ctl.imu_R(o); Tq=kin.fk(o['joint_pos'],(0,0,0),Ra); cc=kin.com(Tq)
sr=kin.point(Tq,'right_sole'); com_now=feet['right_'][:2]+(cc-sr)[:2]
print('com now (frame)',com_now.round(3),'mid',walk.mid(S).round(3))
S._lastcom=com_now
o,ok=walk.shift_to(S,o,walk.mid(S),n=75,tag='rec',rlim=0.25)
o,ok=S.run(o,50,lambda i:S._lastcom,tag='hold',rlim=0.25)
print('touch',o['touch']['left'],'roll',o['imu']['roll'],'odom',o['odometry'],'t',o['time'])

