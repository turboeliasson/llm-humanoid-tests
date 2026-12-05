import os, sys
sys.path.insert(0, os.getcwd())
s=open('ctl.py').read()
old_start=s.index("        cmd=dict(q_plan)\n")
old_end=s.index("        self.e=e; self.da=da\n")
new='''        cmd=dict(q_plan)
        FL=o['foot']['left']['force_N']; FR=o['foot']['right']['force_N']; tot=max(FL+FR,1.0)
        W={'left_':FL/tot,'right_':FR/tot}
        if sup=='left': W={'left_':1.0,'right_':0.0}
        if sup=='right': W={'left_':0.0,'right_':1.0}
        for s in ['left_','right_']:
            w=W[s]
            cmd[s+'ankle_pitch_joint']=q_plan[s+'ankle_pitch_joint']+2*w*(self.Kp*e[0]+self.Kd*self.v[0])
            cmd[s+'ankle_roll_joint']=q_plan[s+'ankle_roll_joint']-w*(self.Kr*e[1]+self.Krd*self.v[1])
'''
s=s[:old_start]+new+s[old_end:]
s=s.replace("def __init__(self, Kp=2.0, Kd=0.5, Kr=1.0, Krd=0.2, Ky=0.5, Kdy=0.1):","def __init__(self, Kp=2.0, Kd=0.5, Kr=6.0, Krd=1.5, Ky=0.5, Kdy=0.1):")
open('ctl.py','w').write(s)
w=open('walk.py').read()
w=w.replace("    S.C.Kp,S.C.Kd,S.C.Kr,S.C.Krd=3.0,0.6,6.0,1.5\n","")
w=w.replace("    S.C.Kp,S.C.Kd,S.C.Kr,S.C.Krd=2.0,0.5,1.0,0.2\n","")
open('walk.py','w').write(w)
import walk, ctl, kin, numpy as np, json
from robot_sdk import robot
o=robot.observe()
print('state t',o['time'],'FL',o['foot']['left']['force_N'],'FR',o['foot']['right']['force_N'],'roll',o['imu']['roll'])
qn=walk.nominal(o); qn['head_pitch_joint']=0.0
S=walk.make_session(o,qn)
S._lastcom=np.array([0.012,-0.091])
S.every=10
o,ok=walk.shift_to(S,o,walk.mid(S),n=60,tag='rescue')
o,ok=S.run(o,50,lambda i:S._lastcom,tag='hold')
print('ok',ok,'roll',o['imu']['roll'],'FL',o['foot']['left']['force_N'],'FR',o['foot']['right']['force_N'],'t',o['time'])

