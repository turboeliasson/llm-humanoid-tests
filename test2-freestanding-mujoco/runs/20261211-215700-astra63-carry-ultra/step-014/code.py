from h2 import body, hand, eyes, kin, robot, jev
body.start()
print({j:v for j,v in body.target.items() if any(k in j for k in ['shoulder','elbow','waist','neck','head','wrist'])})
for f in ['thumb','index','middle','ring','pinky']: print(f,kin.point('left_'+f+'_tip'))
