from h2 import body, hand, eyes, kin, robot
import numpy as np, math
body.start()
cand = {k: v for k, v in vars(body).items() if isinstance(v, (int, float)) or (isinstance(v, np.ndarray) and v.size <= 3)}
print("attrs", {k: (np.round(v,3).tolist() if isinstance(v,np.ndarray) else v) for k, v in cand.items()})
print("feet", {k: (np.round(v[0],3).tolist(), round(float(v[1]),3)) for k, v in body.feet.items()})
import h2, sys
mod = sys.modules[type(body).__module__]
print("module consts", {k: getattr(mod,k) for k in dir(mod) if k.isupper() and isinstance(getattr(mod,k),(int,float))})

