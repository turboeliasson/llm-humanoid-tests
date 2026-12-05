from h2 import body, hand, eyes, kin, robot
import os, inspect
print("cwd files:", os.listdir("."))
for name in ["log", "dbg", "started", "support", "height", "lean", "feet", "k_com", "k_dcm", "swing", "leg_dofs"]:
    v = getattr(body, name, None)
    s = repr(v)
    print(name, ":", type(v).__name__, s[:1500])

