import h2, inspect
from h2 import robot, body
for name in dir(h2):
    if name.isupper():
        v = getattr(h2, name)
        s = repr(v)
        print(name, "=", s[:800])
print("set_gains doc:", robot.set_gains.__doc__)
try:
    print(inspect.getsource(robot.set_gains)[:1500])
except Exception as e:
    print("no source", e)
print([n for n in dir(robot) if not n.startswith("_")])
print(inspect.getsource(type(body)._legs_ik)[:3000])

