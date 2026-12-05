from h2 import body
import inspect, h2
src = inspect.getsource(type(body).step)
print(src[:6000])
for c in ["CREEP", "DT", "OMEGA", "SIDES"]:
    print(c, getattr(h2, c, None))
print(inspect.getsource(type(body)._support_centre))

