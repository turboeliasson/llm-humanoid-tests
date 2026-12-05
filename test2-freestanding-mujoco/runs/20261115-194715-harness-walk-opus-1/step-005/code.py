from h2 import body
import inspect, h2
print(inspect.getsourcefile(h2))
for fn in ["walk", "step", "shift", "tick", "on_tick"]:
    try:
        print("=====", fn)
        print(inspect.getsource(getattr(type(body), fn)))
    except Exception as e:
        print(fn, "err", e)

