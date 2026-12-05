from h2 import body, hand, eyes, kin, robot
import inspect
try:
    src = inspect.getsource(type(body).step) if hasattr(type(body), "step") else inspect.getsource(body.step)
    print(src[:6000])
except Exception as e:
    print("no source", e)
try:
    src = inspect.getsource(body.walk)
    print(src[:8000])
except Exception as e:
    print("no source", e)

