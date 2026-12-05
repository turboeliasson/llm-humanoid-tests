from h2 import body, hand, eyes, kin, robot
import inspect
for f in [body.step, body.walk, body.shift, body.settle]:
    print("=====", f.__name__)
    print(inspect.signature(f))
    print(inspect.getdoc(f))

