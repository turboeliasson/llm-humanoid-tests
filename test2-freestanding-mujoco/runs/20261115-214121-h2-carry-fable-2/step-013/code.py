import sys, os; sys.path.insert(0, os.getcwd())
from h2 import body, hand, eyes, kin, robot, jev
import inspect
body.start()
H = type(hand["right"])
for n in ("pick", "reach", "grasp_targets", "grasp_shape", "free", "carry", "place_in_box"):
    try:
        print(inspect.getsource(getattr(H, n))); print('---')
    except Exception as e: print("ERR", n, e)
print([n for n in dir(H) if not n.startswith("__")])
print(body.status()["odometry"], body.hold.keys() if hasattr(body.hold,'keys') else body.hold)
c = eyes.find_cube(); print(c)
for n in ("right_thumb_tip","right_index_tip","right_middle_tip","right_palm","right_hand_c"):
    print(n, kin.point(n))

