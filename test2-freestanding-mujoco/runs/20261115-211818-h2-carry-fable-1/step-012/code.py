import inspect, h2, re
src = open(h2.__file__).read()
print(len(src))
def show(name, n=3000):
    i = src.find("def " + name + "(")
    print("=====", name, i); print(src[i:i+n] if i >= 0 else "not found")
show("reach", 2600)
show("grasp_ik", 2200)
show("place", 1800)
show("walk_to", 2600)
for k in ["REST", "LAT", "ARM_JOINTS", "RELAXED_FINGERS"]:
    for m_ in re.finditer(r"^\s*" + k + r"\s*=.*$", src, re.M):
        print(m_.group(0)[:400])
