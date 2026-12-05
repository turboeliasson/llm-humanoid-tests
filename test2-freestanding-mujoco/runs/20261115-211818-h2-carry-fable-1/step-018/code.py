import h2
src = open(h2.__file__).read()
def show(name, n=1800):
    i = src.find("def " + name + "(")
    print("=====", name, i); print(src[i:i+n] if i >= 0 else "not found")
show("turn_to", 1900)
show("_run", 900)
show("_err", 600)
show("settle", 900)
show("tick", 2600)
